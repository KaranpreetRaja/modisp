"""Orientation correction (EXIF/DNG tag 274), applied at the end of the pipeline.

  1  Normal (top-left)           identity
  2  Mirror horizontal           flip left-right
  3  Rotate 180                  flip H and W
  4  Mirror vertical             flip top-bottom
  5  Transpose                   swap H and W axes
  6  Rotate 90 CW                flip H, then transpose
  7  Anti-transpose              flip H and W, then transpose
  8  Rotate 90 CCW               flip W, then transpose

Orientations 1-4 preserve H, W; 5-8 swap them. Mixed transposing orientations in one batch rely on
the collate function (ISPCollateFunction, data/collate.py) to square-pad the batch to max(H, W)
and record the post-orientation size per image in PaddingInfo, so unpad_output can crop each image.
This module never pads the input itself.
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import List, Tuple

from ...core.base import Stage
from ...crops.geometry import Geometry
from ...metadata.batch import Metadata


# Orientation values whose transforms swap H and W.
_TRANSPOSING_ORIENTATIONS = {5, 6, 7, 8}


def _apply_orientation(x: Tensor, orientation: int) -> Tensor:
    """Apply one EXIF orientation (1-8) to a (N, C, H, W) tensor; 0 or out of range is identity."""
    if orientation in (0, 1):
        return x
    if orientation == 2:
        return x.flip([3])
    if orientation == 3:
        return x.flip([2, 3])
    if orientation == 4:
        return x.flip([2])
    if orientation == 5:
        return x.transpose(2, 3).contiguous()
    if orientation == 6:
        return x.flip([2]).transpose(2, 3).contiguous()
    if orientation == 7:
        return x.flip([2, 3]).transpose(2, 3).contiguous()
    if orientation == 8:
        return x.flip([3]).transpose(2, 3).contiguous()
    return x


class Orientation(Stage):
    """Applies the EXIF/DNG orientation transform (tag 274) so row 0 is the top and col 0 the left.

    Required metadata:
        orientation: EXIF orientation integer (1-8). Missing/unknown is treated as 1.

    Input (N, C, H, W); output (N, C, H', W'): H'=H, W'=W for orientations 1-4, swapped for 5-8.
    For mixed orientations the collate function must have square-padded the batch.
    """
    needs_position = True
    out_space = "same"

    required_metadata = ['orientation']

    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)

    def input_rect(self, rect, metadata: Metadata, i: int, ctx):
        """Undo the orientation on a rectangle of the output.

        ``ctx.render_hw`` is the image size before the orientation is applied.
        """
        v = self._extract_orientations(metadata, i + 1)[i]
        H, W = ctx.render_hw
        t, l, h, w = rect
        return type(rect)(*{
            2: (t, W - l - w, h, w),
            3: (H - t - h, W - l - w, h, w),
            4: (H - t - h, l, h, w),
            5: (l, t, w, h),
            6: (H - l - w, t, w, h),
            7: (H - l - w, W - t - h, w, h),
            8: (l, W - t - h, w, h),
        }.get(v, (t, l, h, w)))

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache per-image orientations as ``_orient_values`` (length 1 if uniform, else N)."""
        if '_orient_values' in metadata:
            return

        N = image_shape[0]
        is_uniform = metadata.is_uniform('orientation')
        extract_n = 1 if is_uniform else N

        values = self._extract_orientations(metadata, extract_n)
        metadata.add('_orient_values', values, uniform=is_uniform)

    def surrogate_forward(self, run, x: Tensor, metadata: Metadata) -> Tensor:
        """One pass: the stage has no clips, and a second run would swap the recorded sizes back."""
        return run(x)

    def _forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """Orient a (N, C, H, W) batch.

        Mixed transposing orientations need a square-padded batch (see module docstring); otherwise
        the final torch.cat raises a shape error.
        """
        batch_size = x.shape[0]

        if '_orient_values' in metadata:
            values = metadata.get('_orient_values')
        else:
            values = self._extract_orientations(metadata, batch_size)

        if len(values) == 1 and batch_size > 1:
            values = values * batch_size

        # Per-image pre-orientation (H, W): the true content sizes in a padded batch, which the
        # rotation must act on instead of the padding. Read before they are overwritten below
        # with the swapped sizes.
        geom = Geometry.ensure(metadata, batch_size)
        pre_sizes = geom.output_sizes(batch_size)
        if pre_sizes is None and batch_size > 1 and len(set(values)) > 1:
            # Without per-image extents from DefaultCrop, seed the record from the current uniform size
            # so Pipeline.forward can undo the padding.
            pre_sizes = [(x.shape[-2], x.shape[-1])] * batch_size
            geom.set_output_sizes(pre_sizes)

        if pre_sizes is not None:
            # Orientations 5-8 swap each image's output H and W for the unpad step.
            geom.transpose_output_sizes(values)

        if all(v in (0, 1) for v in values):
            return x

        H, W = x.shape[-2], x.shape[-1]
        padded = pre_sizes is not None and any(
            (int(h), int(w)) != (H, W) for (h, w) in pre_sizes)

        # Fast path: one orientation, unpadded batch: a single batched rotate is correct.
        if len(set(values)) == 1 and not padded:
            return _apply_orientation(x, values[0])

        # General path: crop each image to its true size first, orient, then pad the results at the
        # bottom/right to a common size. Rotating the padded slice would move the content off the
        # top-left origin, and the unpad crop would then grab padding.
        results = []
        for i in range(batch_size):
            if pre_sizes is not None:
                h_i = min(int(pre_sizes[i][0]), H)
                w_i = min(int(pre_sizes[i][1]), W)
                img = x[i:i + 1, :, :h_i, :w_i]
            else:
                img = x[i:i + 1]
            results.append(_apply_orientation(img, values[i]))

        max_h = max(r.shape[-2] for r in results)
        max_w = max(r.shape[-1] for r in results)
        results = [
            F.pad(r, (0, max_w - r.shape[-1], 0, max_h - r.shape[-2]))
            if (r.shape[-1] != max_w or r.shape[-2] != max_h) else r
            for r in results
        ]
        return torch.cat(results, dim=0)

    def _extract_orientations(self, metadata: Metadata, n: int) -> List[int]:
        """Orientation ints for n images; unknown/missing values become 1 (identity)."""
        try:
            raw = metadata.per_image('orientation')
        except (KeyError, AttributeError):
            return [1] * n

        result: List[int] = []
        for i in range(n):
            if i >= len(raw) or raw[i] is None:
                result.append(1)
                continue
            val = raw[i]
            if isinstance(val, torch.Tensor):
                result.append(int(val.flatten()[0].item()))
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                result.append(int(val[0]))
            else:
                try:
                    result.append(int(val))
                except (TypeError, ValueError):
                    result.append(1)
        return result

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(trainable={self.trainable})'


def create_orientation_flip_module(trainable: bool = False) -> Orientation:
    """Factory function to create an Orientation module."""
    return Orientation(trainable=trainable)
