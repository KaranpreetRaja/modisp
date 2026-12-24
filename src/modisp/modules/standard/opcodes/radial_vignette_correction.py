"""FixVignetteRadial opcode: radially symmetric vignette gain.

    gain(r²) = k0 + k1*r² + k2*r⁴ + k3*r⁶ + k4*r⁸

r is the normalized distance from the optical center. The opcode subtracts and adds back the black
level, so it is documented for the uint16 scale (0-65535); the module also accepts a normalized
[0, 1] tensor. It runs wherever the DNG puts the opcode: usually OpcodeList3 (RGB after demosaic),
sometimes OpcodeList2 (1-plane mosaic). The same gain applies to every plane.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Union, Tuple
import warnings
import numpy as np

from ....core.base import Stage
from ....runtime import STRIP_PIXELS, for_each_strip, strip_spans, use_strips
from ....crops.geometry import Geometry
from ....crops.planner import crop_plans, stage_rects
from ....metadata.batch import Metadata
from .base import float_stages, store_uint16
from ...kernels.lens_shading_utils import (
    VignetteRadialParams,
    real64_to_fixed64,
    create_vignette_gain_table,
    compute_vignette_mask_vectorized,
    apply_vignette_correction_vectorized,
    vignette_gain_surrogate,
    extract_vignette_radial_params,
    has_vignette_radial_opcode
)


class RadialVignetteCorrection(Stage):
    """FixVignetteRadial as in the DNG SDK, including its fixed-point coordinates and gain lookup table.

    Per pixel: ``pixel = (pixel - black_level) * gain + black_level``, with the gain looked up by
    the fixed-point r². Returns early when no image has the opcode.
    """

    OPCODE_IDS = (3,)
    
    required_metadata = ['opcode_lists']
    optional_metadata = ['pixel_aspect_ratio', '_pixel_aspect_ratio_stage2', 'stage3_black_level',
                         'original_height', 'original_width',
                         'active_area', '_stage1_height', '_stage1_width']
    
    def __init__(self, trainable: bool = False, stage: int = 2,
                 list_tag: Optional[int] = None, **kwargs):
        """
        Args:
            stage: processing stage (black level is used from stage 2); set by ``list_tag`` when given
            list_tag: only apply opcodes from this opcode list (e.g. 51009, 51022); None searches all lists
        """
        super().__init__(trainable, **kwargs)
        # OpcodeList1/2/3 -> stage 1/2/3.
        self.stage = {51008: 1, 51009: 2, 51022: 3}.get(list_tag, stage)
        self.list_tag = list_tag
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache per image (VignetteRadialParams, pixel_aspect_ratio, black_level) or None (``_rvc_params``) and a flag (``_rvc_has_correction``)."""
        if '_rvc_params' in metadata:
            return

        N = image_shape[0]
        is_uniform = (metadata.is_uniform('opcode_lists') if 'opcode_lists' in metadata else True)
        extract_n = 1 if is_uniform else N

        params_list = self._extract_per_image_metadata(metadata, extract_n)
        has_correction = [m is not None for m in params_list]

        metadata.add('_rvc_params', params_list, uniform=is_uniform)
        metadata.add('_rvc_has_correction', has_correction, uniform=is_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply FixVignetteRadial to x, (N, C, H, W), uint16 scale or normalized [0, 1].

        Metadata: 'opcode_lists' (required), 'pixel_aspect_ratio' (default 1.0), 'stage3_black_level'
        (uint16 scale, default 0).
        """
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        # Early exit comes first so the module is a no-op in a list parent where it is absent.
        if '_rvc_params' in metadata:
            metadata_list = metadata.get('_rvc_params')
            has_correction = metadata.get('_rvc_has_correction')
            if len(metadata_list) == 1 and batch_size > 1:
                metadata_list = metadata_list * batch_size
                has_correction = has_correction * batch_size
        else:
            metadata_list = self._extract_per_image_metadata(metadata, batch_size)
            has_correction = [m is not None for m in metadata_list]

        if not any(has_correction):
            return x

        # One gain mask per pixel is applied to every plane, so any plane count works.
        if x.shape[1] < 1:
            raise ValueError(f"Input tensor must have at least 1 channel, got {x.shape[1]}")

        # A mixed-size batch is padded, but the radial coordinates depend on the image bounds:
        # use each image's own unpadded H/W.
        H_padded, W_padded = x.shape[2], x.shape[3]
        geom = Geometry.of(metadata, batch_size)
        extents = geom.original((H_padded, W_padded))
        if self.list_tag != 51008:
            from .base import prior_lists
            trimmed = geom.trimmed(prior_lists(self.list_tag), (H_padded, W_padded))
            if trimmed is not None:   # the image is smaller after a TrimBounds
                extents = trimmed
        orig_h = [h for h, _ in extents]
        orig_w = [w for _, w in extents]

        # OpcodeList1: optical centre and radius are relative to the full stage-1 raw; the tensor
        # is the ActiveArea crop at `origins` within it.
        bounds = origins = None
        if self.list_tag == 51008:
            from .base import opcode_list_origins
            origins = opcode_list_origins(metadata, batch_size, self.list_tag)
            full_h = self._extract_dim_list(metadata, '_stage1_height', batch_size, 0)
            full_w = self._extract_dim_list(metadata, '_stage1_width', batch_size, 0)
            bounds = [(fh or orig_h[i] + origins[i][0], fw or orig_w[i] + origins[i][1])
                      for i, (fh, fw) in enumerate(zip(full_h, full_w))]

        # A crop keeps the full image's radial coordinates. Without a known position there is no radius.
        plans = crop_plans(metadata)
        if plans is not None:
            from .base import opcode_list_origins
            rects = stage_rects(metadata, self.list_tag, batch_size)
            has_correction = [c and p.placed for c, p in zip(has_correction, plans)]
            if bounds is None:
                bounds = [(p.full_height, p.full_width) for p in plans]
            elif self.list_tag == 51008:
                bounds = [(fh or p.full_height + a[0] - r.top, fw or p.full_width + a[1] - r.left)
                          for fh, fw, p, a, r in zip(full_h, full_w, plans, origins, rects)]
            origins = opcode_list_origins(metadata, batch_size, self.list_tag)
            orig_h = [r.height for r in rects]
            orig_w = [r.width for r in rects]

        x_hwc = x.permute(0, 2, 3, 1)

        result_hwc = self._apply_batched_vignette_correction(
            x_hwc, metadata_list, has_correction, orig_h, orig_w, bounds, origins, metadata
        )

        result = result_hwc.permute(0, 3, 1, 2)
        
        return result
    
    def _extract_per_image_metadata(
        self,
        metadata: Metadata,
        batch_size: int
    ) -> List[Optional[Tuple[VignetteRadialParams, float, int]]]:
        """Per image (params, pixel_aspect_ratio, black_level) from the scoped opcode list, or None."""
        try:
            opcode_lists = metadata.per_image('opcode_lists')
        except KeyError:
            pass                                          # no opcodes at all: nothing to apply, not worth a warning
            return [None] * batch_size
        
        # OpcodeList1/2 run before demosaic sets RawToFullScale, so on staggered CFAs they see a
        # different PixelAspectRatio than OpcodeList3.
        par_key = 'pixel_aspect_ratio' if self.stage >= 3 else '_pixel_aspect_ratio_stage2'
        try:
            pixel_aspect_ratios = metadata.per_image(par_key)
        except KeyError:
            pixel_aspect_ratios = [1.0] * batch_size
        
        try:
            black_levels = metadata.per_image('stage3_black_level')
        except KeyError:
            black_levels = [0] * batch_size
        
        from .base import scope_opcode_lists
        result = []
        for i in range(batch_size):
            if i >= len(opcode_lists) or opcode_lists[i] is None:
                result.append(None)
                continue

            temp_metadata = {
                'opcode_lists': scope_opcode_lists(opcode_lists[i], self.list_tag),
                'pixel_aspect_ratio': pixel_aspect_ratios[i] if i < len(pixel_aspect_ratios) else 1.0,
                'stage3_black_level': black_levels[i] if i < len(black_levels) else 0
            }

            extracted = extract_vignette_radial_params(temp_metadata)
            result.append(extracted)
        
        return result
    
    def _extract_dim_list(self, metadata: Metadata, key: str,
                          batch_size: int, default: int) -> List[int]:
        """Per image integer ``key`` (unpadded dimension), ``default`` when missing or not positive."""
        try:
            raw = metadata.per_image(key)
        except (KeyError, AttributeError):
            return [default] * batch_size
        out: List[int] = []
        for i in range(batch_size):
            v = raw[i] if i < len(raw) else None
            if v is None:
                out.append(default)
                continue
            if isinstance(v, torch.Tensor):
                v = int(v.flatten()[0].item())
            else:
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    v = default
            out.append(v if v > 0 else default)
        return out

    def _apply_batched_vignette_correction(
        self,
        x: torch.Tensor,
        metadata_list: List[Optional[Tuple[VignetteRadialParams, float, int]]],
        has_correction: List[bool],
        orig_h: Optional[List[int]] = None,
        orig_w: Optional[List[int]] = None,
        bounds: Optional[List[Tuple[int, int]]] = None,
        origins: Optional[List[Tuple[int, int]]] = None,
        metadata: Optional[Metadata] = None,
    ) -> torch.Tensor:
        """Apply each image's vignette correction to x, (N, H, W, C).

        Loops over the batch because parameters, and so the gain table, differ per image; the
        pixels of an image are vectorized.
        """
        batch_size = x.shape[0]
        device = x.device
        floats = float_stages(metadata, batch_size) if metadata is not None else [False] * batch_size

        result = x.clone()
        
        for i in range(batch_size):
            if not has_correction[i]:
                continue

            params, pixel_aspect_ratio, black_level = metadata_list[i]

            if params.is_nop():
                continue

            # Only the unpadded region, so the radial coordinates use the true bounds.
            oh = orig_h[i] if orig_h is not None else result.shape[1]
            ow = orig_w[i] if orig_w is not None else result.shape[2]
            oh = min(oh, result.shape[1])
            ow = min(ow, result.shape[2])

            # uint16 scale or normalized [0, 1] (1/65535 grid); judged on the valid extent only.
            normalized = not bool(x[i, :oh, :ow].max() > 2.0)
            uint16_stage = not floats[i]
            corrected = self._apply_single_image_correction(
                result[i, :oh, :ow], params, pixel_aspect_ratio, black_level, device,
                bounds[i] if bounds is not None else None,
                origins[i] if origins is not None else (0, 0),
                normalized, uint16_stage,
            )

            if uint16_stage:
                # The DNG SDK stores the result in the uint16 stage image (y * 65535 + 0.5,
                # truncated). Snap to that grid (identity backward); a strong exposure curve later
                # would amplify a sub-LSB difference.
                corrected = (store_uint16(corrected, True, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail) if normalized
                             else store_uint16(corrected / 65535.0, True, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail) * 65535.0)

            result[i, :oh, :ow] = corrected

        return result
    
    def _apply_single_image_correction(
        self,
        image: torch.Tensor,
        params: VignetteRadialParams,
        pixel_aspect_ratio: float,
        black_level: int,
        device: torch.device,
        bounds: Optional[Tuple[int, int]] = None,
        origin: Tuple[int, int] = (0, 0),
        normalized: bool = False,
        uint16_stage: bool = True,
    ) -> torch.Tensor:
        """Apply FixVignetteRadial to one (H, W, C) image.

        Args:
            black_level: uint16 scale
            bounds: (H, W) of the image the opcode list runs on, when larger than ``image``
                (OpcodeList1: the full stage-1 raw)
            origin: (top, left) of ``image`` within ``bounds``
        """
        height, width = image.shape[:2]

        bounds_l = 0.0
        bounds_r = float(bounds[1] if bounds is not None else width)
        bounds_t = 0.0
        bounds_b = float(bounds[0] if bounds is not None else height)
        
        center_h = bounds_l + params.center_h * (bounds_r - bounds_l)
        center_v = bounds_t + params.center_v * (bounds_b - bounds_t)
        
        pixel_scale_v = 1.0 / pixel_aspect_ratio
        pixel_scale_h = 1.0
        
        # Max radius to a corner, with the vertical axis scaled by the pixel aspect ratio.
        max_radius_h = max(abs(center_h - bounds_l), abs(center_h - bounds_r))
        max_radius_v = max(abs(center_v - bounds_t), abs(center_v - bounds_b)) * pixel_scale_v
        max_radius = np.sqrt(max_radius_h * max_radius_h + max_radius_v * max_radius_v)

        # Origin and step in 32.32 fixed point, as the DNG SDK.
        src_origin_h = real64_to_fixed64(-center_h * pixel_scale_h / max_radius)
        src_origin_v = real64_to_fixed64(-center_v * pixel_scale_v / max_radius)
        src_step_h = real64_to_fixed64(pixel_scale_h / max_radius)
        src_step_v = real64_to_fixed64(pixel_scale_v / max_radius)

        # Pixel centers: add half a step.
        src_origin_h += src_step_h >> 1
        src_origin_v += src_step_v >> 1

        # The tensor's first row/col sits at `origin` within the bounds.
        src_origin_v += origin[0] * src_step_v
        src_origin_h += origin[1] * src_step_h

        table_input_bits = 16
        gain_table, table_output_bits = create_vignette_gain_table(
            params, table_input_bits, device
        )
        
        use_black_level = black_level if self.stage >= 2 else 0

        def correct(pixels: torch.Tensor, first_row: int) -> torch.Tensor:
            mask = compute_vignette_mask_vectorized(
                pixels.shape[0], width,
                src_origin_h, src_origin_v + first_row * src_step_v,
                src_step_h, src_step_v,
                table_input_bits, gain_table,
                device
            )
            delta = None
            if params.learnable is not None:
                # Learnable coefficients: exact mask, gradient of the smooth gain. float64 on the
                # host when the image is on MPS (no float64 on Metal).
                dev64 = torch.device('cpu') if device.type == 'mps' else device
                rows = torch.arange(pixels.shape[0], device=dev64) + (origin[0] + first_row)
                cols = torch.arange(width, device=dev64) + origin[1]
                gain = vignette_gain_surrogate(params.learnable.to(dev64), rows, cols,
                                               (bounds_b - bounds_t, bounds_r - bounds_l), pixel_aspect_ratio)
                gain = (gain.float() if device.type == 'mps' else gain).to(device)
                delta = (gain - gain.detach()).float()
            return apply_vignette_correction_vectorized(
                pixels, mask, table_output_bits, float(use_black_level), normalized, uint16_stage, delta,
                self._opcode_clip if (self.soft or not self.clip_grad) else None
            )

        if params.learnable is not None or not use_strips(image, None, self):
            return correct(image, 0)

        # Rows are independent: process in strips.
        out = image.new_empty(image.shape)

        def one(span: Tuple[int, int]) -> None:
            out[span[0]:span[1]] = correct(image[span[0]:span[1]], span[0])

        for_each_strip(one, strip_spans(height, max(1, STRIP_PIXELS // width)))
        return out
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Apply FixVignetteRadial to one image without a Metadata object (testing, debugging).

        Args:
            image: RGB in uint16 scale (0-65535): (H, W, 3), (3, H, W), (1, 3, H, W) tensor or (H, W, 3) array
            metadata: dict with 'opcode_lists', optionally 'pixel_aspect_ratio' (1.0) and 'stage3_black_level' (0)

        Returns:
            (H, W, 3) tensor in uint16 scale
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()
        
        if image.dim() == 4:
            image = image.squeeze(0).permute(1, 2, 0)
        elif image.dim() == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0)

        device = image.device
        
        extracted = extract_vignette_radial_params(metadata)
        
        if extracted is None:
            return image
        
        params, pixel_aspect_ratio, black_level = extracted
        
        if params.is_nop():
            return image
        
        result = self._apply_single_image_correction(
            image, params, pixel_aspect_ratio, black_level, device
        )
        
        return result
    
    def extra_repr(self) -> str:
        return f'trainable={self.trainable}, stage={self.stage}'


def create_radial_vignette_correction_module(
    trainable: bool = False,
    stage: int = 2
) -> RadialVignetteCorrection:
    """Create a RadialVignetteCorrection module."""
    return RadialVignetteCorrection(trainable=trainable, stage=stage)