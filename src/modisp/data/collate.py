"""Collate functions for the ISP pipeline: pad mixed-size images into a batch, batch the metadata,
and unpad the output.
"""

from typing import Dict, List, Tuple, Any, Union, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from ..metadata.batch import Metadata

# EXIF orientations that swap H and W.
_TRANSPOSING_ORIENTATIONS = {5, 6, 7, 8}


@dataclass
class PaddingInfo:
    """Padding applied to a batch: per-image original sizes and expected output sizes.

    Transposing EXIF orientations (5-8) swap H and W, so with the orientation_flip stage the output
    size differs from the original (pre-orientation) size.

    Attributes:
        original_heights, original_widths: per-image sizes before padding.
        padded_height, padded_width: uniform size after padding.
        pad_value: value used for padding.
        output_heights, output_widths: per-image sizes after the full pipeline (post-orientation);
            None means the same as the original sizes.
    """
    original_heights: List[int]
    original_widths: List[int]
    padded_height: int
    padded_width: int
    pad_value: float = 0.0
    output_heights: Optional[List[int]] = None
    output_widths: Optional[List[int]] = None

    @property
    def batch_size(self) -> int:
        """Number of images in the batch."""
        return len(self.original_heights)

    @property
    def needs_unpadding(self) -> bool:
        """True if any image differs from the padded size."""
        hs = self.output_heights if self.output_heights is not None else self.original_heights
        ws = self.output_widths  if self.output_widths  is not None else self.original_widths
        for h, w in zip(hs, ws):
            if h != self.padded_height or w != self.padded_width:
                return True
        return False

    def get_original_size(self, idx: int) -> Tuple[int, int]:
        """Pre-padding, pre-orientation (H, W) of image ``idx``."""
        return (self.original_heights[idx], self.original_widths[idx])

    def get_output_size(self, idx: int) -> Tuple[int, int]:
        """Expected post-pipeline (H, W) of image ``idx``."""
        if self.output_heights is not None and self.output_widths is not None:
            return (self.output_heights[idx], self.output_widths[idx])
        return self.get_original_size(idx)

    def get_crop_slices(self, idx: int) -> Tuple[slice, slice]:
        """Slices that crop pipeline output to the expected output size."""
        h, w = self.get_output_size(idx)
        return (slice(0, h), slice(0, w))

    def to_dict(self) -> Dict[str, Any]:
        """Dict for serialization."""
        return {
            'original_heights': self.original_heights,
            'original_widths': self.original_widths,
            'padded_height': self.padded_height,
            'padded_width': self.padded_width,
            'pad_value': self.pad_value,
            'output_heights': self.output_heights,
            'output_widths': self.output_widths,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'PaddingInfo':
        """Inverse of `to_dict`."""
        return cls(**d)


class ISPCollateFunction:
    """Collate function for a DataLoader over ISP samples.

    Pads all images to the maximum H x W in the batch (right and bottom, so the top-left origin is
    kept), batches the metadata, and returns a `PaddingInfo` for unpadding.

    Example:
        >>> collate_fn = ISPCollateFunction(pad_to_multiple=16)
        >>> dataloader = DataLoader(dataset, collate_fn=collate_fn)
        >>> for batch_images, batch_metadata, padding_info in dataloader:
        ...     # batch_images: (N, C, H_padded, W_padded)
        ...     output = pipeline(batch_images, batch_metadata)
        ...     unpadded = unpad_output(output, padding_info)
    """

    def __init__(
        self,
        pad_value: float = 0.0,
        pad_to_multiple: int = 1,
        return_metadata_batch: bool = True
    ):
        """
        Args:
            pad_value: fill value for padding.
            pad_to_multiple: round padded H and W up to a multiple of this (1 = no alignment).
            return_metadata_batch: True converts the metadata to a Metadata; False returns the
                batched dict.
        """
        self.pad_value = pad_value
        self.pad_to_multiple = pad_to_multiple
        self.return_metadata_batch = return_metadata_batch

    @staticmethod
    def _extract_orientations_from_metadata_list(metadata_list: List[Dict[str, Any]]) -> List[int]:
        """EXIF orientation per metadata dict; missing or unparsable values become 1 (identity)."""
        result = []
        for meta in metadata_list:
            if not meta:
                result.append(1)
                continue
            val = meta.get('orientation', 1)
            if val is None:
                result.append(1)
            elif isinstance(val, torch.Tensor):
                result.append(int(val.flatten()[0].item()))
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                result.append(int(val[0]))
            else:
                try:
                    result.append(int(val))
                except (TypeError, ValueError):
                    result.append(1)
        return result

    def _compute_padded_dimensions(
        self,
        tensors: List[Tensor],
        orientations: Optional[List[int]] = None,
    ) -> Tuple[int, int, List[int], List[int]]:
        """Padded size for the batch.

        If transposing orientations (5-8) are mixed with others, pads to max(H, W) x max(H, W) so
        every image has the same size after orientation correction.

        Returns:
            (padded_h, padded_w, original_heights, original_widths)
        """
        original_heights = []
        original_widths = []
        max_h, max_w = 0, 0

        for t in tensors:
            if t.dim() == 3:  # (C, H, W)
                h, w = t.shape[1], t.shape[2]
            elif t.dim() == 2:  # (H, W)
                h, w = t.shape[0], t.shape[1]
            elif t.dim() == 4:  # (1, C, H, W) - already batched single
                h, w = t.shape[2], t.shape[3]
            else:
                raise ValueError(f"Unexpected tensor dimensions: {t.dim()}")

            original_heights.append(h)
            original_widths.append(w)
            max_h = max(max_h, h)
            max_w = max(max_w, w)

        if orientations is not None:
            unique = set(orientations)
            if len(unique) > 1 and any(o in _TRANSPOSING_ORIENTATIONS for o in unique):
                s = max(max_h, max_w)
                max_h = max_w = s

        if self.pad_to_multiple > 1:
            max_h = ((max_h + self.pad_to_multiple - 1) // self.pad_to_multiple) * self.pad_to_multiple
            max_w = ((max_w + self.pad_to_multiple - 1) // self.pad_to_multiple) * self.pad_to_multiple

        return max_h, max_w, original_heights, original_widths

    def _pad_tensor(
        self,
        tensor: Tensor,
        target_h: int,
        target_w: int
    ) -> Tensor:
        """Pad a (C, H, W) or (H, W) tensor on the right and bottom to (C, target_h, target_w)."""
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.dim() == 4:
            tensor = tensor.squeeze(0)

        c, h, w = tensor.shape

        if h == target_h and w == target_w:
            return tensor

        pad_h = target_h - h
        pad_w = target_w - w

        # F.pad order is (left, right, top, bottom). The pad value only affects the padded region.
        pad_value = self.pad_value
        if not tensor.is_floating_point():
            pad_value = int(pad_value)
        return F.pad(tensor, (0, pad_w, 0, pad_h), mode='constant', value=pad_value)

    def _collate_images(
        self,
        images: List[Tensor],
        orientations: Optional[List[int]] = None,
    ) -> Tuple[Tensor, PaddingInfo]:
        """Stack images into a padded batch.

        With ``orientations`` (EXIF 1-8) the post-orientation output size per image is stored in
        the PaddingInfo, so `unpad_output` crops correctly after a transposing orientation.

        Returns:
            (batched_tensor, padding_info)
        """
        padded_h, padded_w, orig_heights, orig_widths = self._compute_padded_dimensions(
            images, orientations
        )

        padded_images = [
            self._pad_tensor(img, padded_h, padded_w)
            for img in images
        ]

        batch = torch.stack(padded_images, dim=0)

        output_heights = None
        output_widths = None
        if orientations is not None:
            output_heights = [
                orig_widths[i] if orientations[i] in _TRANSPOSING_ORIENTATIONS else orig_heights[i]
                for i in range(len(images))
            ]
            output_widths = [
                orig_heights[i] if orientations[i] in _TRANSPOSING_ORIENTATIONS else orig_widths[i]
                for i in range(len(images))
            ]

        padding_info = PaddingInfo(
            original_heights=orig_heights,
            original_widths=orig_widths,
            padded_height=padded_h,
            padded_width=padded_w,
            pad_value=self.pad_value,
            output_heights=output_heights,
            output_widths=output_widths,
        )

        return batch, padding_info

    def _collate_metadata(
        self,
        metadata_list: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Batch metadata dicts into one dict: same-shape tensors are stacked, other values are lists."""
        if not metadata_list:
            return {}

        all_keys = set()
        for meta in metadata_list:
            if meta is not None:
                all_keys.update(meta.keys())

        batched = {}

        for key in all_keys:
            values = []
            for meta in metadata_list:
                if meta is not None:
                    values.append(meta.get(key, None))
                else:
                    values.append(None)

            if all(isinstance(v, Tensor) for v in values if v is not None):
                try:
                    valid_tensors = [v for v in values if v is not None]
                    if valid_tensors:
                        shapes = [v.shape for v in valid_tensors]
                        if len(set(shapes)) == 1:
                            batched[key] = torch.stack([
                                v if v is not None else torch.zeros_like(valid_tensors[0])
                                for v in values
                            ])
                        else:
                            batched[key] = values
                    else:
                        batched[key] = values
                except Exception:
                    batched[key] = values
            else:
                batched[key] = values

        return batched

    def __call__(
        self,
        batch: List[Tuple[Tensor, Dict[str, Any]]]
    ) -> Tuple[Tensor, Any, PaddingInfo]:
        """Collate a list of ``(image, metadata)`` items (or bare images).

        Returns:
            (batched_images (N, C, H, W), batched_metadata (dict or Metadata), padding_info)
        """
        images = []
        metadata_list = []

        for item in batch:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                images.append(item[0])
                metadata_list.append(item[1])
            else:
                images.append(item)
                metadata_list.append({})

        # Orientations drive square-padding and the post-orientation sizes in PaddingInfo.
        orientations = self._extract_orientations_from_metadata_list(metadata_list)

        batched_images, padding_info = self._collate_images(images, orientations)

        if self.return_metadata_batch:
            # A failure here should raise.
            from ..metadata.encoder import MetadataEncoder

            batched_metadata: Any = MetadataEncoder().encode_batch(
                metadata_list, device=batched_images.device)
            # __padding_info__ is not a tensor, so it is stored as a uniform field.
            batched_metadata.add('__padding_info__', padding_info, uniform=True)
        else:
            batched_metadata = self._collate_metadata(metadata_list)
            # Modules that need the padding read it from the metadata.
            batched_metadata['__padding_info__'] = padding_info

        return batched_images, batched_metadata, padding_info


def unpad_output(
    output: Tensor,
    padding_info: PaddingInfo
) -> List[Tensor]:
    """Split an (N, C, H, W) pipeline output into per-image tensors cropped to their output sizes.

    Example:
        >>> output = pipeline(batched_images, metadata)
        >>> unpadded = unpad_output(output, padding_info)   # unpadded[i]: (C, H_i, W_i)
    """
    if not padding_info.needs_unpadding:
        return [output[i] for i in range(output.shape[0])]

    results = []
    for i in range(output.shape[0]):
        h_slice, w_slice = padding_info.get_crop_slices(i)
        results.append(output[i, :, h_slice, w_slice])

    return results


def unpad_single(
    tensor: Tensor,
    original_h: int,
    original_w: int
) -> Tensor:
    """Crop a (C, H, W) or (N, C, H, W) tensor to ``original_h`` x ``original_w``."""
    if tensor.dim() == 4:
        return tensor[:, :, :original_h, :original_w]
    elif tensor.dim() == 3:
        return tensor[:, :original_h, :original_w]
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.dim()}D")


def unpad_batch_to_list(
    batch: Tensor,
    original_heights: List[int],
    original_widths: List[int]
) -> List[Tensor]:
    """Like `unpad_output`, but takes explicit per-image heights and widths instead of a PaddingInfo."""
    results = []
    for i, (h, w) in enumerate(zip(original_heights, original_widths)):
        results.append(batch[i, :, :h, :w])
    return results


class PaddingAwarePipelineWrapper:
    """Pads a list of images, runs the pipeline, and unpads the results.

    Example:
        >>> wrapper = PaddingAwarePipelineWrapper(pipeline)
        >>> results = wrapper.process_batch(images, metadata_list)   # results[i] matches images[i]
        >>> result = wrapper.process_single(image, metadata)
    """

    def __init__(
        self,
        pipeline: Any,
        pad_value: float = 0.0,
        pad_to_multiple: int = 1
    ):
        """
        Args:
            pipeline: the ISP pipeline to wrap.
            pad_value, pad_to_multiple: see `ISPCollateFunction`.
        """
        self.pipeline = pipeline
        self.pad_value = pad_value
        self.pad_to_multiple = pad_to_multiple
        self.collate = ISPCollateFunction(
            pad_value=pad_value,
            pad_to_multiple=pad_to_multiple,
            return_metadata_batch=True
        )

    def process_batch(
        self,
        images: List[Tensor],
        metadata_list: List[Dict[str, Any]],
        return_padded: bool = False
    ) -> Union[List[Tensor], Tuple[Tensor, PaddingInfo]]:
        """Run a list of (possibly different-sized) images through the pipeline.

        Returns:
            ``(padded_output, padding_info)`` if ``return_padded``, else a list of unpadded outputs.
        """
        # Missing metadata entries become empty dicts.
        while len(metadata_list) < len(images):
            metadata_list.append({})

        batch_items = list(zip(images, metadata_list))
        batched_images, batched_metadata, padding_info = self.collate(batch_items)

        if hasattr(self.pipeline, 'device'):
            batched_images = batched_images.to(self.pipeline.device)

        with torch.no_grad():
            output = self.pipeline(batched_images, batched_metadata)

        if return_padded:
            return output, padding_info
        else:
            return unpad_output(output, padding_info)

    def process_single(
        self,
        image: Tensor,
        metadata: Dict[str, Any]
    ) -> Tensor:
        """Run one (C, H, W) image through the pipeline; returns a (C, H, W) tensor."""
        results = self.process_batch([image], [metadata])
        return results[0]


def create_collate_fn(
    pad_value: float = 0.0,
    pad_to_multiple: int = 1
) -> ISPCollateFunction:
    """Build an `ISPCollateFunction` with the given padding options."""
    return ISPCollateFunction(
        pad_value=pad_value,
        pad_to_multiple=pad_to_multiple
    )


def pad_images_to_batch(
    images: List[Tensor],
    pad_value: float = 0.0,
    pad_to_multiple: int = 1
) -> Tuple[Tensor, PaddingInfo]:
    """Pad a list of (C, H, W) images into one batch; returns ``(batched_tensor, padding_info)``."""
    collate = ISPCollateFunction(
        pad_value=pad_value,
        pad_to_multiple=pad_to_multiple
    )
    return collate._collate_images(images)


def load_raw_tensor(dng_path: str, device: torch.device = torch.device('cpu')) -> Tensor:
    """Load a DNG's raw data as a (C, H, W) float32 tensor divided by 65535.

    Black and white levels are not applied here; the linearization stage does that. C is 1 for single-plane CFA raws, more for multi-plane DNGs
    (LinearRaw RGB, dual-pixel, pixel-shift).
    """
    # Same reader as core.base: it handles LinearRaw DNGs that LibRaw rejects.
    from ..core.base import _load_raw_tensor

    return _load_raw_tensor(dng_path).to(device)


def collate_dngs(
    dng_paths: List[str],
    device: torch.device = torch.device('cpu'),
    pad_to_multiple: int = 1,
    pad_value: float = 0.0,
    cache_dir: Optional[str] = None,
) -> Tuple[Tensor, 'Metadata', PaddingInfo]:
    """Load DNGs, extract and encode their metadata, and pad the raws into one batch.

    Args:
        dng_paths: DNG file paths.
        pad_to_multiple, pad_value: see `ISPCollateFunction`.
        cache_dir: optional metadata cache directory.

    Returns:
        ``(batched_images (N, 1, H_padded, W_padded), metadata_batch, padding_info)``

    Example:
        >>> images, metadata, padding = collate_dngs(["a.dng", "b.dng"])
        >>> pipeline = StandardPipeline()
        >>> output = pipeline(images, metadata)
        >>> results = unpad_output(output, padding)
    """
    from ..metadata.extractor import MetadataExtractor
    from ..metadata.encoder import MetadataEncoder

    if not dng_paths:
        raise ValueError("dng_paths must be a non-empty list of file paths.")

    extractor = MetadataExtractor(cache_dir=cache_dir)
    encoder = MetadataEncoder()

    raw_images: List[Tensor] = []
    metadata_list: List[Dict[str, Any]] = []

    for path in dng_paths:
        raw = load_raw_tensor(path, device=device)
        raw_images.append(raw)
        # known_shape avoids a second decode for original_height/width.
        metadata_list.append(extractor.extract_from_file(
            path, known_shape=(int(raw.shape[-2]), int(raw.shape[-1]))))

    orientations = ISPCollateFunction._extract_orientations_from_metadata_list(metadata_list)

    collate_fn = ISPCollateFunction(
        pad_value=pad_value,
        pad_to_multiple=pad_to_multiple,
        return_metadata_batch=False,
    )
    batched_images, padding_info = collate_fn._collate_images(raw_images, orientations)
    batched_images = batched_images.to(device)

    metadata_batch = encoder.encode_batch(metadata_list, device=device)

    return batched_images, metadata_batch, padding_info


def collate(items):
    """Stack dataset items `(raw (C, H, W), Metadata)` into `(raw (N, C, H, W), Metadata)`.

    Use it as `DataLoader(dataset, batch_size=4, collate_fn=modisp.data.collate)`. Items must
    share one raw size (patches always do); `RawLoader` groups a dataset by size instead.
    """
    from ..metadata.batch import Metadata
    items = list(items)
    if not items:
        raise ValueError("collate needs at least one item")
    raws = [r for r, _ in items]
    if any(not r.is_floating_point() for r in raws):
        raise TypeError("collate takes float32 items; raw_dtype='uint16' items are for RawLoader")
    shapes = {tuple(r.shape) for r in raws}
    if len(shapes) > 1:
        raise ValueError(
            f"collate needs items of one raw size, got {sorted(shapes)}. "
            "Use modisp.data.RawLoader, which groups a dataset by size, or PatchDataset.")
    metas = [m for _, m in items]
    stacked = Metadata.stack(metas)
    return torch.stack(raws), stacked
