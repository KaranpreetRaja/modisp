"""ProfileLookTable: DNG ProfileLookTable color transform through an HSV-space LUT.

Uses the same HSV LUT interpolation as HueSatMap.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Tuple, Union
import warnings
from ...warnings import MetadataWarning, warn as _warn
import numpy as np

from ...core.base import Stage
from ...metadata.batch import Metadata
from ..kernels.lut_utils import (
    table_encoding_list,
    rgb_to_hsv_dng,
    hsv_to_rgb_dng,
    apply_hsv_lut_single_image,
    apply_hsv_lut_nchw,
)




class ProfileLookTable(Stage):
    """Profile look table applied through an HSV LUT, per-image LUTs allowed.

    Same as HueSatMap. The batch loop is sequential when the tables differ, since their sizes can differ per
    image.
    """
    receptive_field = 0
    in_space = "prophoto"
    out_space = "prophoto"
    # output[..., i, j] depends only on input[..., i, j]: may run in row strips (Pipeline.tile_rows).
    pointwise = True

    required_metadata = ['profile_lut']
    optional_metadata = ['look_table_encoding']
    
    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Move the LUTs to the device and cache them in metadata as _plut_tables (per-image list, entries may
        be None) and _plut_encodings."""
        if '_plut_tables' in metadata:
            return

        N = image_shape[0]
        device = metadata.device
        dtype = torch.float32

        is_uniform = metadata.is_uniform('profile_lut')
        extract_n = 1 if is_uniform else N

        lut_tables = self._extract_lut_list(metadata, 'profile_lut', extract_n)

        for i in range(extract_n):
            if lut_tables[i] is not None:
                if not isinstance(lut_tables[i], torch.Tensor):
                    lut_tables[i] = torch.from_numpy(np.asarray(lut_tables[i])).to(device=device, dtype=dtype)
                else:
                    lut_tables[i] = lut_tables[i].to(device=device, dtype=dtype)

        metadata.add('_plut_tables', lut_tables, uniform=is_uniform)
        metadata.add('_plut_encodings', table_encoding_list(metadata, 'look_table_encoding', extract_n),
                     uniform=is_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply the profile LUT to ``x`` of shape (N, 3, H, W) with per-image LUTs from ``metadata``."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        if x.shape[1] != 3:
            raise ValueError(f"Input tensor must have 3 channels (RGB), got {x.shape[1]} channels")

        if '_plut_tables' in metadata:
            lut_tables = metadata.get('_plut_tables')
            encodings = (metadata.get('_plut_encodings') if '_plut_encodings' in metadata
                         else table_encoding_list(metadata, 'look_table_encoding', len(lut_tables)))
            if len(lut_tables) == 1 and batch_size > 1:
                lut_tables = lut_tables * batch_size
                encodings = list(encodings) * batch_size
        else:
            lut_tables = self._extract_lut_list(metadata, 'profile_lut', batch_size)
            encodings = table_encoding_list(metadata, 'look_table_encoding', batch_size)

        if all(lut is None for lut in lut_tables):
            return x

        return self._apply_profile_lut_batched(x, lut_tables, encodings)
    
    @staticmethod
    def _normalize_lut(
        lut: Union[torch.Tensor, np.ndarray],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the LUT as a (hue, sat, val, 3) tensor on the target device.

        After ``preprocess_metadata`` this is a no-op; the conversions only matter for raw (numpy,
        misplaced, extra leading dims) LUTs from metadata that skipped preprocessing.
        """
        if not isinstance(lut, torch.Tensor):
            lut = torch.from_numpy(np.asarray(lut))
        if lut.device != device or lut.dtype != dtype:
            lut = lut.to(device=device, dtype=dtype)
        # drop leading singleton dims
        while lut.dim() > 4 and lut.shape[0] == 1:
            lut = lut.squeeze(0)
        return lut

    def _apply_profile_lut_batched(
        self,
        rgb_batch: torch.Tensor,
        lut_tables: List[Optional[torch.Tensor]],
        encodings: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Apply per-image LUTs to ``rgb_batch`` (N, 3, H, W) in [0, 1] via lut_utils.apply_hsv_lut_nchw.

        A batch sharing one table object goes through in a single call; otherwise each image uses its own
        table (sizes may differ). Images without a table pass through unchanged.
        """
        batch_size = rgb_batch.shape[0]
        device = rgb_batch.device
        dtype = rgb_batch.dtype
        if encodings is None:
            encodings = [0] * batch_size

        def apply(x, lut, encoding):
            return apply_hsv_lut_nchw(x, lut, softness=self.clip_softness,
                                      clip_grad=self.clip_grad, leaky=self.leaky, encoding=encoding,
                                      tail=self.soft_tail)

        # Fast path: all images share the same LUT object.
        if (batch_size > 1
                and all(l is not None for l in lut_tables)
                and all(l is lut_tables[0] for l in lut_tables)
                and all(e == encodings[0] for e in encodings)):
            lut = self._normalize_lut(lut_tables[0], device, dtype)
            if lut.dim() == 4:
                return apply(rgb_batch, lut, encodings[0])

        results = []
        for i in range(batch_size):
            img = rgb_batch[i:i + 1]  # (1, 3, H, W)
            lut = lut_tables[i] if i < len(lut_tables) else None
            if lut is None:
                results.append(img)
                continue
            lut = self._normalize_lut(lut, device, dtype)
            if lut.dim() != 4:
                _warn("profile_lut", f"the LUT of image {i} has invalid shape {tuple(lut.shape)}; the image is passed through",
                      "pass a 4-D LUT.", MetadataWarning)
                results.append(img)
                continue
            results.append(apply(img, lut, encodings[i]))
        return results[0] if batch_size == 1 else torch.cat(results, dim=0)
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Apply the profile LUT to one image given a plain dict (for testing and debugging).

        Args:
            image: (H, W, 3), (3, H, W) or (1, 3, H, W) tensor, or (H, W, 3) array.
            metadata: dict with 'profile_lut' (required).

        Returns:
            (H, W, 3) tensor.
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        if image.dim() == 4:
            # (1, 3, H, W) -> (H, W, 3)
            image = image.squeeze(0).permute(1, 2, 0)
        elif image.dim() == 3 and image.shape[0] == 3:
            # (3, H, W) -> (H, W, 3)
            image = image.permute(1, 2, 0)
        # else: assume (H, W, 3)
        
        device = image.device
        dtype = image.dtype
        
        lut = metadata.get('profile_lut')
        
        if lut is None:
            return image
        
        if not isinstance(lut, torch.Tensor):
            lut = torch.from_numpy(np.asarray(lut)).to(device=device, dtype=dtype)
        else:
            lut = lut.to(device=device, dtype=dtype)
        
        while lut.dim() > 4 and lut.shape[0] == 1:
            lut = lut.squeeze(0)
        
        result = apply_hsv_lut_single_image(image, lut)
        
        return result
    
    def _extract_lut_list(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int
    ) -> List[Optional[torch.Tensor]]:
        """Per-image list of the LUTs under ``key`` (None where missing)."""
        try:
            lut_list = metadata.per_image(key)
        except KeyError:
            return [None] * batch_size
        
        result = []
        for i in range(batch_size):
            if i < len(lut_list) and lut_list[i] is not None:
                result.append(lut_list[i])
            else:
                result.append(None)
        
        return result
    
    def extra_repr(self) -> str:
        return f'trainable={self.trainable}'


def create_profile_lut_module(trainable: bool = False) -> ProfileLookTable:
    """Create a ProfileLookTable module."""
    return ProfileLookTable(trainable=trainable)