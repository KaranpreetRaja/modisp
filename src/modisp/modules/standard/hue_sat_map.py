"""HueSatMap: DNG ProfileHueSatMap color adjustment through a hue x saturation (x value) LUT.

Supports 2D and 3D LUTs, per-image LUTs, and dual-illuminant interpolation with weight 'hue_sat_map_weight'.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Tuple, Union
import warnings
import numpy as np

from ...core.base import Stage
from ...metadata.batch import Metadata
from ..kernels.lut_utils import (
    table_encoding_list,
    apply_hsv_lut_batched_nchw,
    rgb_to_hsv_dng,
    hsv_to_rgb_dng,
    interpolate_luts,
    apply_hsv_lut_single_image
)




class HueSatMap(Stage):
    """Hue/saturation/value adjustment through per-image LUTs, with dual-illuminant interpolation.

    Converts to HSV, looks up (hueShift, satScale, valScale) in the table, applies them
    (h' = h + hueShift, s' = min(s * satScale, 1), v' = clip(v * valScale, 0, 1)), and converts back. The batch
    loop is sequential when the tables are not uniform, since their sizes can differ per image.
    """
    receptive_field = 0
    in_space = "prophoto"
    out_space = "prophoto"
    # output[..., i, j] depends only on input[..., i, j]: may run in row strips (Pipeline.tile_rows).
    pointwise = True

    required_metadata = ['hsv_lut_1']
    optional_metadata = ['hsv_lut_2', 'hue_sat_map_weight', 'hue_sat_map_encoding']

    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Move the LUTs to the device and cache them in metadata as _hsm_lut1, _hsm_lut2, _hsm_weights
        (per-image lists; LUTs may be None) and _hsm_encodings."""
        if '_hsm_lut1' in metadata:
            return

        N = image_shape[0]
        device = metadata.device
        dtype = torch.float32

        # The blend weight comes from each row's white balance, not from the table, so the
        # batch is only uniform if the tables AND the weight are (a present key must be uniform).
        is_uniform = all(metadata.is_uniform(k) for k in ('hsv_lut_1', 'hsv_lut_2', 'hue_sat_map_weight')
                         if k in metadata)
        is_uniform = is_uniform and metadata.is_uniform('hsv_lut_1')
        extract_n = 1 if is_uniform else N

        lut_tables_1 = self._extract_lut_list(metadata, 'hsv_lut_1', extract_n)
        lut_tables_2 = self._extract_lut_list(metadata, 'hsv_lut_2', extract_n)
        weights = self._extract_weight_list(metadata, 'hue_sat_map_weight', extract_n)

        for i in range(extract_n):
            if lut_tables_1[i] is not None:
                if not isinstance(lut_tables_1[i], torch.Tensor):
                    lut_tables_1[i] = torch.from_numpy(np.asarray(lut_tables_1[i])).to(device=device, dtype=dtype)
                else:
                    lut_tables_1[i] = lut_tables_1[i].to(device=device, dtype=dtype)
            if lut_tables_2[i] is not None:
                if not isinstance(lut_tables_2[i], torch.Tensor):
                    lut_tables_2[i] = torch.from_numpy(np.asarray(lut_tables_2[i])).to(device=device, dtype=dtype)
                else:
                    lut_tables_2[i] = lut_tables_2[i].to(device=device, dtype=dtype)

        metadata.add('_hsm_lut1', lut_tables_1, uniform=is_uniform)
        metadata.add('_hsm_lut2', lut_tables_2, uniform=is_uniform)
        metadata.add('_hsm_weights', weights, uniform=is_uniform)
        metadata.add('_hsm_encodings', table_encoding_list(metadata, 'hue_sat_map_encoding', extract_n),
                     uniform=is_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply the hue/sat map to ``x`` of shape (N, 3, H, W) with per-image LUTs from ``metadata``."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        if x.shape[1] != 3:
            raise ValueError(f"Input tensor must have 3 channels (RGB), got {x.shape[1]} channels")

        if '_hsm_lut1' in metadata:
            lut_tables_1 = metadata.get('_hsm_lut1')
            lut_tables_2 = metadata.get('_hsm_lut2')
            weights = metadata.get('_hsm_weights')
            encodings = (metadata.get('_hsm_encodings') if '_hsm_encodings' in metadata
                         else table_encoding_list(metadata, 'hue_sat_map_encoding', len(lut_tables_1)))
            if len(lut_tables_1) == 1 and batch_size > 1:
                lut_tables_1 = lut_tables_1 * batch_size
                lut_tables_2 = lut_tables_2 * batch_size
                weights = weights * batch_size
                encodings = list(encodings) * batch_size
        else:
            lut_tables_1 = self._extract_lut_list(metadata, 'hsv_lut_1', batch_size)
            lut_tables_2 = self._extract_lut_list(metadata, 'hsv_lut_2', batch_size)
            weights = self._extract_weight_list(metadata, 'hue_sat_map_weight', batch_size)
            encodings = table_encoding_list(metadata, 'hue_sat_map_encoding', batch_size)
            for i in range(batch_size):
                if lut_tables_1[i] is not None:
                    if not isinstance(lut_tables_1[i], torch.Tensor):
                        lut_tables_1[i] = torch.from_numpy(np.asarray(lut_tables_1[i])).to(device=device, dtype=dtype)
                    else:
                        lut_tables_1[i] = lut_tables_1[i].to(device=device, dtype=dtype)
                if lut_tables_2[i] is not None:
                    if not isinstance(lut_tables_2[i], torch.Tensor):
                        lut_tables_2[i] = torch.from_numpy(np.asarray(lut_tables_2[i])).to(device=device, dtype=dtype)
                    else:
                        lut_tables_2[i] = lut_tables_2[i].to(device=device, dtype=dtype)

        if all(lut is None for lut in lut_tables_1):
            return x

        return apply_hsv_lut_batched_nchw(x, lut_tables_1, lut_tables_2, weights,
                                          softness=self.clip_softness,
                                          clip_grad=self.clip_grad, leaky=self.leaky, encodings=encodings,
                                          tail=self.soft_tail)
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Apply the map to one image given a plain dict.

        Args:
            image: (H, W, 3), (3, H, W) or (1, 3, H, W) tensor, or (H, W, 3) array.
            metadata: dict with 'hsv_lut_1' (required), 'hsv_lut_2' and 'hue_sat_map_weight' (optional).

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
        
        lut1 = metadata.get('hsv_lut_1')
        lut2 = metadata.get('hsv_lut_2')
        g = metadata.get('hue_sat_map_weight')
        
        if lut1 is None:
            return image
        
        if not isinstance(lut1, torch.Tensor):
            lut1 = torch.from_numpy(np.asarray(lut1)).to(device=device, dtype=dtype)
        else:
            lut1 = lut1.to(device=device, dtype=dtype)
        
        if lut2 is not None:
            if not isinstance(lut2, torch.Tensor):
                lut2 = torch.from_numpy(np.asarray(lut2)).to(device=device, dtype=dtype)
            else:
                lut2 = lut2.to(device=device, dtype=dtype)
        
        if g is not None and not isinstance(g, torch.Tensor):
            g = torch.tensor(g, device=device, dtype=dtype)
        
        lut = interpolate_luts(lut1, lut2, g)
        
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
    
    def _extract_weight_list(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int
    ) -> List[Optional[float]]:
        """Per-image list of the weights under ``key`` (None where missing)."""
        try:
            weight_list = metadata.per_image(key)
        except KeyError:
            return [None] * batch_size
        
        result = []
        for i in range(batch_size):
            if i < len(weight_list) and weight_list[i] is not None:
                w = weight_list[i]
                if isinstance(w, torch.Tensor) and w.requires_grad:
                    # A learnable weight g: keep the tensor (float64, so lut1 * g + lut2 * (1 - g) rounds
                    # exactly as with the Python float below; MPS has no float64).
                    w = w.reshape(-1)[0].to(torch.float32 if w.device.type == 'mps' else torch.float64)
                elif isinstance(w, torch.Tensor):
                    w = w.item() if w.numel() == 1 else w.flatten()[0].item()
                elif hasattr(w, '__array__'):
                    w = float(np.asarray(w).flatten()[0])
                else:
                    w = float(w)
                result.append(w)
            else:
                result.append(None)
        
        return result
    
    def extra_repr(self) -> str:
        return f'trainable={self.trainable}'


def create_hue_sat_map_module(trainable: bool = False) -> HueSatMap:
    """Create a HueSatMap module."""
    return HueSatMap(trainable=trainable)