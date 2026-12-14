"""GainMap opcode (lens shading correction): per-pixel gains bilinearly interpolated from a gain table.

    corrected = min(original * interpolated_gain, 1)

Used in OpcodeList1/2 (raw mosaic) or 3 (after demosaic), wherever the DNG places it. See
RadialVignetteCorrection for the FixVignetteRadial opcode.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Union, Tuple
import warnings
import numpy as np

from ....core.base import Stage
from ....crops.planner import crop_plans, stage_rects
from ....metadata.batch import Metadata
from ....crops.geometry import Geometry
from .base import prior_lists
from ...kernels.lens_shading_utils import (
    _sdk_tile_spans,
    sdk_gain_lattice,
    gain_map_on_grid,
    extract_gain_map_opcodes,
    has_gain_map_opcode
)


def _lattice_within(lattice: slice, origin: int, n: int) -> range:
    """Positions lattice.start + k * lattice.step (< lattice.stop) inside [origin, origin + n)."""
    a, p = lattice.start, lattice.step
    first = a if a >= origin else a + -(-(origin - a) // p) * p
    return range(first, min(lattice.stop, origin + n), p)


class GainMap(Stage):
    """GainMap opcode: interpolates a gain table over the opcode's area and multiplies, as the DNG SDK does.

    Operates on normalized images in [0, 1]; the area may skip rows/columns (row_pitch,
    col_pitch); several GainMap opcodes apply in order. Returns early when no image has one.
    """
    
    OPCODE_IDS = (9,)
    required_metadata = ['opcode_lists']
    
    def __init__(self, trainable: bool = False, clip: bool = True,
                 list_tag: Optional[int] = None, **kwargs):
        """
        Args:
            clip: clip the result to [0, 1]
            list_tag: only apply GainMap opcodes from this opcode list (e.g. 51009); None searches all lists
        """
        super().__init__(trainable, **kwargs)
        self.clip = clip
        self.list_tag = list_tag
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache per image opcode dicts (``_gm_opcode_lists``) and a has-GainMap flag (``_gm_has_correction``)."""
        if '_gm_opcode_lists' in metadata:
            return

        N = image_shape[0]
        is_uniform = metadata.is_uniform('opcode_lists')
        extract_n = 1 if is_uniform else N

        opcode_lists = self._extract_opcode_lists(metadata, extract_n)
        has_correction = [
            has_gain_map_opcode({'opcode_lists': ol}) if ol is not None else False
            for ol in opcode_lists
        ]

        metadata.add('_gm_opcode_lists', opcode_lists, uniform=is_uniform)
        metadata.add('_gm_has_correction', has_correction, uniform=is_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply the GainMap opcodes to x, (N, C, H, W) in [0, 1]."""
        batch_size = x.shape[0]

        if '_gm_opcode_lists' in metadata:
            opcode_lists = metadata.get('_gm_opcode_lists')
            has_correction = metadata.get('_gm_has_correction')
            if len(opcode_lists) == 1 and batch_size > 1:
                opcode_lists = opcode_lists * batch_size
                has_correction = has_correction * batch_size
        else:
            opcode_lists = self._extract_opcode_lists(metadata, batch_size)
            has_correction = [
                has_gain_map_opcode({'opcode_lists': ol}) if ol is not None else False
                for ol in opcode_lists
            ]

        if not any(has_correction):
            return x

        # Real (unpadded) size per image: the area and the map's normalized positions are defined
        # on the image's own size, not the padded batch shape.
        real_dims = self._per_image_real_dims(metadata, batch_size, x.shape[-2], x.shape[-1])

        # A crop keeps the full image's coordinates; only the tensor starts further in.
        origins = None
        rects = stage_rects(metadata, self.list_tag, batch_size)
        if rects is not None:
            plans = crop_plans(metadata)
            origins = [r[:2] for r in rects]
            has_correction = [c and p.placed for c, p in zip(has_correction, plans)]
        if self.list_tag == 51008:
            # OpcodeList1: map and area are relative to the whole stage-1 raw page; the tensor
            # (ActiveArea crop) starts at the ActiveArea origin within it.
            from .base import opcode_list_origins
            origins = opcode_list_origins(metadata, batch_size, self.list_tag)
            full = []
            for i in range(batch_size):
                try:
                    h = int(metadata.per_image('_stage1_height')[i])
                    w = int(metadata.per_image('_stage1_width')[i])
                except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                    h, w = real_dims[i][0] + origins[i][0], real_dims[i][1] + origins[i][1]
                full.append((h, w))
            real_dims = full

        from .base import float_stages
        self._float_stage = any(float_stages(metadata, batch_size))
        x_hwc = x.permute(0, 2, 3, 1)
        result_hwc = self._apply_batched_lens_shading(x_hwc, opcode_lists, has_correction,
                                                      real_dims, origins)
        result = result_hwc.permute(0, 3, 1, 2)

        # The DNG SDK stores the result in a uint16 stage image: round to the uint16 grid
        # (identity backward) for bit parity.
        from .base import float_stages
        if not any(float_stages(metadata, batch_size)):
            snapped = torch.round(result * 65535.0) / 65535.0
            result = result + (snapped - result).detach() if result.requires_grad else snapped

        return result
    
    def _extract_opcode_lists(
        self,
        metadata: Metadata,
        batch_size: int
    ) -> List[Optional[Dict]]:
        """Per image, its opcode_lists scoped to ``self.list_tag`` (None when absent)."""
        try:
            opcode_lists = metadata.per_image('opcode_lists')
        except KeyError:
            pass                                          # no opcodes at all: nothing to apply, not worth a warning
            return [None] * batch_size

        from .base import scope_opcode_lists
        result = []
        for i in range(batch_size):
            if i < len(opcode_lists) and opcode_lists[i] is not None:
                result.append(scope_opcode_lists(opcode_lists[i], self.list_tag))
            else:
                result.append(None)

        return result
    
    def _per_image_real_dims(
        self,
        metadata: Metadata,
        batch_size: int,
        fallback_h: int,
        fallback_w: int,
    ) -> List[Tuple[int, int]]:
        """Per image real (unpadded) (H, W), after TrimBounds; the tensor size when metadata has none."""
        geom = Geometry.of(metadata, batch_size)
        trimmed = geom.trimmed(prior_lists(self.list_tag), (fallback_h, fallback_w))
        return trimmed if trimmed is not None else geom.original((fallback_h, fallback_w))

    def _apply_batched_lens_shading(
        self,
        x: torch.Tensor,
        opcode_lists: List[Optional[Dict]],
        has_correction: List[bool],
        real_dims: Optional[List[Tuple[int, int]]] = None,
        origins: Optional[List[Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        """Apply each image's GainMap opcodes to x, (N, H, W, C).

        Loops over the batch because opcodes, gain maps and areas differ per image; the pixels
        of an area are vectorized.

        Args:
            has_correction: per image, whether it has a GainMap
            real_dims: per-image real (H, W) the gain map is defined over (default: the slice's shape)
            origins: per-image (top, left) of the tensor in image coordinates, for a crop
        """
        batch_size = x.shape[0]
        device = x.device

        result = x.clone()

        for i in range(batch_size):
            if not has_correction[i]:
                continue
            bounds = real_dims[i] if real_dims is not None else (
                result[i].shape[0], result[i].shape[1])

            gain_map_opcodes = extract_gain_map_opcodes({'opcode_lists': opcode_lists[i]})
            
            if gain_map_opcodes is None:
                continue
            
            self._apply_single_image_correction(
                result[i], gain_map_opcodes, device, bounds,
                origins[i] if origins is not None else (0, 0)
            )
        
        if self.clip:
            result = self._clip(result)
        
        return result
    
    def _apply_single_image_correction(
        self,
        image: torch.Tensor,
        gain_map_opcodes: List,
        device: torch.device,
        image_bounds: Optional[Tuple[int, int]] = None,
        origin: Tuple[int, int] = (0, 0),
    ) -> torch.Tensor:
        """Apply the GainMap opcodes in order to one image, (H, W, C) or (H, W), in place.

        Args:
            image_bounds: real (H, W) the gain map is defined over (not the padded shape); default image.shape
            origin: (top, left) of the tensor in image coordinates
        """
        result = image
        if image_bounds is None:
            image_bounds = (image.shape[0], image.shape[1])  # (height, width)

        for opcode in gain_map_opcodes:
            if not hasattr(opcode, 'data') or not isinstance(opcode.data, dict):
                continue
            
            result = self._apply_single_opcode(result, opcode.data, image_bounds, device, origin)
        
        return result
    
    def _apply_single_opcode(
        self,
        image: torch.Tensor,
        opcode_data: Dict[str, Any],
        image_bounds: Tuple[int, int],
        device: torch.device,
        origin: Tuple[int, int] = (0, 0),
    ) -> torch.Tensor:
        """Apply one GainMap opcode to image, (H, W, C) or (H, W), in place.

        ``image_bounds``: real (height, width); ``origin``: (top, left) of the tensor in image coordinates.
        """
        height, width = image_bounds
        
        top = opcode_data.get('top', 0)
        left = opcode_data.get('left', 0)
        bottom = opcode_data.get('bottom', height)
        right = opcode_data.get('right', width)
        row_pitch = opcode_data.get('row_pitch', 1)
        col_pitch = opcode_data.get('col_pitch', 1)
        map_points_v = opcode_data.get('map_points_v')
        map_points_h = opcode_data.get('map_points_h')
        map_spacing_v = opcode_data.get('map_spacing_v')
        map_spacing_h = opcode_data.get('map_spacing_h')
        map_origin_v = opcode_data.get('map_origin_v', 0.0)
        map_origin_h = opcode_data.get('map_origin_h', 0.0)
        
        # Gain table (V, H, MapPlanes); a 2D map is a single plane.
        gain_map = opcode_data.get('map_gain_3d')
        if gain_map is None:
            gain_map = opcode_data.get('map_gain_2d')
            if gain_map is None:
                return image
            gain_map = np.asarray(gain_map)[:, :, None]
        if not isinstance(gain_map, torch.Tensor):
            gain_map = torch.from_numpy(np.asarray(gain_map))
        gain_map = gain_map.float().to(device)
        if gain_map.dim() == 2:
            gain_map = gain_map[:, :, None]
        
        # The area's lattice: every row_pitch-th row from top, col_pitch-th column from left.
        from .base import area_span, load_uint16, store_uint16
        full_rows = area_span(int(top), int(bottom), int(row_pitch), 0, int(height))
        full_cols = area_span(int(left), int(right), int(col_pitch), 0, int(width))
        if full_rows is None or full_cols is None:
            return image
        rs, cs = full_rows[0], full_cols[0]
        # Only the part inside the tensor (a crop, or OpcodeList1's ActiveArea).
        t0, l0 = origin
        rows_in = _lattice_within(rs, t0, image.shape[0])
        cols_in = _lattice_within(cs, l0, image.shape[1])
        if not rows_in or not cols_in:
            return image
        # The DNG SDK runs the opcode in tiles of the lattice's bounding box; each tile restarts
        # the column interpolator at its first column.
        last = cs.start + (len(range(cs.start, cs.stop, cs.step)) - 1) * cs.step
        tile = _sdk_tile_spans(cs.start, last + 1)[0]
        size = tile[1] - tile[0]
        starts = [cs.start + -(-((c - cs.start) // size * size) // cs.step) * cs.step for c in cols_in]
        row_span = slice(rows_in[0] - t0, rows_in[-1] - t0 + 1, rs.step)
        col_span = slice(cols_in[0] - l0, cols_in[-1] - l0 + 1, cs.step)

        # DNG SDK: buffer planes [Plane, Plane + Planes) each sample map plane min(plane, MapPlanes - 1).
        squeeze = image.dim() == 2
        if squeeze:
            image = image.unsqueeze(-1)
        num_planes = image.shape[-1]
        first = int(opcode_data.get('plane', 0))
        count = max(1, int(opcode_data.get('planes', 1)))
        by_map_plane: Dict[int, List[int]] = {}
        for c in range(first, min(first + count, num_planes)):
            by_map_plane.setdefault(min(c, gain_map.shape[-1] - 1), []).append(c)

        uint16 = not getattr(self, '_float_stage', False)
        for map_plane, chans in by_map_plane.items():
            gains = sdk_gain_lattice(gain_map[:, :, map_plane].contiguous(), rows_in, cols_in,
                                     starts, int(height), int(width),
                                     float(map_origin_v), float(map_origin_h),
                                     float(map_spacing_v), float(map_spacing_h)).unsqueeze(-1)
            for c in chans:
                current_values = image[row_span, col_span, c:c + 1]
                if uint16:
                    current_values = load_uint16(current_values)
                scaled = current_values * gains.to(current_values.dtype)
                # Upper bound 1.0 (the opcode's min()).
                new_values = self._clip(scaled, None, torch.ones_like(current_values))
                if uint16:
                    new_values = store_uint16(new_values, True, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)
                image[row_span, col_span, c:c + 1] = new_values

        if squeeze:
            image = image.squeeze(-1)
        return image
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Apply GainMap to one image without a Metadata object (testing, debugging).

        Args:
            image: tensor or array in [0, 1], (H, W), (H, W, C), (C, H, W) or (1, C, H, W)
            metadata: dict with 'opcode_lists'

        Returns:
            Tensor of shape (H, W) or (H, W, C)
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()
        
        original_ndim = image.dim()
        if image.dim() == 4:
            image = image.squeeze(0).permute(1, 2, 0)
        elif image.dim() == 3 and image.shape[0] <= 4:
            image = image.permute(1, 2, 0)
        
        device = image.device
        
        gain_map_opcodes = extract_gain_map_opcodes(metadata)
        
        if gain_map_opcodes is None:
            return image
        
        result = self._apply_single_image_correction(image.clone(), gain_map_opcodes, device)
        
        if self.clip:
            result = self._clip(result)
        
        return result
    
    def extra_repr(self) -> str:
        return f'trainable={self.trainable}, clip={self.clip}'


def create_gain_map_module(
    trainable: bool = False,
    clip: bool = True
) -> GainMap:
    """Create a GainMap module."""
    return GainMap(trainable=trainable, clip=clip)


LensShadingCorrection = GainMap
create_lens_shading_correction_module = create_gain_map_module