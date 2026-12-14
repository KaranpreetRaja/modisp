"""DeltaPerRow, DeltaPerColumn, ScalePerRow, ScalePerColumn opcodes (DNG opcode IDs 10-13).

A per-row or per-column offset or gain over an area of the image:

  * The area is Top/Left/Bottom/Right in the coordinates of the image the opcode list runs on,
    intersected with that image. Every RowPitch-th row from Top and ColPitch-th column from Left
    is touched, over planes [Plane, Plane + Planes) that exist. Row (column) k of the area, in
    pitch steps, uses table entry k.
  * Delta unit: a uint16 stage image (any integer raw, in any list) is read as float with
    ``v * (1/65535)`` and the delta is scaled by 1/65535 too (``BufferPixelType``:
    ``fScale = 1 / 0xFFFF``), so a delta of 6553.5 adds 0.1 of the range. For a floating-point
    stage image the delta is added as is.
  * Delta: ``y = x + delta * scale``; Scale: ``y = (x - b) * s + b``, with b the normalized
    Stage3BlackLevel in lists 2 and 3 (0 for non-enhanced DNGs; the delta scale is multiplied by
    1 - b). The result is pinned to [-1, 1], all in float32.
  * A uint16 stage image stores the result clipped to [0, 1] and rounded
    (``(uint16) (y * 65535 + 0.5f)``), as the DNG SDK does, so the output matches code for code.
    Float stage images keep the pinned value.

The rounding has an identity backward; the clips follow the mode.
"""

from typing import List, Optional

import torch

from ....core.base import Stage
from ...kernels.differentiable_ops import bounded
from ....crops.planner import crop_plans
from ....metadata.batch import Metadata
from .base import (area_span, covers_image, float_stages, list_opcodes,
                                                 load_uint16, opcode_list_origins, stage3_black_levels,
                                                 store_uint16)

DELTA_PER_ROW, DELTA_PER_COLUMN, SCALE_PER_ROW, SCALE_PER_COLUMN = 10, 11, 12, 13

_F32_INV_65535 = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(65535.0, dtype=torch.float32)


class DeltaScalePerRowColumn(Stage):
    """DNG DeltaPerRow / DeltaPerColumn / ScalePerRow / ScalePerColumn (IDs 10-13)."""

    OPCODE_IDS = (DELTA_PER_ROW, DELTA_PER_COLUMN, SCALE_PER_ROW, SCALE_PER_COLUMN)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'active_area', 'raw_is_float', 'raw_is_enhanced',
                         'stage3_black_level']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        N, C, H, W = x.shape
        per_image = list_opcodes(metadata, N, self.list_tag, self.OPCODE_IDS)
        if not any(per_image):
            return x
        origins = opcode_list_origins(metadata, N, self.list_tag)
        is_float = float_stages(metadata, N)
        blacks = stage3_black_levels(metadata, N)
        plans = crop_plans(metadata)
        snap = True
        out = x.clone()
        for i in range(N):
            black = blacks[i] / 65535.0 if self.list_tag != 51008 and blacks[i] else 0.0
            for op in per_image[i]:
                if covers_image(op.data, plans[i] if plans is not None else None):
                    self._apply_one(out, i, op.id, op.data, origins[i], is_float[i], black, snap)
        return out

    def _apply_one(self, out: torch.Tensor, i: int, oid: int, data: dict, origin, is_float: bool,
                   black: float, snap: bool) -> None:
        """Apply one opcode to image i of ``out`` in place (tensor at image coordinates ``origin``)."""
        C, H, W = out.shape[1:]
        rows = area_span(int(data['top']), int(data['bottom']), int(data.get('row_pitch', 1)),
                         origin[0], H)
        cols = area_span(int(data['left']), int(data['right']), int(data.get('col_pitch', 1)),
                         origin[1], W)
        p0 = int(data.get('plane', 0))
        p1 = min(p0 + int(data.get('planes', 1)), C)
        if rows is None or cols is None or p0 >= p1:
            return
        (rs, rk), (cs, ck) = rows, cols
        per_row = oid in (DELTA_PER_ROW, SCALE_PER_ROW)
        values = data['deltas'] if oid in (DELTA_PER_ROW, DELTA_PER_COLUMN) else data['scales']
        full = out[i, p0:p1, rs, cs]
        n = full.shape[1] if per_row else full.shape[2]
        k0 = rk if per_row else ck
        table = torch.tensor(list(values[k0:k0 + n]), dtype=torch.float32, device=out.device)
        # The DNG SDK requires Count to match the area (parse error otherwise); rows or columns
        # past a short table are left alone.
        n = table.numel()
        if n == 0:
            return
        sub = (slice(None), slice(0, n)) if per_row else (slice(None), slice(None), slice(0, n))
        region = full[sub]
        table = table.view(1, -1, 1) if per_row else table.view(1, 1, -1)
        xs = (region if is_float else load_uint16(region)).float()
        if oid in (DELTA_PER_ROW, DELTA_PER_COLUMN):
            scale = torch.tensor(1.0, dtype=torch.float32) if is_float else _F32_INV_65535
            if black:
                scale = scale * torch.tensor(1.0 - black, dtype=torch.float32)
            y = xs + table * scale.to(out.device)
        else:
            b = torch.tensor(black, dtype=torch.float32, device=out.device)
            y = (xs - b) * table + b
        y = (self._opcode_clip(y, -1.0, 1.0) if (self.soft or not self.clip_grad) else bounded(y, -1.0, 1.0)).to(out.dtype)
        if not is_float:
            y = store_uint16(y, snap, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)
        if region.shape == full.shape:
            out[i, p0:p1, rs, cs] = y
        else:
            new = full.clone()
            new[sub] = y
            out[i, p0:p1, rs, cs] = new

    def extra_repr(self) -> str:
        return f'list_tag={self.list_tag}'
