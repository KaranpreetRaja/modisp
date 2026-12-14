"""MapTable opcode (DNG opcode ID 7).

Maps the 16-bit values of a rectangular region of one or more planes through a lookup table:

  * The table holds ``TableSize`` entries; values at or past the end map to the last entry
    (``ReplicateLastEntry`` pads the table to 65536).
  * The opcode always runs on a uint16 buffer (``BufferPixelType`` is ``ttShort``), so the input
    is taken on the uint16 grid and the output is a table entry, exactly representable.
  * ``RowPitch``/``ColPitch`` sub-sample the region; ``plane``/``planes`` select the planes.
  * The black-level-adjusted table for stages 2/3 is only built for a non-zero Stage3BlackLevel,
    which the SDK never sets for a non-enhanced DNG (preserved black levels are not supported),
    so it is omitted.

Area coordinates are those of the image the opcode list runs on. For OpcodeList1 that is the full
stage-1 raw, so the ActiveArea origin is subtracted from the cropped input.

The output is the exact table entry; the gradient is the table's local slope.
"""

from typing import Dict, List, Optional, Tuple

import torch

from ....core.base import Stage
from ....metadata.batch import Metadata
from .base import opcode_list_origins, scope_opcode_lists

_MAP_TABLE_ID = 7


class MapTable(Stage):
    """DNG MapTable opcode (ID 7) - 16-bit lookup table remap."""

    OPCODE_IDS = (7,)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'active_area']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag

    @staticmethod
    def _extract_opcodes(opcode_lists: Optional[Dict], list_tag: Optional[int]) -> List[Dict]:
        """Return the MapTable opcode-data dicts in one image's list, in order."""
        scoped = scope_opcode_lists(opcode_lists, list_tag)
        if not scoped or not isinstance(scoped, dict):
            return []
        out: List[Dict] = []
        for tag_ops in scoped.values():
            if not isinstance(tag_ops, dict) or _MAP_TABLE_ID not in tag_ops:
                continue
            for op in tag_ops[_MAP_TABLE_ID]:
                data = op.data if hasattr(op, 'data') else op
                if isinstance(data, dict) and data.get('table_entries'):
                    out.append(data)
        return out

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        batch_size = x.shape[0]
        try:
            opcode_lists = metadata.per_image('opcode_lists')
        except (KeyError, AttributeError):
            return x

        per_image_ops = [
            self._extract_opcodes(opcode_lists[i] if i < len(opcode_lists) else None, self.list_tag)
            for i in range(batch_size)
        ]
        if not any(per_image_ops):
            return x

        origins = opcode_list_origins(metadata, batch_size, self.list_tag)
        result = x.clone()
        for i in range(batch_size):
            for data in per_image_ops[i]:
                self._apply_one(result, i, data, origins[i])
        return result

    def _apply_one(self, result: torch.Tensor, i: int, data: Dict,
                   origin: Tuple[int, int]) -> None:
        """Apply one MapTable opcode to image i of ``result`` in place."""
        C, H, W = result.shape[1], result.shape[2], result.shape[3]
        top = max(0, min(int(data.get('top', 0)) - origin[0], H))
        bottom = max(top, min(int(data.get('bottom', H)) - origin[0], H))
        left = max(0, min(int(data.get('left', 0)) - origin[1], W))
        right = max(left, min(int(data.get('right', W)) - origin[1], W))
        if bottom <= top or right <= left:
            return
        plane0 = int(data.get('plane', 0))
        planes = int(data.get('planes', 1))
        row_pitch = max(1, int(data.get('row_pitch', 1)))
        col_pitch = max(1, int(data.get('col_pitch', 1)))
        # OpcodeList1 rows/cols keep their parity in stage-1 coordinates.
        top += (row_pitch - (top + origin[0] - int(data.get('top', 0))) % row_pitch) % row_pitch
        left += (col_pitch - (left + origin[1] - int(data.get('left', 0))) % col_pitch) % col_pitch

        table = torch.tensor(data['table_entries'], dtype=result.dtype, device=result.device)
        last = table.numel() - 1
        # Slope to the next entry (0 past the end), for the gradient only.
        slope = torch.cat([table[1:] - table[:-1], table.new_zeros(1)])

        for plane in range(plane0, min(plane0 + planes, C)):
            region = result[i, plane, top:bottom:row_pitch, left:right:col_pitch]
            if region.numel() == 0:
                continue
            leak = None
            if self.leaky:
                # Soft mode: table read at the clipped value, eps * (x - clip(x)) added to the result.
                from ...kernels.differentiable_ops import leaky_split
                region, leak = leaky_split(region, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
            v = region * 65535.0
            idx = torch.round(v).clamp(0, 65535).long().clamp(max=last)
            y = table[idx] + slope[idx] * (v - v.detach())
            y = y / 65535.0
            result[i, plane, top:bottom:row_pitch, left:right:col_pitch] = y if leak is None else y + leak

    def extra_repr(self) -> str:
        return f'list_tag={self.list_tag}'
