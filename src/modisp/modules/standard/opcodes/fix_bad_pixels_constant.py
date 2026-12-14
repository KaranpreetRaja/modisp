"""FixBadPixelsConstant opcode (DNG opcode ID 4).

Replaces every raw pixel equal to a marker constant (typically 0, written for dead pixels by
CHDK and some phone raw writers) with the average of its same-color neighbors, bit-exact with
the DNG SDK:

  * Green sites (``IsGreen``: ``(row + col + BayerPhase + (BayerPhase >> 1))`` even) use the 4
    diagonal neighbors; red/blue sites use the 4 neighbors at distance 2 along rows and columns.
  * Neighbors that are themselves bad are skipped. With all 4 good the value is
    ``(total + 2) >> 2``, otherwise ``(total + count/2) / count`` (integer division); a pixel
    with no good neighbor is left unchanged.
  * Only single-plane 16-bit images (stage 1 / stage 2 mosaics) are allowed. Reads beyond the
    image edge repeat with period 2 (``SrcRepeat () == (2, 2)``), which keeps the CFA phase.

Row/column parity is evaluated in the coordinates of the image the opcode list runs on.
OpcodeList1 runs on the full stage-1 raw, but the raw input here is already cropped to the
ActiveArea, so the ActiveArea origin is added back. Neighbors outside the ActiveArea are the real
masked stage-1 pixels, supplied as constants by the ``_stage1_halo`` metadata (``base.pad_stage1``).

The replacement is the exact integer result; gradients flow to the neighbors through the
unrounded average (identity backward).
"""

from typing import Dict, List, Optional, Tuple

import torch

from ....core.base import Stage
from ...._lazy_compile import compiler_disable
from ....metadata.batch import Metadata
from .base import (opcode_list_origins, original_extents, pad_stage1, prior_lists,
                                                 scope_opcode_lists, trimmed_extents)

_FIX_BAD_PIXELS_CONSTANT_ID = 4


class FixBadPixelsConstant(Stage):
    """DNG FixBadPixelsConstant opcode (ID 4) - fill marker-valued pixels."""

    OPCODE_IDS = (4,)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'active_area']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag

    @staticmethod
    def _extract_opcodes(opcode_lists: Optional[Dict], list_tag: Optional[int]) -> List[Dict]:
        """Return the FixBadPixelsConstant opcode-data dicts in one image's list, in order."""
        scoped = scope_opcode_lists(opcode_lists, list_tag)
        if not scoped or not isinstance(scoped, dict):
            return []
        out: List[Dict] = []
        for tag_ops in scoped.values():
            if not isinstance(tag_ops, dict) or _FIX_BAD_PIXELS_CONSTANT_ID not in tag_ops:
                continue
            for op in tag_ops[_FIX_BAD_PIXELS_CONSTANT_ID]:
                data = op.data if hasattr(op, 'data') else op
                if isinstance(data, dict) and 'constant' in data:
                    out.append(data)
        return out

    # The compile tracer would unroll this loop per bad pixel, so it runs eagerly.
    @compiler_disable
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
        if x.shape[1] != 1:
            # The DNG SDK throws for multi-plane images.
            raise ValueError("FixBadPixelsConstant requires a single-plane (mosaic) image, "
                             f"got {x.shape[1]} planes")

        # k-th opcode of every image together (practically always just one).
        origins = opcode_list_origins(metadata, batch_size, self.list_tag)
        for k in range(max(len(ops) for ops in per_image_ops)):
            constant, parity = [], []
            for i, ops in enumerate(per_image_ops):
                if k < len(ops):
                    phase = int(ops[k].get('bayer_phase', 0))
                    constant.append(float(ops[k]['constant']))
                    parity.append(origins[i][0] + origins[i][1] + phase + (phase >> 1))
                else:
                    constant.append(-1.0)   # never matches: image left unchanged
                    parity.append(0)
            x = self._repair(x, metadata, constant, parity)
        return x

    def _repair(self, x: torch.Tensor, metadata: Metadata,
               constant: List[float], parity: List[int]) -> torch.Tensor:
        N, _, H, W = x.shape
        device = x.device
        bad_value = torch.tensor(constant, device=device, dtype=x.dtype).view(N, 1, 1, 1)
        parity_t = torch.tensor(parity, device=device).view(N, 1, 1, 1)

        v = x * 65535.0
        v = v + (torch.round(v) - v).detach()   # exact uint16 values, identity backward
        bad = v == bad_value

        # 2-pixel halo: masked stage-1 pixels around an ActiveArea crop, else the SDK's period-2 repeat.
        extents = trimmed_extents(metadata, N, prior_lists(self.list_tag), (H, W)) \
            or original_extents(metadata, N, (H, W))   # a padded batch: each image's own edge
        vp = pad_stage1(v, metadata, self.list_tag, extents=extents)

        rows = torch.arange(H, device=device).view(1, 1, H, 1)
        cols = torch.arange(W, device=device).view(1, 1, 1, W)
        green = ((rows + cols + parity_t) % 2) == 0

        # (diagonal neighbour for green, distance-2 neighbour for red/blue) pairs
        pairs = (((1, 1), (0, 2)), ((1, 3), (4, 2)), ((3, 1), (2, 0)), ((3, 3), (2, 4)))
        total = torch.zeros_like(v)
        count = torch.zeros_like(v)
        for (gr, gc), (cr, cc) in pairs:
            nb = torch.where(green, vp[:, :, gr:gr + H, gc:gc + W], vp[:, :, cr:cr + H, cc:cc + W])
            ok = (nb != bad_value).to(v.dtype)
            total = total + nb * ok
            count = count + ok

        safe = count.clamp(min=1.0)
        exact = torch.where(count == 4, torch.floor((total + 2.0) / 4.0),
                            torch.floor((total + torch.floor(count / 2.0)) / safe))
        avg = total / safe
        fixed = (avg + (exact - avg).detach()) / 65535.0
        return torch.where(bad & (count > 0), fixed, x)

    def extra_repr(self) -> str:
        return f'list_tag={self.list_tag}'
