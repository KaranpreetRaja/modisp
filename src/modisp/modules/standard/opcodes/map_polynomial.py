"""MapPolynomial opcode (DNG opcode ID 8).

Applies a per-pixel polynomial ``y = c0 + c1*x + c2*x^2 + ... + cN*x^N`` over a rectangular
region of one or more planes, matching the DNG SDK:

  * Sign-aware Horner scheme. For x >= 0 it is the ordinary ``c0 + x*(c1 + x*(c2 + ...))``; for
    x < 0 the SDK negates ``x`` inside the nesting, ``c0 + x*(c1 - x*(c2 - ...))``. Both reduce to
    one vectorized recurrence ``h = c[j] + |x|*h`` followed by ``y = c0 + x*h``, which matches the
    SDK's explicit degree 1-4 kernels bit for bit.
  * The result is clipped to [-1, 1] (``Pin_real32``).
  * Black-level compensation (stages 2/3): with ``b = blackLevel/65535`` the input is pre-scaled
    ``x' = x/(1-b) + (1 - 1/(1-b))`` (black maps to 0), and the output post-scaled
    ``y' = y*(1-b) + b``. blackLevel is the negative's Stage3BlackLevel.
  * ``RowPitch``/``ColPitch`` sub-sample the region; ``plane``/``planes`` select the planes.

MapPolynomial can appear in any opcode list and is applied by the parent that owns that list. On
the stage-1 (raw uint16) image of OpcodeList1 the SDK rescales the coefficients so the polynomial
acts on raw codes (``BufferPixelType``: ``c32[j] = c[j] * 65535^(j-1)`` on the x = v / 65535 float
buffer) and applies no black-level adjustment; area coordinates there are stage-1 ones (the
ActiveArea origin is added back).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ....core.base import Stage
from ...kernels.differentiable_ops import bounded
from ....crops.planner import crop_plans, stage_rects
from ....metadata.batch import Metadata
from .base import (covers_image, float_stages, load_uint16, opcode_list_origins,
                                                 scope_opcode_lists, store_uint16)

_MAP_POLYNOMIAL_ID = 8


class MapPolynomial(Stage):
    """DNG MapPolynomial opcode (ID 8) - per-pixel polynomial remap."""

    OPCODE_IDS = (8,)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'stage3_black_level']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        # Opcode list to read (51008/51009/51022); None searches all lists.
        self.list_tag = list_tag

    @staticmethod
    def _extract_opcodes(opcode_lists: Optional[Dict], list_tag: Optional[int]) -> List[Dict]:
        """Return the MapPolynomial opcode-data dicts in one image's list, in order."""
        scoped = scope_opcode_lists(opcode_lists, list_tag)
        if not scoped or not isinstance(scoped, dict):
            return []
        out: List[Dict] = []
        for tag_ops in scoped.values():
            if not isinstance(tag_ops, dict) or _MAP_POLYNOMIAL_ID not in tag_ops:
                continue
            for op in tag_ops[_MAP_POLYNOMIAL_ID]:
                data = op.data if hasattr(op, 'data') else op
                if isinstance(data, dict) and 'Coefficient' in data:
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

        stage1 = self.list_tag == 51008
        # Stage3BlackLevel only applies to stages 2 and 3
        black_levels = [0.0] * batch_size if stage1 else self._black_levels(metadata, batch_size)
        rects = stage_rects(metadata, self.list_tag, batch_size)
        plans = crop_plans(metadata)
        origins = opcode_list_origins(metadata, batch_size, self.list_tag) if stage1 else None
        floats = float_stages(metadata, batch_size)
        snap = True

        result = x.clone()
        for i in range(batch_size):
            ops = per_image_ops[i]
            if not ops:
                continue
            black = black_levels[i]
            origin = (0, 0) if rects is None or not rects[i] else rects[i][:2]
            if stage1:
                origin = origins[i]
            for data in ops:
                if covers_image(data, plans[i] if plans is not None else None):
                    self._apply_one(result, i, data, black, origin, stage1,
                                    uint16=snap and not floats[i])
        return result

    @staticmethod
    def _black_levels(metadata: Metadata, batch_size: int) -> List[float]:
        """Per-image Stage3BlackLevel (uint16), 0 if absent."""
        try:
            vals = metadata.per_image('stage3_black_level')
        except (KeyError, AttributeError):
            return [0.0] * batch_size
        out: List[float] = []
        for i in range(batch_size):
            v = vals[i] if i < len(vals) and vals[i] is not None else 0
            try:
                if hasattr(v, 'item'):
                    v = v.item() if v.numel() == 1 else float(v.reshape(-1)[0])
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(0.0)
        return out

    def _apply_one(self, result: torch.Tensor, i: int, data: Dict, black_level: float,
                   origin: Tuple[int, int] = (0, 0), stage1: bool = False, uint16: bool = False) -> None:
        """Apply one MapPolynomial opcode to image i of ``result`` in place.

        ``origin`` is the tensor's (top, left) in image coordinates. ``stage1``: the image is the
        uint16 stage-1 raw, whose coefficients get rescaled. ``uint16``: the stage image is uint16,
        so the input is read as ``v * (1.0f / 65535)`` and the result stored back rounded.
        """
        C, H, W = result.shape[1], result.shape[2], result.shape[3]

        top = int(data.get('top', 0)) - origin[0]
        left = int(data.get('left', 0)) - origin[1]
        bottom = int(data.get('bottom', H + origin[0])) - origin[0]
        right = int(data.get('right', W + origin[1])) - origin[1]
        plane0 = int(data.get('plane', 0))
        planes = int(data.get('planes', 1))
        row_pitch = max(1, int(data.get('RowPitch', 1)))
        col_pitch = max(1, int(data.get('ColPitch', 1)))
        coeffs = [float(c) for c in data.get('Coefficient', [])]
        degree = int(data.get('Degree', len(coeffs) - 1))
        if degree < 0 or not coeffs:
            return
        if stage1:
            # BufferPixelType for ttShort: factor starts at 1/65535 and is multiplied by 65535
            # per degree, in real64; each coefficient is then rounded to real32.
            factor, scaled = 1.0 / 65535.0, []
            for c in coeffs[:degree + 1]:
                scaled.append(float(np.float32(c * factor)))
                factor *= 65535.0
            coeffs = scaled

        # Limit the region to the image, keeping the pitch phase
        first_row, first_col = top, left
        top = max(0, min(top, H))
        bottom = max(top, min(bottom, H))
        left = max(0, min(left, W))
        right = max(left, min(right, W))
        top += (row_pitch - (top - first_row) % row_pitch) % row_pitch
        left += (col_pitch - (left - first_col) % col_pitch) % col_pitch
        if bottom <= top or right <= left:
            return

        if black_level != 0.0:
            bo2 = black_level / 65535.0
            bs2 = 1.0 - bo2
            bs1 = (1.0 / bs2) if bs2 != 0.0 else 0.0
            bo1 = 1.0 - bs1
        else:
            bs1 = bs2 = 1.0
            bo1 = bo2 = 0.0

        for plane in range(plane0, min(plane0 + planes, C)):
            region = result[i, plane, top:bottom:row_pitch, left:right:col_pitch]
            if region.numel() == 0:
                continue
            # region is overwritten below; autograd needs the original x
            x = region.clone() if region.requires_grad else region
            if uint16:
                x = load_uint16(x)
            if black_level != 0.0:
                x = x * bs1 + bo1
            y = self._eval_poly(x, coeffs, degree)
            y = self._opcode_clip(y, -1.0, 1.0) if (self.soft or not self.clip_grad) else bounded(y, -1.0, 1.0)
            if black_level != 0.0:
                y = y * bs2 + bo2
            if uint16:
                y = store_uint16(y, True, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)
            result[i, plane, top:bottom:row_pitch, left:right:col_pitch] = y

    @staticmethod
    def _eval_poly(x: torch.Tensor, coeffs: List[float], degree: int) -> torch.Tensor:
        """Polynomial evaluation as the DNG SDK's arm64 build computes it.

        Degrees 1-4: sign-aware Horner, ``h = c[degree]; h = c[j] + |x| * h`` down to j = 1, then
        ``y = c[0] + x * h``. Degrees 5-8: power sum ``y = c0 +/- sum c[j] |x|^j`` (minus for
        x < 0), with ``|x|^j`` accumulated by multiplication. Coefficients are real32 and every
        multiply-add is fused (one rounding); this is reproduced in float64, where the products
        are exact. The plain float32 evaluation carries the gradient.
        """
        c = [float(np.float32(v)) for v in coeffs[:degree + 1]]
        if degree == 0:
            return torch.full_like(x, c[0])
        a = x.abs()
        # float32 surrogate for the gradient
        h = torch.full_like(x, c[degree])
        for j in range(degree - 1, 0, -1):
            h = c[j] + a * h
        plain = c[0] + x * h
        # float64 on the host (Metal has no float64)
        xd, ad = x.detach().cpu().double(), a.detach().cpu().double()
        if degree <= 4:
            hd = torch.full_like(xd, c[degree])
            for j in range(degree - 1, 0, -1):
                hd = (c[j] + ad * hd).float().double()
            exact = (c[0] + xd * hd).float()
        else:
            sign = torch.where(xd < 0, -1.0, 1.0).double()
            yd = torch.full_like(xd, c[0])
            xx = ad.float().double()
            for j in range(1, degree + 1):
                yd = (yd + sign * (c[j] * xx)).float().double()
                xx = (xx * ad).float().double()
            exact = yd.float()
            plain = c[0] + sum(c[j] * a ** j * torch.sign(x).where(x != 0, torch.ones_like(x))
                               for j in range(1, degree + 1))
        exact = exact.to(device=x.device, dtype=x.dtype)
        return plain + (exact - plain).detach() if plain.requires_grad else exact
