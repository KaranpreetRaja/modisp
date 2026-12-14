"""FixBadPixelsList opcode (DNG opcode ID 5) - bad points and bad rectangles.

Repairs the listed bad raw pixels, bit-exact with the DNG SDK, using the SDK's repair routines. Bad points are
repaired first, from the original values: isolated points by ``FixIsolatedPixel`` (directional estimates on the
5x5 CFA neighborhood), the others by ``FixClusteredPixel`` (the first valid neighbor set). Bad rectangles follow,
from the point-repaired image: ``FixSingleColumn`` and ``FixSingleRow`` for isolated one-pixel-wide rectangles,
``FixClusteredRect`` for the rest. ``FixSingleRow`` is processed tile by tile, as the SDK does. The routines'
exact neighbor sets and thresholds follow the SDK source (``dng_bad_pixels.cpp``).

Which repair a pixel gets, and its neighbors, depend only on the list metadata, so the plan is built on the host
and the forward pass is a fixed gather / compute / scatter.

Coordinates are those of the image the opcode list runs on. For OpcodeList1 that is the full stage-1 raw while
the input is ActiveArea-cropped, so the ActiveArea origin is subtracted and image-bounds tests use the stage-1
extent (``_stage1_height/width``). Neighbors just outside the ActiveArea are the real masked pixels from the
``_stage1_halo`` metadata (``base.pad_stage1``).
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch

from ....core.base import Stage
from ...._lazy_compile import compiler_disable
from ....crops.planner import Rect, crop_plans
from ....metadata.batch import Metadata
from .base import (opcode_list_origins, original_extents, pad_stage1, prior_lists,
                                                 scope_opcode_lists, trimmed_extents)

_FIX_BAD_PIXELS_LIST_ID = 5

_PAD = 2        # kBadPointPadding
_RECT_PAD = 4   # kBadRectPadding


def _w(rc: int) -> int:
    """5x5 window index of the SDK's two-digit (row, col) pixel names."""
    return (rc // 10) * 5 + rc % 10


# FixIsolatedPixel: per direction, the estimate pair and the gradient pairs.
_GREEN = (
    ((2, 42), [(2, 42), (11, 31), (13, 33), (1, 21), (3, 23), (21, 41), (23, 43)]),
    ((11, 33), [(11, 33), (2, 24), (20, 42), (1, 23), (10, 32), (12, 34), (21, 43)]),
    ((20, 24), [(20, 24), (11, 13), (31, 33), (10, 12), (30, 32), (12, 14), (32, 34)]),
    ((13, 31), [(13, 31), (2, 20), (24, 42), (3, 21), (14, 32), (12, 30), (23, 41)]),
)
_RED_BLUE = (
    ((2, 42), [(2, 42), (12, 32), (1, 21), (21, 41), (3, 23), (23, 43), (11, 31), (13, 33)]),
    ((0, 44), [(0, 44), (11, 33), (1, 23), (10, 32), (12, 34), (21, 43), (2, 24), (20, 42)]),
    ((20, 24), [(20, 24), (21, 23), (10, 12), (12, 14), (30, 32), (32, 34), (11, 13), (31, 33)]),
    ((4, 40), [(4, 40), (13, 31), (3, 21), (14, 32), (12, 30), (23, 41), (2, 20), (24, 42)]),
)

# FixClusteredPixel neighbor sets, tried in order.
_CLUSTER_SETS = (
    ((-1, 1), (-1, -1), (1, -1), (1, 1)),
    ((-2, 0), (2, 0), (0, -2), (0, 2)),
    ((-2, -2), (-2, 2), (2, -2), (2, 2)),
)

# FixClusteredRect neighbor sets, tried in order (sets 0 and 3 are for green pixels only).
_RECT_SETS = (
    ((-1, 1), (-1, -1), (1, -1), (1, 1)),
    ((-2, 0), (2, 0), (0, -2), (0, 2)),
    ((-2, -2), (-2, 2), (2, -2), (2, 2)),
    ((-1, -3), (-3, -1), (1, -3), (3, -1), (-1, 3), (-3, 1), (1, 3), (3, 1)),
    ((-4, 0), (4, 0), (0, -4), (0, 4)),
    ((-3, -3), (-3, 3), (3, -3), (3, 3)),
    ((-2, -4), (-4, -2), (2, -4), (4, -2), (-2, 4), (-4, 2), (2, 4), (4, 2)),
    ((-4, -4), (-4, 4), (4, -4), (4, 4)),
)


def _g(w: torch.Tensor, rc: int) -> torch.Tensor:
    """Pixel rc (the SDK's two-digit row/column name) of 9x9 windows (P, 9, 9)."""
    return w[:, rc // 10, rc % 10]


def _single_column(w: torch.Tensor, green: torch.Tensor) -> torch.Tensor:
    """Single-column repair for the center pixel of each 9x9 window.

    ``w`` is (P, 9, 9) int64 uint16 values (rows r-4..r+4, columns c-4..c+4), ``green`` (P,) bool.
    Returns the repaired values (P,) int64, using the SDK's uint32 arithmetic for the estimates.
    """
    def a(x, y):
        return (_g(w, x) - _g(w, y)).abs()

    g = lambda rc: _g(w, rc)   # noqa: E731
    split = torch.div((g(22) + g(62) + g(26) + g(66)) * 4 + (g(42) + g(46)) * 8
                      - (g(11) + g(13) + g(15) + g(17)) - (g(31) + g(33) + g(35) + g(37)) * 3
                      - (g(51) + g(53) + g(55) + g(57)) * 3 - (g(71) + g(73) + g(75) + g(77)) + 16,
                      32, rounding_mode='floor')
    s2 = split * 2
    green_est = [g(13) + g(75) + s2, g(33) + g(55) + s2, g(31) + g(57) + s2, g(42) + g(46),
                 g(37) + g(51) + s2, g(35) + g(53) + s2, g(15) + g(73) + s2]
    green_grad = [
        a(13, 75) + a(15, 46) + a(22, 53) + a(35, 66) + a(42, 73) + a(3, 65) + a(23, 85),
        a(33, 55) + a(22, 55) + a(33, 66) + a(13, 35) + a(53, 75) + a(23, 45) + a(43, 65),
        a(31, 57) + a(33, 46) + a(35, 48) + a(40, 53) + a(42, 55) + a(30, 56) + a(32, 58),
        a(42, 46) * 2 + a(33, 35) + a(53, 55) + a(23, 25) + a(43, 45) + a(63, 65),
        a(37, 51) + a(35, 42) + a(33, 40) + a(48, 55) + a(46, 53) + a(38, 52) + a(36, 50),
        a(35, 53) + a(26, 53) + a(35, 62) + a(15, 33) + a(55, 73) + a(25, 43) + a(45, 63),
        a(15, 73) + a(13, 42) + a(26, 55) + a(33, 62) + a(46, 75) + a(5, 63) + a(25, 83),
    ]
    quad = torch.stack([g(33), g(35), g(53), g(55)])
    green_lo = torch.clamp(quad.amin(0) + split, 0, 65535)
    green_hi = torch.clamp(quad.amax(0) + split, 0, 65535)
    rb_est = [g(2) + g(86), g(22) + g(66), g(20) + g(68), g(42) + g(46), g(28) + g(60), g(26) + g(62),
              g(6) + g(82)]
    rb_grad = [
        a(2, 86) + a(13, 55) + a(33, 75) + a(3, 45) + a(23, 65) + a(43, 85),
        a(22, 66) + a(13, 35) + a(33, 55) + a(53, 75) + a(23, 45) + a(43, 65),
        a(20, 68) + a(31, 55) + a(33, 57) + a(23, 47) + a(32, 56) + a(41, 65),
        a(42, 46) + a(33, 35) + a(53, 55) + a(32, 36) + a(43, 43) + a(52, 56),
        a(28, 60) + a(37, 53) + a(35, 51) + a(25, 41) + a(36, 52) + a(47, 63),
        a(26, 62) + a(15, 33) + a(35, 53) + a(55, 73) + a(25, 43) + a(45, 63),
        a(6, 82) + a(15, 53) + a(35, 73) + a(5, 43) + a(25, 63) + a(45, 83),
    ]
    rb_lo = torch.minimum(g(42), g(46))
    rb_hi = torch.maximum(g(42), g(46))
    est = torch.where(green, torch.stack(green_est), torch.stack(rb_est))       # (7, P)
    grad = torch.where(green, torch.stack(green_grad), torch.stack(rb_grad))
    lower = torch.where(green, green_lo, rb_lo)
    upper = torch.where(green, green_hi, rb_hi)
    limit = torch.div(grad.amin(0) * 3, 2, rounding_mode='floor')
    use = grad <= limit
    mask = 0xFFFFFFFF
    total = ((est & mask) * use).sum(0) & mask
    count = torch.clamp(use.sum(0) * 2, min=1)
    estimate = torch.div((total + count // 2) & mask, count, rounding_mode='floor')
    return torch.maximum(lower, torch.minimum(estimate, upper))


def _rects(data: Dict) -> List[Tuple[int, int, int, int]]:
    """The opcode's non-empty bad rectangles (t, l, b, r), sorted, in list coordinates."""
    rects = sorted((int(q['top']), int(q['left']), int(q['bottom']), int(q['right']))
                   for q in data.get('bad_rects') or [])
    return [q for q in rects if q[0] < q[2] and q[1] < q[3]]


def _isolated(rects: List[Tuple[int, int, int, int]], n: int) -> bool:
    """No other rectangle within kBadRectPadding of rectangle n."""
    t, l, b, r = rects[n]
    return not any(m != n and max(t - _RECT_PAD, q[0]) < min(b + _RECT_PAD, q[2]) and
                   max(l - _RECT_PAD, q[1]) < min(r + _RECT_PAD, q[3])
                   for m, q in enumerate(rects))


def _tables(dirs) -> Tuple[torch.Tensor, torch.Tensor]:
    est = torch.tensor([[_w(a), _w(b)] for (a, b), _ in dirs])                  # (4, 2)
    grad = torch.tensor([[[_w(a), _w(b)] for a, b in g] for _, g in dirs])      # (4, T, 2)
    return est, grad


class _ImageMetadata:
    """One image's view of a Metadata, for ``pad_stage1`` on a 1-image slice."""

    def __init__(self, metadata: Metadata, i: int):
        self._metadata, self._i = metadata, i

    def per_image(self, key: str) -> List:
        vals = self._metadata.per_image(key)
        return [vals[self._i] if self._i < len(vals) else vals[0]]

    @property
    def tensors(self) -> Dict:
        """This image's crop plan, for crop_plans()."""
        plans = crop_plans(self._metadata)
        return {} if plans is None else {'_crop_plans': [plans[self._i]]}


class FixBadPixelsList(Stage):
    """DNG FixBadPixelsList opcode (ID 5) - repair listed bad points."""

    OPCODE_IDS = (5,)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'active_area', '_stage1_halo',
                         '_stage1_height', '_stage1_width']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag

    @staticmethod
    def _extract_opcodes(opcode_lists: Optional[Dict], list_tag: Optional[int]) -> List[Dict]:
        """Return the FixBadPixelsList opcode-data dicts in one image's list, in order."""
        scoped = scope_opcode_lists(opcode_lists, list_tag)
        if not scoped or not isinstance(scoped, dict):
            return []
        out: List[Dict] = []
        for tag_ops in scoped.values():
            if not isinstance(tag_ops, dict) or _FIX_BAD_PIXELS_LIST_ID not in tag_ops:
                continue
            for op in tag_ops[_FIX_BAD_PIXELS_LIST_ID]:
                data = op.data if hasattr(op, 'data') else op
                if isinstance(data, dict) and 'bad_points' in data:
                    out.append(data)
        return out

    @staticmethod
    def _plan(data: Dict, origin: Tuple[int, int], H: int, W: int,
              bounds: Tuple[int, int, int, int]) -> Dict[str, List]:
        """Host-side repair plan for one opcode, in tensor (cropped) coordinates.

        ``bounds`` (t, l, b, r) is the SDK image bounds in those coordinates (the stage-1 raw for
        OpcodeList1), at most the padding beyond the tensor.
        """
        top, left = origin
        phase = int(data.get('bayer_phase', 0))
        rects = [(t - top, l - left, b - top, r - left) for t, l, b, r in _rects(data)]
        pts = [(int(p['row']) - top, int(p['column']) - left) for p in data.get('bad_points') or []]
        # Points farther out cannot influence the tensor: a point repair reads 2 pixels, a rectangle's up to 4.
        reach = _PAD + (_RECT_PAD if rects else 0)
        pts = [(r, c) for r, c in pts if -reach <= r < H + reach and -reach <= c < W + reach]
        listed = Counter(pts)

        def is_green(r: int, c: int) -> bool:
            return ((r + top + c + left + phase + (phase >> 1)) & 1) == 0

        bt, bl, bb, br = bounds

        def in_rect(r: int, c: int) -> bool:
            return any(q[0] <= r < q[2] and q[1] <= c < q[3] for q in rects)

        def in_image(r: int, c: int) -> bool:
            return bt <= r < bb and bl <= c < br

        def is_valid(r: int, c: int) -> bool:
            return in_image(r, c) and (r, c) not in listed and not in_rect(r, c)

        def touches_rect(t: int, l: int, b: int, r: int) -> bool:
            return any(max(t, q[0]) < min(b, q[2]) and max(l, q[1]) < min(r, q[3]) for q in rects)

        plan = {'iso_green': [], 'iso_rb': [], 'cl_pos': [], 'cl_nbrs': [],
                'rect_pos': [], 'rect_nbrs': [], 'col_pos': [], 'col_green': [],
                'row_runs': [], 'bounds': bounds,
                # is_green(r, c) == ((r + c + phase) & 1) == 0 in tensor coordinates
                'phase': top + left + phase + (phase >> 1)}
        # The tensor, plus the pixels a rectangle repair reads
        lo_r, hi_r = (-_RECT_PAD, H + _RECT_PAD) if rects else (0, H)
        lo_c, hi_c = (-_RECT_PAD, W + _RECT_PAD) if rects else (0, W)
        for r, c in sorted(set(pts)):
            if not (lo_r <= r < hi_r and lo_c <= c < hi_c and in_image(r, c)):
                continue
            isolated = sum(listed[(r + dr, c + dc)]
                           for dr in range(-_PAD, _PAD + 1)
                           for dc in range(-_PAD, _PAD + 1)) == 1 and \
                not touches_rect(r - _PAD, c - _PAD, r + _PAD + 1, c + _PAD + 1)
            if isolated and bt + _PAD <= r < bb - _PAD and bl + _PAD <= c < br - _PAD:
                plan['iso_green' if is_green(r, c) else 'iso_rb'].append((r, c))
                continue
            green = is_green(r, c)
            for k, offsets in enumerate(_CLUSTER_SETS):
                if k == 0 and not green:
                    continue
                nbrs = [(r + dr, c + dc) for dr, dc in offsets if is_valid(r + dr, c + dc)]
                if nbrs:
                    plan['cl_pos'].append((r, c))
                    plan['cl_nbrs'].append(nbrs)
                    break
            # else: no valid neighbor; the SDK leaves the pixel as is

        for n, (t, l, b, r) in enumerate(rects):
            isolated = _isolated(rects, n)
            # only the part inside both the image and the tensor is repaired
            rows = range(max(t, bt, 0), min(b, bb, H))
            cols = range(max(l, bl, 0), min(r, br, W))
            if isolated and r == l + 1 and l >= bl + 2 and r <= br - 2:
                for rr in rows:
                    for cc in cols:
                        plan['col_pos'].append((rr, cc))
                        plan['col_green'].append(is_green(rr, cc))
                continue
            if isolated and b == t + 1 and t >= bt + 2 and b <= bb - 2:
                # FixSingleRow: per SDK tile (see _single_rows), on the columns inside the image
                cs = range(max(l, bl), min(r, br))
                if len(cs):
                    plan['row_runs'].append((t, cs.start, cs.stop, is_green(t, cs.start)))
                continue
            for rr in rows:
                for cc in cols:
                    green = is_green(rr, cc)
                    for k, offsets in enumerate(_RECT_SETS):
                        if not green and (offsets[0][0] & 1) == 1:
                            continue
                        nbrs = [(rr + dr, cc + dc) for dr, dc in offsets
                                if in_image(rr + dr, cc + dc) and not in_rect(rr + dr, cc + dc)]
                        if nbrs:
                            plan['rect_pos'].append((rr, cc))
                            plan['rect_nbrs'].append(nbrs)
                            break
                    # else: no valid neighbor; left as is
        return plan

    def input_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        """Input a crop needs for ``rect`` of the output, when the list has bad rectangles.

        A rectangle repair reads 4 pixels out, from points repaired from 2 pixels further.
        FixSingleRow also writes 4 rows up and 4 columns right of the pixel it repairs, and each
        write feeds the next ones along its SDK tile from the tile's first column (see
        _single_rows), so it needs its 9 rows and every column back to where that chain starts.
        Points alone need 2 pixels (OpcodeListOperations.input_rect).
        """
        lists = metadata.per_image('opcode_lists') if 'opcode_lists' in metadata else []
        ops = [d for d in self._extract_opcodes(lists[i] if i < len(lists) else None, self.list_tag)
               if d.get('bad_rects')]
        if not ops:
            return rect
        at, al, IH, IW = 0, 0, ctx.full_height, ctx.full_width
        if self.list_tag == 51008:
            try:
                a = metadata.per_image('active_area')[i]
                at, al = int(a[0]), int(a[1])
                IH = int(metadata.per_image('_stage1_height')[i])
                IW = int(metadata.per_image('_stage1_width')[i])
            except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                IH, IW = ctx.full_height + at, ctx.full_width + al
        from .warp_rectilinear import _sdk_tile_size
        tw = _sdk_tile_size(IW)
        want = rect.shifted(at, al)                       # list coordinates
        need = want.expanded(_PAD + _RECT_PAD)
        for data in ops:
            rects = _rects(data)
            for n, (t, l, b, r) in enumerate(rects):
                if not (b == t + 1 and t >= 2 and b <= IH - 2 and (r != l + 1 or l < 2 or r > IW - 2)
                        and _isolated(rects, n)) or not want.top <= t - 4 < want.bottom:
                    continue
                c0, c1 = max(l, 0), min(r, IW)
                lo, hi = max(c0 + 4, want.left), min(c1 + 4, want.right)
                if lo >= hi:
                    continue
                start = max(c0, lo // tw * tw) - 4 - _PAD   # the chain of the first tile written
                need = need.union(Rect(t - 4 - _PAD, start, 9 + 2 * _PAD, hi + _PAD - start))
        return need.shifted(-at, -al).clipped(ctx.full_height, ctx.full_width)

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
            raise ValueError("FixBadPixelsList requires a single-plane (mosaic) image, "
                             f"got {x.shape[1]} planes")

        origins = opcode_list_origins(metadata, batch_size, self.list_tag)
        H, W = x.shape[-2], x.shape[-1]
        plans = crop_plans(metadata)
        if plans is None:
            # Each image's own size: a padded batch's smaller images end before the tensor does.
            extents = trimmed_extents(metadata, batch_size, prior_lists(self.list_tag), (H, W)) \
                or original_extents(metadata, batch_size, (H, W))
            extents = [(min(h, H), min(w, W)) for h, w in extents]
            full = list(extents)
        else:
            full = [(p.full_height, p.full_width) for p in plans]
            extents = [(p.window.height, p.window.width) for p in plans]
        if self.list_tag == 51008:
            try:
                hs = metadata.per_image('_stage1_height')
                ws = metadata.per_image('_stage1_width')
                full = [(int(hs[i]), int(ws[i])) if hs[i] and ws[i] else
                        (full[i][0] + (origins[i][0] if plans is None else origins[i][0] - plans[i].window.top),
                         full[i][1] + (origins[i][1] if plans is None else origins[i][1] - plans[i].window.left))
                        for i in range(batch_size)]
            except (KeyError, AttributeError, IndexError, TypeError):
                pass
        out = []
        for i in range(batch_size):
            img = x[i:i + 1]
            if plans is None or plans[i].placed:
                for data in per_image_ops[i]:
                    # SDK image bounds in tensor coordinates, clipped to the padding
                    pad = self._pad(data)
                    t, l = origins[i]
                    h, w = extents[i]
                    bounds = (max(-t, -pad), max(-l, -pad),
                              min(full[i][0] - t, h + pad), min(full[i][1] - l, w + pad))
                    plan = self._plan(data, origins[i], h, w, bounds)
                    plan['image'] = (-t, -l, full[i][0] - t, full[i][1] - l)
                    img = self._repair(img, metadata, i, plan, pad, extents[i])
            out.append(img)
        return torch.cat(out)

    @staticmethod
    def _pad(data: Dict) -> int:
        """Pixels read beyond the tensor: 2 for points, 6 with rectangles."""
        return _PAD + _RECT_PAD if data.get('bad_rects') else _PAD

    def _repair(self, img: torch.Tensor, metadata: Metadata, i: int,
                plan: Dict[str, List], pad: int = _PAD,
                extent: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """Repair image ``img`` (1, 1, H, W), batch index ``i``, following ``plan``."""
        device = img.device
        H, W = img.shape[-2:]
        v = img * 65535.0
        v = v + (torch.round(v) - v).detach()   # exact uint16 values, identity backward
        extents = [extent] if extent is not None else None
        vp = pad_stage1(v, _ImageMetadata(metadata, i), self.list_tag, pad, extents)
        Wp = W + 2 * pad
        flat = vp.reshape(-1)

        def at(r: int, c: int) -> int:
            return (r + pad) * Wp + (c + pad)

        def estimate(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            exact = torch.floor((total + torch.floor(count / 2.0)) / count)
            avg = total / count
            return avg + (exact - avg).detach()

        # bad points
        pos_parts, val_parts = [], []
        win = torch.arange(-_PAD, _PAD + 1, device=device)
        win = (win[:, None] * Wp + win[None, :]).reshape(-1)                   # (25,)
        for key, dirs in (('iso_green', _GREEN), ('iso_rb', _RED_BLUE)):
            if not plan[key]:
                continue
            pos = torch.tensor([at(r, c) for r, c in plan[key]], device=device)
            w = flat[pos[:, None] + win]                                          # (P, 25)
            est_t, grad_t = (t.to(device) for t in _tables(dirs))
            est = w[:, est_t].sum(-1)                                             # (P, 4)
            grad = (w[:, grad_t[..., 0]] - w[:, grad_t[..., 1]]).abs().sum(-1)    # (P, 4)
            min_grad = grad.min(-1, keepdim=True).values
            use = (grad <= torch.floor(min_grad * 3.0 / 2.0)).to(v.dtype).detach()
            total = (est * use).sum(-1)
            count = (2.0 * use).sum(-1)
            pos_parts.append(plan[key])
            val_parts.append(estimate(total, count))

        if plan['cl_pos']:
            k = max(len(n) for n in plan['cl_nbrs'])
            nbr = [[at(r, c) for r, c in n] + [0] * (k - len(n)) for n in plan['cl_nbrs']]
            mask = [[1.0] * len(n) + [0.0] * (k - len(n)) for n in plan['cl_nbrs']]
            nbr = torch.tensor(nbr, device=device)
            mask = torch.tensor(mask, device=device, dtype=v.dtype)
            total = (flat[nbr] * mask).sum(-1)
            pos_parts.append(plan['cl_pos'])
            val_parts.append(estimate(total, mask.sum(-1)))

        rects = plan['rect_pos'] or plan['col_pos'] or plan['row_runs']
        out = img.reshape(-1)
        points = [p for part in pos_parts for p in part]
        if points:
            fixed = torch.cat(val_parts)
            inside = [k for k, (r, c) in enumerate(points) if 0 <= r < H and 0 <= c < W]
            if inside:
                idx = torch.tensor([points[k][0] * W + points[k][1] for k in inside], device=device)
                out = out.index_put((idx,), fixed[torch.tensor(inside, device=device)] / 65535.0)
            if rects:
                # Rectangles read the repaired points (ProcessArea repairs the points in the
                # source buffer first, then re-derives its repeated border from that image).
                halo = _ImageMetadata(metadata, i).per_image('_stage1_halo')[0] \
                    if self.list_tag == 51008 else None
                if halo is not None:
                    # real masked pixels around the ActiveArea: repair in place
                    pidx = torch.tensor([at(r, c) for r, c in points], device=device)
                    flat = flat.index_put((pidx,), fixed)
                else:
                    vq = out.reshape(1, 1, H, W) * 65535.0
                    vq = vq + (torch.round(vq) - vq).detach()
                    flat = pad_stage1(vq, _ImageMetadata(metadata, i), self.list_tag, pad, extents).reshape(-1)

        if not rects:
            return out.reshape(1, 1, H, W)

        # bad rectangles, from the point-repaired values
        r_pos, r_val = [], []
        if plan['rect_pos']:
            k = max(len(n) for n in plan['rect_nbrs'])
            nbr = torch.tensor([[at(r, c) for r, c in n] + [0] * (k - len(n)) for n in plan['rect_nbrs']],
                               device=device)
            mask = torch.tensor([[1.0] * len(n) + [0.0] * (k - len(n)) for n in plan['rect_nbrs']],
                                device=device, dtype=v.dtype)
            r_pos += plan['rect_pos']
            r_val.append(estimate((flat[nbr] * mask).sum(-1), mask.sum(-1)))
        w9 = torch.arange(-_RECT_PAD, _RECT_PAD + 1, device=device)
        w9 = w9[:, None] * Wp + w9[None, :]                                       # (9, 9)
        if plan['col_pos']:
            pos = torch.tensor([at(r, c) for r, c in plan['col_pos']], device=device)
            w = flat[pos[:, None, None] + w9]                                     # (P, 9, 9)
            green = torch.tensor(plan['col_green'], device=device)
            exact = _single_column(torch.round(w.detach()).long(), green).to(v.dtype)
            # gradient surrogate: mean of the nearest same-color pair
            surrogate = (w[:, 4, 2] + w[:, 4, 6]) / 2.0
            r_pos += plan['col_pos']
            r_val.append(surrogate + (exact - surrogate).detach())
        if plan['row_runs']:
            positions, values = self._single_rows(flat, plan, pad, H, W)
            if positions:
                idx = torch.tensor([at(r, c) for r, c in positions], device=device)
                r_pos += positions
                r_val.append(flat[idx] + (torch.tensor(values, device=device, dtype=v.dtype) - flat[idx]).detach())
        if not r_pos:
            return out.reshape(1, 1, H, W)
        idx = torch.tensor([r * W + c for r, c in r_pos], device=device)
        out = out.index_put((idx,), torch.cat(r_val) / 65535.0)
        return out.reshape(1, 1, H, W)

    @staticmethod
    def _single_rows(flat: torch.Tensor, plan: Dict, pad: int, H: int, W: int):
        """FixSingleRow as the SDK runs it: per tile, in column order, writing to (r - 4, c + 4).

        ``flat`` is the point-repaired padded image. Returns the changed tensor positions and
        their (int) values.
        """
        from .warp_rectilinear import _sdk_tile_size
        it, il, ib, ir = plan['image']                           # SDK image bounds, tensor coordinates
        th, tw = _sdk_tile_size(ib - it), _sdk_tile_size(ir - il)
        img = torch.round(flat.detach()).long().reshape(H + 2 * pad, W + 2 * pad)
        out = {}
        for row, c0, c1, _ in plan['row_runs']:
            if row - 4 < -pad or row + 5 > H + pad or not 0 <= row - 4 < H:
                continue    # its writes miss the tensor, or (a crop's margin) its reads
            ty = it + (row - it) // th * th                      # the tile row holding the bad row
            band = img[row - 4 + pad:row + 5 + pad]              # the 9 rows a repair reads
            for tx in range(il + (c0 - il) // tw * tw, c1, tw):  # each tile across the run
                if max(c0, tx) - 4 < -pad or tx + tw <= 0 or tx >= W:
                    # crop margin: the chain starts before the data, or no write lands in the
                    # tensor (input_rect keeps both away from the requested pixels)
                    continue
                work = band.clone()                              # this tile's source buffer
                for c in range(max(c0, tx), min(c1, tx + tw, W + pad - 4)):
                    win = work[:, c - 4 + pad:c + 5 + pad].t()
                    green = ((row + c + plan['phase']) & 1) == 0
                    e = int(_single_column(win[None], torch.tensor([green]))[0])
                    work[0, c + 4 + pad] = e
                    r, cc = row - 4, c + 4
                    # kept only inside this tile and the tensor
                    if ty <= r < ty + th and tx <= cc < tx + tw and 0 <= r < H and 0 <= cc < W:
                        out[(r, cc)] = e
        return list(out), list(out.values())

    def extra_repr(self) -> str:
        return f'list_tag={self.list_tag}'
