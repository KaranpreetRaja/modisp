"""Bilinear demosaic kernels for an arbitrary periodic CFA, including staggered layouts.

Reproduces the DNG SDK bilinear demosaic for non-2x2 CFAs and the staggered CFALayouts 2-5 (SuperCCD
style: alternate columns/rows are offset by half a pixel, which doubles one output dimension).
Standard 2x2 Bayer keeps its own fast path.

The kernels depend only on the CFA (pattern, size, layout, plane colors), so they are built once and
cached. Interpolation is a fixed set of shifted, weighted adds, so it is differentiable.

Interpolation runs on a scaled grid: ``2*H`` rows for layouts 2/3, ``2*W`` columns for 4/5, 1:1 for
layout 1. This grid is the demosaiced output size.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import torch

from .differentiable_ops import ste_floor_clamp, ste_round_clamp
from ..._lazy_compile import compiler_disable


def _linear_weight1(d1: int, d2: int) -> float:
    if d1 == d2:
        return 1.0
    return d2 / float(d2 - d1)


def _linear_weight2(d1: int, d2: int) -> float:
    if d1 == d2:
        return 0.0
    return -d1 / float(d2 - d1)


@dataclass(frozen=True)
class CFASpec:
    pattern: Tuple[int, ...]        # flattened CFAPattern, row-major
    pattern_rows: int               # CFAPatternSize.v (base, pre-scale)
    pattern_cols: int               # CFAPatternSize.h (base, pre-scale)
    layout: int                     # CFALayout (1..9)
    plane_colors: Tuple[int, ...]   # CFAPlaneColor, e.g. (0,1,2)

    def base_pattern(self) -> np.ndarray:
        return np.array(self.pattern, dtype=np.int64).reshape(
            self.pattern_rows, self.pattern_cols)


def full_scale(layout: int) -> Tuple[int, int]:
    """Output scale (row, col) for a layout - matches the DNG specification."""
    if layout in (2, 3):
        return (2, 1)
    if layout in (4, 5):
        return (1, 2)
    return (1, 1)


def _build_map(spec: CFASpec, plane_color: int, pat_rows: int, pat_cols: int) -> np.ndarray:
    """Boolean map of where one color is sampled on the scaled pattern grid (layouts 1-5; 6-9 raise)."""
    base = spec.base_pattern()
    m = np.zeros((pat_rows, pat_cols), dtype=bool)
    L = spec.layout
    for j in range(pat_rows):
        for k in range(pat_cols):
            if L == 1:
                m[j, k] = (base[j % spec.pattern_rows, k % spec.pattern_cols] == plane_color)
            elif L == 2:      # even (1-based) cols offset down 1/2 row
                if (j & 1) != (k & 1):
                    m[j, k] = False
                else:
                    m[j, k] = (base[(j >> 1) % spec.pattern_rows, k % spec.pattern_cols] == plane_color)
            elif L == 3:      # even cols offset up 1/2 row
                if (j & 1) == (k & 1):
                    m[j, k] = False
                else:
                    m[j, k] = (base[(j >> 1) % spec.pattern_rows, k % spec.pattern_cols] == plane_color)
            elif L == 4:      # even rows offset right 1/2 col
                if (j & 1) != (k & 1):
                    m[j, k] = False
                else:
                    m[j, k] = (base[j % spec.pattern_rows, (k >> 1) % spec.pattern_cols] == plane_color)
            elif L == 5:      # even rows offset left 1/2 col
                if (j & 1) == (k & 1):
                    m[j, k] = False
                else:
                    m[j, k] = (base[j % spec.pattern_rows, (k >> 1) % spec.pattern_cols] == plane_color)
            else:
                raise NotImplementedError(f"CFALayout {L} not supported")
    return m


def _kernel_for_phase(m: np.ndarray, pat_rows: int, pat_cols: int,
                      pr: int, pc: int) -> List[Tuple[int, int, float]]:
    """Taps [(dRow, dCol, weight)] for one phase, following the SDK kernel cascade."""
    def drow(row, d):
        return (row + pat_rows + d) % pat_rows

    def dcol(col, d):
        return (col + pat_cols + d) % pat_cols

    if m[pr, pc]:
        return [(0, 0, 1.0)]

    n, s = drow(pr, -1), drow(pr, 1)
    w, e = dcol(pc, -1), dcol(pc, 1)
    mNW, mN, mNE = m[n, w], m[n, pc], m[n, e]
    mW, mE = m[pr, w], m[pr, e]
    mSW, mS, mSE = m[s, w], m[s, pc], m[s, e]

    # The DNG SDK's first test reads `mapN && mapS && mapW && mapW` (mapW twice, an upstream typo).
    # Kept as is to stay bit-exact.
    if mN and mS and mW and mW:
        return [(-1, 0, 0.25), (0, -1, 0.25), (0, 1, 0.25), (1, 0, 0.25)]
    if mN and mS:
        return [(-1, 0, 0.5), (1, 0, 0.5)]
    if mW and mE:
        return [(0, -1, 0.5), (0, 1, 0.5)]
    if mN and mSW and mSE:
        return [(-1, 0, 0.5), (1, -1, 0.25), (1, 1, 0.25)]
    if mS and mNW and mNE:
        return [(-1, -1, 0.25), (-1, 1, 0.25), (1, 0, 0.5)]
    if mW and mNE and mSE:
        return [(-1, 1, 0.25), (0, -1, 0.5), (1, 1, 0.25)]
    if mE and mNW and mSW:
        return [(-1, -1, 0.25), (0, 1, 0.5), (1, -1, 0.25)]
    if mNW and mNE and mSE and mSW:
        return [(-1, -1, 0.25), (-1, 1, 0.25), (1, -1, 0.25), (1, 1, 0.25)]
    if mNW and mSE:
        return [(-1, -1, 0.5), (1, 1, 0.5)]
    if mNE and mSW:
        return [(-1, 1, 0.5), (1, -1, 0.5)]

    # General double-bilinear fallback: two halves of weight 0.5, vertical-first (nearest rows
    # with the color, then columns) and horizontal-first (columns, then rows).
    mapV = m.any(axis=1)
    mapH = m.any(axis=0)
    taps: List[Tuple[int, int, float]] = []

    dv1 = 0
    while not mapV[drow(pr, dv1)]:
        dv1 -= 1
    dv2 = 0
    while not mapV[drow(pr, dv2)]:
        dv2 += 1
    w1 = _linear_weight1(dv1, dv2) * 0.5
    w2 = _linear_weight2(dv1, dv2) * 0.5
    v1, v2 = drow(pr, dv1), drow(pr, dv2)

    dh1 = 0
    while not m[v1, dcol(pc, dh1)]:
        dh1 -= 1
    dh2 = 0
    while not m[v1, dcol(pc, dh2)]:
        dh2 += 1
    taps.append((dv1, dh1, _linear_weight1(dh1, dh2) * w1))
    taps.append((dv1, dh2, _linear_weight2(dh1, dh2) * w1))

    dh1 = 0
    while not m[v2, dcol(pc, dh1)]:
        dh1 -= 1
    dh2 = 0
    while not m[v2, dcol(pc, dh2)]:
        dh2 += 1
    taps.append((dv2, dh1, _linear_weight1(dh1, dh2) * w2))
    taps.append((dv2, dh2, _linear_weight2(dh1, dh2) * w2))

    dh1 = 0
    while not mapH[dcol(pc, dh1)]:
        dh1 -= 1
    dh2 = 0
    while not mapH[dcol(pc, dh2)]:
        dh2 += 1
    w1 = _linear_weight1(dh1, dh2) * 0.5
    w2 = _linear_weight2(dh1, dh2) * 0.5
    h1, h2 = dcol(pc, dh1), dcol(pc, dh2)

    dv1 = 0
    while not m[drow(pr, dv1), h1]:
        dv1 -= 1
    dv2 = 0
    while not m[drow(pr, dv2), h1]:
        dv2 += 1
    taps.append((dv1, dh1, _linear_weight1(dv1, dv2) * w1))
    taps.append((dv2, dh1, _linear_weight2(dv1, dv2) * w1))

    dv1 = 0
    while not m[drow(pr, dv1), h2]:
        dv1 -= 1
    dv2 = 0
    while not m[drow(pr, dv2), h2]:
        dv2 += 1
    taps.append((dv1, dh2, _linear_weight1(dv1, dv2) * w2))
    taps.append((dv2, dh2, _linear_weight2(dv1, dv2) * w2))
    return taps


def _quantize_taps(taps: List[Tuple[int, int, float]]
                   ) -> List[Tuple[int, int, int]]:
    """Merge same-offset taps (the SDK's ``Add`` accumulates them) and quantize the weights.

    Each weight is rounded to 8 fractional bits (``Round_uint32(w*256)``) and the largest is adjusted so
    the total is exactly 256. Zero-weight taps are dropped. Returns ``[(dRow, dCol, w16)]``.
    """
    merged: Dict[Tuple[int, int], float] = {}
    for dr, dc, w in taps:
        if w == 0.0:
            continue
        merged[(dr, dc)] = merged.get((dr, dc), 0.0) + w
    if not merged:
        return []
    keys = list(merged.keys())
    w16 = [int(round(merged[k] * 256.0)) for k in keys]
    total = sum(w16)
    biggest = max(range(len(w16)), key=lambda i: w16[i])
    w16[biggest] += (256 - total)
    return [(keys[i][0], keys[i][1], w16[i]) for i in range(len(keys)) if w16[i] != 0]


@lru_cache(maxsize=32)
def build_kernels(spec: CFASpec) -> Dict:
    """Per-plane, per-phase kernels for a CFA (cached per CFASpec; treat the result as read-only).

    Returns a dict with the scaled pattern size, the scale factor, the base (pre-scale) pattern size, the
    maximum tap offset, and for each output plane (3, or 4 for CMYG / RGBE CFAs) a [pat_rows][pat_cols]
    grid of tap lists ``[(dRow, dCol, w16)]`` whose weights sum to 256.
    """
    sv, sh = full_scale(spec.layout)
    pat_rows = spec.pattern_rows * sv
    pat_cols = spec.pattern_cols * sh

    planes = []
    max_off = 0
    for plane in range(max(3, len(spec.plane_colors))):
        color = spec.plane_colors[plane] if plane < len(spec.plane_colors) else plane
        m = _build_map(spec, color, pat_rows, pat_cols)
        kernels = [[_quantize_taps(_kernel_for_phase(m, pat_rows, pat_cols, pr, pc))
                    for pc in range(pat_cols)] for pr in range(pat_rows)]
        for row in kernels:
            for taps in row:
                for dr, dc, _ in taps:
                    max_off = max(max_off, abs(dr), abs(dc))
        planes.append(kernels)

    return {
        "scale": (sv, sh),
        "pat_rows": pat_rows,
        "pat_cols": pat_cols,
        "base_rows": spec.pattern_rows,
        "base_cols": spec.pattern_cols,
        "max_off": max_off,
        "planes": planes,
    }


def _place_on_scaled_grid(raw: torch.Tensor, layout: int) -> torch.Tensor:
    """Scatter a (H, W) raw plane onto the scaled grid of `layout`.

    Layout 2: even 0-based columns go to scaled row 2r, odd columns to 2r+1; layout 3 is the opposite
    parity. Layouts 4/5 do the same with rows and columns swapped.
    """
    H, W = raw.shape
    sv, sh = full_scale(layout)
    if (sv, sh) == (1, 1):
        return raw
    grid = raw.new_zeros((H * sv, W * sh))
    if sv == 2:
        cols = torch.arange(W, device=raw.device)
        if layout == 2:
            col_par = (cols & 1)          # odd cols shifted down (+1)
        else:  # layout 3
            col_par = 1 - (cols & 1)
        rows = torch.arange(H, device=raw.device)
        even = (col_par == 0).nonzero(as_tuple=True)[0]
        odd = (col_par == 1).nonzero(as_tuple=True)[0]
        grid[0::2][:, even] = raw[:, even]
        grid[1::2][:, odd] = raw[:, odd]
    else:  # sh == 2
        rows = torch.arange(H, device=raw.device)
        if layout == 4:
            row_par = (rows & 1)
        else:  # layout 5
            row_par = 1 - (rows & 1)
        even = (row_par == 0).nonzero(as_tuple=True)[0]
        odd = (row_par == 1).nonzero(as_tuple=True)[0]
        grid[:, 0::2][even, :] = raw[even, :]
        grid[:, 1::2][odd, :] = raw[odd, :]
    return grid


# Compiling unrolls the phase loop into one huge function, so this always runs eagerly.
@compiler_disable
def apply_general_demosaic(raw: torch.Tensor, kernels: Dict, layout: int,
                           origin: Tuple[int, int] = (0, 0), softness: float = 0.0,
                           clip_grad: bool = True, tail=None) -> torch.Tensor:
    """Demosaic one (H, W) raw plane in [0, 1] to (P, H*sv, W*sh), P = 3 or 4.

    Uses the DNG SDK's integer arithmetic: each output pixel is ``(128 + sum(pixel_u16 * w16)) >> 8`` with
    the weights from ``build_kernels``. Borders follow the SDK's CFA-period-aware edge replication
    (``InterpolateGeneric`` with repeat period ``fCFAPatternSize``): the edge CFA-period block is tiled
    outward, so the pixel above row 0 is row ``period-1``.

    The plane is padded by one CFA period so every tap reads inside the grid, and each phase is evaluated
    only on its own sub-lattice (one strided slice per tap). ``origin`` is the (row, col) of the plane's
    first pixel in CFA pattern coordinates, for a crop.

    ``softness`` > 0 selects soft mode: the input soft clip (``leaky_clip``) is applied in float before
    the rounding, so values past 65535 (or below 0) stay valid floats through the averages. In range the
    output equals ``softness == 0``.
    """
    sv, sh = kernels["scale"]
    pat_rows = kernels["pat_rows"]
    pat_cols = kernels["pat_cols"]

    # The SDK extends its source by exactly fCFAPatternSize, so one period covers every tap.
    pad_r = kernels["base_rows"]
    pad_c = kernels["base_cols"]
    H, W = raw.shape
    rawp = torch.cat([raw[0:pad_r], raw, raw[H - pad_r:H]], dim=0)
    rawp = torch.cat([rawp[:, 0:pad_c], rawp, rawp[:, W - pad_c:W]], dim=1)
    grid = _place_on_scaled_grid(rawp, layout)          # (Hs, Ws)
    # Integer sample space [0, 65535]. Rounding and flooring have an identity backward, as on the Bayer
    # path, so the weights set the gradient.
    if softness > 0.0:
        from .differentiable_ops import leaky_round_clip
        grid_u16 = leaky_round_clip(grid, 0.0, 1.0, softness, clip_grad, 65535.0, tail=tail)
    else:
        grid_u16 = ste_round_clamp(grid * 65535.0, 0.0, 65535.0)

    origin_r = sv * pad_r
    origin_c = sh * pad_c
    out_h, out_w = H * sv, W * sh

    n_planes = len(kernels["planes"])
    out = grid_u16.new_zeros((n_planes, out_h, out_w))
    for plane in range(n_planes):
        plane_kernels = kernels["planes"][plane]
        for pr in range(min(pat_rows, out_h)):
            ny = (out_h - pr + pat_rows - 1) // pat_rows
            for pc in range(min(pat_cols, out_w)):
                taps = plane_kernels[(pr + origin[0]) % pat_rows][(pc + origin[1]) % pat_cols]
                if not taps:
                    continue
                nx = (out_w - pc + pat_cols - 1) // pat_cols

                def lattice(dRow, dCol):
                    r0, c0 = origin_r + pr + dRow, origin_c + pc + dCol
                    return grid_u16[r0:r0 + (ny - 1) * pat_rows + 1:pat_rows,
                                    c0:c0 + (nx - 1) * pat_cols + 1:pat_cols]

                if len(taps) == 1 and taps[0][2] == 256:
                    # Color is sampled here: (128 + 256 * p) >> 8 == p.
                    out[plane, pr::pat_rows, pc::pat_cols] = lattice(taps[0][0], taps[0][1])
                    continue
                total = float(taps[0][2]) * lattice(taps[0][0], taps[0][1]) + 128.0
                for dRow, dCol, w16 in taps[1:]:
                    total = total + float(w16) * lattice(dRow, dCol)
                if softness > 0.0:
                    # No clip at 65535 / 0: values past the limits must stay valid floats.
                    avg = total / 256.0
                    out[plane, pr::pat_rows, pc::pat_cols] = avg + (torch.floor(avg) - avg).detach()
                else:
                    out[plane, pr::pat_rows, pc::pat_cols] = ste_floor_clamp(total / 256.0, 0.0, 65535.0)

    return out / 65535.0
