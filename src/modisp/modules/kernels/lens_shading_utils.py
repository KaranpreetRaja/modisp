"""Shared helpers for the lens shading (GainMap) and radial vignette (FixVignetteRadial) modules.

GainMap is a 2D table with bilinear interpolation, applied before demosaicing; FixVignetteRadial is a
radial polynomial, applied after.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple, List, Union
from dataclasses import dataclass
import warnings

from ...warnings import OpcodeWarning, warn
from .differentiable_ops import bounded


@dataclass
class VignetteRadialParams:
    """Parameters of the radial vignette polynomial.

    ``gain(x) = 1 + k0*x + k1*x^2 + k2*x^3 + k3*x^4 + k4*x^5`` with ``x = r^2``, the squared normalized
    distance from the optical center. The center of the image therefore gets gain 1.

    Attributes:
        params: coefficients [k0, k1, k2, k3, k4]
        center_h, center_v: optical center in normalized [0, 1] coordinates
    """
    params: np.ndarray  # 5 coefficients [k0, k1, k2, k3, k4]
    center_h: float     # 0-1
    center_v: float     # 0-1
    # (k0..k4, cx, cy) as a float64 tensor when the opcode carries tensors (metadata field
    # fix_vignette_radial); the gradient flows through these.
    learnable: Optional[torch.Tensor] = None

    def is_valid(self) -> bool:
        """Whether there are 5 coefficients, none NaN."""
        return len(self.params) == 5 and not np.any(np.isnan(self.params))

    def is_nop(self) -> bool:
        """Whether all coefficients are 0, i.e. the gain is 1 everywhere."""
        return np.all(np.abs(self.params) < 1e-10)


def real64_to_fixed64(x: float) -> int:
    """Float64 to 32.32 fixed point: the SDK's Real64ToFixed64, Round_int64(x * 2^32) with ties away from zero."""
    y = x * float(1 << 32)
    return int(np.floor(y + 0.5)) if y >= 0 else -int(np.floor(-y + 0.5))


def evaluate_vignette_polynomial(r_squared: float, coeffs: np.ndarray) -> float:
    """Vignette gain at x = r^2, by Horner's method as in the SDK's FixVignetteRadial.

    ``gain = 1 + k0*x + k1*x^2 + k2*x^3 + k3*x^4 + k4*x^5``; ``coeffs`` is [k0, k1, k2, k3, k4].
    """
    x = r_squared
    sum_val = 0.0
    for i in range(len(coeffs) - 1, -1, -1):
        sum_val = x * (coeffs[i] + sum_val)
    sum_val += 1.0

    return sum_val


def create_vignette_gain_table(
    params: VignetteRadialParams,
    table_input_bits: int = 16,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, int]:
    """The 16-bit gain table of the radial vignette opcode.

    The SDK does not evaluate the polynomial per entry. It tabulates it into a 1D table (4096 intervals,
    entry j = (real32) Evaluate(j / 4096) in real64) and reads that with float32 linear interpolation (the
    multiply-add fused, as the SDK's arm64 build compiles it). The output bits start at 15 and drop while
    2^bits * max(gain at r^2 = 0, gain at r^2 = 1) > 65535 (only the two ends are checked). Entry i is
    Round_uint32(Interpolate(i / 2^16) * 2^bits) = floor(y + 0.5f), all float32.

    Returns (gain_table int64 (2^table_input_bits + 1,), table_output_bits).
    """
    if device is None:
        device = torch.device('cpu')
    f32 = np.float32
    coeffs = params.params.astype(np.float64)
    count = 4096
    x = np.arange(count + 1, dtype=np.float64) * (1.0 / count)
    total = np.zeros(count + 1, dtype=np.float64)
    for c in coeffs[::-1]:                      # sum = x * (k + sum), k4 .. k0
        total = x * (c + total)
    table32 = np.empty(count + 2, dtype=np.float32)
    table32[:count + 1] = (total + 1.0).astype(np.float32)
    table32[count + 1] = table32[count]

    def interpolate(xs: np.ndarray) -> np.ndarray:
        y = xs.astype(f32) * f32(count)
        index = y.astype(np.int32)
        fract = (y - index.astype(f32)).astype(f32)
        # fma(T0, 1 - f, T1 * f): fused in the SDK's arm64 build (one rounding).
        t1f = (table32[index + 1] * fract).astype(f32).astype(np.float64)
        return (table32[index].astype(np.float64) * (f32(1.0) - fract).astype(np.float64) + t1f).astype(f32)

    max_scale = float(max(interpolate(np.array([0.0], f32))[0], interpolate(np.array([1.0], f32))[0]))
    table_output_bits = 15
    while table_output_bits > 0 and (1 << table_output_bits) * max_scale > 65535.0:
        table_output_bits -= 1

    entries = (1 << table_input_bits) + 1
    scale0 = f32(1.0) / f32(1 << table_input_bits)
    scale1 = f32(1 << table_output_bits)
    xs = (np.arange(entries, dtype=np.float32) * scale0).astype(f32)
    y = (interpolate(xs) * scale1).astype(f32)
    table16 = np.floor((y + f32(0.5)).astype(f32)).astype(np.int64)
    return torch.from_numpy(np.clip(table16, 0, 65535)).to(device), table_output_bits


def vignette_gain_surrogate(learnable: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor,
                            bounds_hw: Tuple[float, float], pixel_aspect_ratio: float) -> torch.Tensor:
    """FixVignetteRadial gain at each pixel center as a smooth function of (k0..k4, cx, cy).

    Same geometry as the SDK (center, pixel aspect ratio, radius to the farthest corner) but at the
    continuous radius instead of the 16-bit table, since the exact mask is piecewise constant in the
    coefficients. Only used for the gradient. ``rows`` / ``cols`` are image coordinates.
    """
    k, cx, cy = learnable[:5], learnable[5], learnable[6]
    bh, bw = float(bounds_hw[0]), float(bounds_hw[1])
    ch, cv = cx * bw, cy * bh
    scale_v = 1.0 / float(pixel_aspect_ratio)
    rh = torch.maximum(ch.abs(), (ch - bw).abs())
    rv = torch.maximum(cv.abs(), (cv - bh).abs()) * scale_v
    max_r = torch.sqrt(rh * rh + rv * rv)
    dv = ((rows.to(torch.float64) + 0.5 - cv) * scale_v / max_r).view(-1, 1)
    dh = ((cols.to(torch.float64) + 0.5 - ch) / max_r).view(1, -1)
    x = bounded(dv * dv + dh * dh, None, 1.0)
    total = torch.zeros_like(x)
    for c in reversed(range(5)):
        total = x * (k[c] + total)
    return total + 1.0


def compute_vignette_mask_vectorized(
    height: int,
    width: int,
    src_origin_h: int,
    src_origin_v: int,
    src_step_h: int,
    src_step_v: int,
    table_input_bits: int,
    gain_table: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """Table gain of each pixel, (H, W), from the SDK's 32.32 fixed-point radius:

        dv = (offsetV + 32768) >> 16,  dh = (offsetH + 32768) >> 16
        index = min((dv^2 + dh^2 + 2^(31 - bits)) >> (32 - bits), 2^bits)

    with offsetV/H = origin + step * row/col.
    """
    t_shift = 32 - table_input_bits
    t_round = 1 << (t_shift - 1)
    rows = torch.arange(height, device=device, dtype=torch.int64)
    cols = torch.arange(width, device=device, dtype=torch.int64)
    dv = (src_origin_v + rows * src_step_v + 32768) >> 16
    dh = (src_origin_h + cols * src_step_h + 32768) >> 16
    delta = (dv * dv + t_round).unsqueeze(1) + (dh * dh).unsqueeze(0)
    index = torch.clamp(delta >> t_shift, max=1 << table_input_bits)
    return gain_table[index]


def apply_vignette_correction_vectorized(
    image: torch.Tensor,
    mask: torch.Tensor,
    table_output_bits: int,
    black_level: float,
    normalized: bool = False,
    uint16_stage: bool = True,
    scale_delta: Optional[torch.Tensor] = None,
    clamp_fn=None,
) -> torch.Tensor:
    """``s = min(s * (m * 2^-bits), 1)`` in float32 on the SDK's float buffer, with the Stage3BlackLevel
    pre/post scale when it is non-zero.

    ``image`` (H, W[, C]) holds uint16 codes (``normalized`` False) or code / 65535 values. A uint16 stage
    image is read as the SDK does (code * (1.0f / 65535)). Returns the result in the input's scale, not
    yet rounded back to uint16.
    """
    f32 = torch.float32
    inv = torch.tensor(1.0, dtype=f32) / torch.tensor(65535.0, dtype=f32)
    if uint16_stage:
        codes = image * 65535.0 if normalized else image
        exact = torch.round(codes.detach().float()) * inv.to(image.device)
        surrogate = (codes / 65535.0).float()
        s = surrogate + (exact - surrogate).detach() if image.requires_grad else exact
    else:
        s = (image if normalized else image / 65535.0).float()
    if black_level:
        b2 = torch.tensor(float(black_level), dtype=f32) / torch.tensor(65535.0, dtype=f32)
        bs2 = 1.0 - b2
        bs1 = 1.0 / bs2 if bs2 != 0 else torch.tensor(0.0)
        bo1 = 1.0 - bs1
        s = s * bs1 + bo1
    k_norm = torch.tensor(1.0, dtype=f32) / torch.tensor(float(1 << table_output_bits), dtype=f32)
    scale = mask.to(f32) * k_norm.to(mask.device)
    if scale_delta is not None:
        scale = scale + scale_delta     # exactly zero: carries a gradient only
    if s.dim() == 3:
        scale = scale.unsqueeze(-1)
    s = bounded(s * scale, None, 1.0) if clamp_fn is None else clamp_fn(s * scale, None, 1.0)
    if black_level:
        s = s * bs2 + b2
    s = s.to(image.dtype)
    return s if normalized else s * 65535.0


def _gain_map_axis(norm: torch.Tensor, size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The two map indices and the fraction between them along one axis."""
    idx1 = torch.clamp(torch.floor(norm).long(), 0, size - 1)
    idx2 = torch.clamp(idx1 + 1, 0, size - 1)
    fract = norm - idx1.float()

    below_zero = norm <= 0.0
    above_max = norm >= (size - 1)

    idx1 = torch.where(below_zero, torch.zeros_like(idx1), idx1)
    idx2 = torch.where(below_zero, torch.zeros_like(idx2), idx2)
    idx1 = torch.where(above_max, torch.full_like(idx1, size - 1), idx1)
    idx2 = torch.where(above_max, torch.full_like(idx2, size - 1), idx2)
    fract = torch.where(below_zero | above_max, torch.zeros_like(fract), fract)
    return idx1, idx2, fract


def gain_map_on_grid(gain_map: torch.Tensor, norm_rows: torch.Tensor, norm_cols: torch.Tensor) -> torch.Tensor:
    """Bilinear interpolation of a gain map on the grid norm_rows x norm_cols, (rows, cols).

    Replicates the SDK's GainMapInterpolator, boundary conditions included: columns first, then rows. The
    column interpolation depends only on the map row and the output column, so it is done once per map row
    and each pixel is one interpolation between two table rows.
    """
    map_height, map_width = gain_map.shape
    row_idx1, row_idx2, row_fract = _gain_map_axis(norm_rows, map_height)
    col_idx1, col_idx2, col_fract = _gain_map_axis(norm_cols, map_width)
    per_map_row = gain_map[:, col_idx1] * (1.0 - col_fract) + gain_map[:, col_idx2] * col_fract
    row_fract = row_fract.unsqueeze(1)
    return per_map_row[row_idx1] * (1.0 - row_fract) + per_map_row[row_idx2] * row_fract


def _sdk_tile_spans(start: int, stop: int) -> List[Tuple[int, int]]:
    """Tiles along [start, stop), at most 256 wide and as equal as possible, starting at start."""
    extent = stop - start
    count = max(1, (extent + 255) // 256)
    size = (extent + count - 1) // count
    return [(a, min(a + size, stop)) for a in range(start, stop, size)]


def sdk_gain_lattice(gain_map: torch.Tensor, rows: List[int], cols: List[int], col_starts: List[int],
                     height: int, width: int, origin_v: float, origin_h: float,
                     spacing_v: float, spacing_h: float) -> torch.Tensor:
    """GainMap gains on the lattice rows x cols, as the SDK computes them.

    ``gain_map`` is (V, H) float32 (one map plane); ``rows`` / ``cols`` are image coordinates;
    ``col_starts[j]`` is the column where the interpolator serving column j was created (the first area
    column of that column's reference tile). The map is relative to image bounds [0, height) x [0, width).

    Row: rowIndexF = ((row + 0.5) / height - origin_v) / spacing_v in real64, clipped to the map, giving two
    map rows and a float32 fraction; a map entry along the row is the float32 blend of the two
    (InterpolateEntry).
    Column: the interpolator does not blend per pixel. At its start column and at every map-column boundary
    (ResetColumn) it computes a base value and a per-column step in real64, rounds both to float32, then
    returns base + step * k (float32, fused) k columns later. The reset schedule (columns only) is
    simulated on the host and the values are evaluated per row on the device, which reproduces this exactly.
    """
    out_device = gain_map.device
    if out_device.type == 'mps':
        # float64 math, which Metal lacks: compute on the host, return on the device.
        gain_map = gain_map.cpu()
    device = gain_map.device
    V, Hm = gain_map.shape
    scale_v, scale_h = 1.0 / height, 1.0 / width
    off = 0.5
    # columns: reset schedule
    j_branch, j_ci, j_frac, j_k = [], [], [], []
    last_col = Hm - 1
    plan = {}

    def reset(c):
        ci_f = (scale_h * (c + off) - origin_h) / spacing_h
        if not np.isfinite(ci_f):
            ci_f = 0.0
        if ci_f <= 0.0:
            return (0, 0, 0.0), int(np.ceil(origin_h / scale_h - off))
        if ci_f >= last_col:
            return (2, last_col, 0.0), 0x7FFFFFFF
        ci = int(ci_f)
        return (1, ci, ci_f - ci), int(np.ceil(((ci + 1) * spacing_h + origin_h) / scale_h - off))

    by_start: Dict[int, List[int]] = {}
    for j, c0 in enumerate(col_starts):
        by_start.setdefault(c0, []).append(j)
    out_info = [None] * len(cols)
    for c0, js in by_start.items():
        seg, reset_at = reset(c0)
        column, k = c0, 0
        for j in js:                      # ascending columns of one tile
            # The interpolator resets at the first column >= reset_at: jump from reset to reset.
            while max(reset_at, column + 1) <= cols[j]:
                column = max(reset_at, column + 1)
                seg, reset_at = reset(column)
                k = 0
            k += cols[j] - column
            column = cols[j]
            out_info[j] = (seg[0], seg[1], seg[2], k)
    branch = torch.tensor([o[0] for o in out_info], device=device)
    ci = torch.tensor([o[1] for o in out_info], device=device)
    frac = torch.tensor([o[2] for o in out_info], device=device, dtype=torch.float64)
    kk = torch.tensor([float(o[3]) for o in out_info], device=device, dtype=torch.float32)
    ci1 = torch.clamp(ci + 1, max=last_col)
    # rows: map rows and fraction
    ri = (scale_v * (np.asarray(rows, dtype=np.float64) + off) - origin_v) / spacing_v
    ri = np.where(np.isfinite(ri), ri, 0.0)
    inside = (ri > 0.0) & (ri < V - 1)
    a = np.where(inside, np.floor(np.where(inside, ri, 0.0)), np.where(ri <= 0.0, 0, V - 1)).astype(np.int64)
    r_idx1 = a.tolist()
    r_idx2 = np.where(inside, a + 1, a).tolist()
    r_fract = np.where(inside, ri - a, 0.0).astype(np.float32)
    f32 = torch.float32
    fr = torch.from_numpy(r_fract).to(device).view(-1, 1)
    # The SDK's arm64 build fuses both float32 expressions: InterpolateEntry is fma(E1, 1 - f, E2 * f)
    # and the column value fma(step, k, base). Each is one rounding of the exact result, which float64
    # gives here since the products are exact.
    a, b = gain_map[r_idx1], gain_map[r_idx2]
    entries = (a.double() * (1.0 - fr).double() + (b * fr).double()).float()     # (R, Hm)
    e0 = entries[:, ci].double()
    e1 = entries[:, ci1].double()
    delta = e1 - e0
    base = torch.where(branch == 1, (e0 + delta * frac).float(), entries[:, ci])
    step = torch.where(branch == 1, ((delta * scale_h) / spacing_h).float(), torch.zeros_like(base))
    return (base.double() + step.double() * kk.double()).float().to(out_device)


def extract_vignette_radial_params(metadata: Dict[str, Any]) -> Optional[Tuple[VignetteRadialParams, float, int]]:
    """FixVignetteRadial parameters from metadata, or None if there is no such opcode.

    Returns (params, pixel_aspect_ratio, black_level). Searches OpcodeList3 (51022, where it normally
    lives since it runs after demosaicing) first, then OpcodeList2 (51009).
    """
    if 'opcode_lists' not in metadata:
        return None

    opcode_lists = metadata['opcode_lists']
    if opcode_lists is None:
        return None

    # FixVignetteRadial is opcode ID 3.
    opcode_list = None

    # Already scoped to one list (opcodes.base.scope_opcode_lists).
    if len(opcode_lists) == 1:
        candidate = next(iter(opcode_lists.values()))
        if candidate is not None and 3 in candidate:
            opcode_list = candidate

    if opcode_list is None and 51022 in opcode_lists:
        candidate = opcode_lists[51022]
        if candidate is not None and 3 in candidate:
            opcode_list = candidate

    if opcode_list is None and 51009 in opcode_lists:
        candidate = opcode_lists[51009]
        if candidate is not None and 3 in candidate:
            opcode_list = candidate

    if opcode_list is None:
        return None

    vignette_opcodes = opcode_list[3]
    if not isinstance(vignette_opcodes, list) or len(vignette_opcodes) == 0:
        warn("lens_shading_utils", "no FixVignetteRadial opcode instances found in the metadata",
             "skipping the vignette correction.", category=OpcodeWarning, stacklevel=2)
        return None
    
    opcode = vignette_opcodes[0]
    if not hasattr(opcode, 'data'):
        return None

    data = opcode.data

    raw = [data.get(k, d) for k, d in (('k0', 0.0), ('k1', 0.0), ('k2', 0.0), ('k3', 0.0), ('k4', 0.0),
                                       ('cx_hat', 0.5), ('cy_hat', 0.5))]
    learnable = None
    if any(isinstance(v, torch.Tensor) for v in raw):
        learnable = torch.stack([v.to("cpu").to(torch.float64) if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float64) for v in raw])
        raw = [float(v.detach()) if isinstance(v, torch.Tensor) else v for v in raw]
    params = VignetteRadialParams(
        params=np.array(raw[:5], dtype=np.float64),
        center_h=raw[5],
        center_v=raw[6],
        learnable=learnable if learnable is not None and learnable.requires_grad else None,
    )

    pixel_aspect_ratio = metadata.get('pixel_aspect_ratio', 1.0)
    black_level = metadata.get('stage3_black_level', 0)
    
    return params, pixel_aspect_ratio, black_level


def extract_gain_map_opcodes(metadata: Dict[str, Any]) -> Optional[List]:
    """GainMap opcodes (ID 9) from metadata, or None.

    Usually in OpcodeList2 (51009), but some writers put them in OpcodeList3 (e.g. after WarpRectilinear).
    """
    if 'opcode_lists' not in metadata:
        return None

    opcode_lists = metadata['opcode_lists']
    if opcode_lists is None:
        return None

    # Callers pass opcode_lists scoped to their list (opcodes.base.scope_opcode_lists);
    # an unscoped dict is searched as OpcodeList2.
    if 51009 in opcode_lists:
        list_tag = 51009
    elif len(opcode_lists) == 1:
        list_tag = next(iter(opcode_lists))
    else:
        return None

    opcode_list = opcode_lists[list_tag]
    if opcode_list is None:
        return None

    if 9 not in opcode_list:
        return None

    gain_map_opcodes = opcode_list[9]

    if not isinstance(gain_map_opcodes, list) or len(gain_map_opcodes) == 0:
        return None

    return gain_map_opcodes


def has_vignette_radial_opcode(metadata: Dict[str, Any]) -> bool:
    """Whether metadata contains a FixVignetteRadial opcode."""
    return extract_vignette_radial_params(metadata) is not None


def has_gain_map_opcode(metadata: Dict[str, Any]) -> bool:
    """Whether metadata contains a GainMap opcode."""
    return extract_gain_map_opcodes(metadata) is not None