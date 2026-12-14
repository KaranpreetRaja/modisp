"""Shared helpers for the HSV LUT stages: HueSatMap (two LUTs, dual-illuminant) and ProfileLookTable (one LUT, no interpolation)."""

import torch
from typing import Optional, Union, List

from ...runtime import graph_needed, optimize_runtime
from .differentiable_ops import bounded, clip, hard_clamp, hard_minimum, leaky_split


def rgb_to_hsv_dng(rgb: torch.Tensor, **kwargs) -> torch.Tensor:
    """RGB to HSV as in the DNG SDK, vectorized.

    Args:
        rgb: (..., 3) in [0, 1]

    Returns:
        (..., 3) HSV with H in [0, 6) (DNG units, not degrees), S and V in [0, 1].
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    # maximum/minimum chain rather than torch.max(dim=-1): its backward splits the gradient evenly
    # between exactly equal channels, which matters on every neutral pixel.
    v = torch.maximum(torch.maximum(r, g), b)
    min_val = torch.minimum(torch.minimum(r, g), b)
    gap = v - min_val

    # s = gap / v, with a safe denominator: torch.where also backpropagates through the unselected
    # branch, and 0 * NaN from 0/0 would poison the whole backward pass.
    mask_valid = gap > 0
    safe_v = torch.where(v > 0, v, torch.ones_like(v))
    s = torch.where(mask_valid & (v > 0), gap / safe_v, torch.zeros_like(v))

    safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))

    # Index of the max channel (R, then G, then B on ties), so the hue branches are picked with one gather.
    r_not_max = r != v
    hue_choice = r_not_max.long() + (r_not_max & (g != v)).long()

    # Red is max: h = (g - b) / gap; if h < 0: h += 6
    h_red = (g - b) / safe_gap
    h_red = torch.where(h_red < 0, h_red + 6.0, h_red)
    # Green is max: h = 2 + (b - r) / gap
    h_green = 2.0 + (b - r) / safe_gap
    # Blue is max: h = 4 + (r - g) / gap
    h_blue = 4.0 + (r - g) / safe_gap

    h = torch.gather(
        torch.stack([h_red, h_green, h_blue], dim=-1), -1, hue_choice.unsqueeze(-1)
    ).squeeze(-1)
    # Neutral pixels (gap == 0) get hue 0.
    h = torch.where(mask_valid, h, torch.zeros_like(h))

    return torch.stack([h, s, v], dim=-1)


def hsv_to_rgb_dng(hsv: torch.Tensor) -> torch.Tensor:
    """HSV to RGB as in the DNG SDK. ``hsv`` is (..., 3) with H in [0, 6); returns (..., 3) in [0, 1]."""
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    s0_mask = s <= 0

    h_norm = torch.fmod(h, 6.0)
    h_norm = torch.where(h_norm < 0, h_norm + 6.0, h_norm)

    i = torch.floor(h_norm).long()
    f = h_norm - i.float()

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    # Each sector takes every channel from the same four values (v, t, p, q), so this is one gather
    # through a per-sector index table. Sector 6 (h_norm rounding up to 6.0) repeats sector 0.
    candidates = torch.stack([v, t, p, q], dim=-1)  # (..., 4)

    # Row = sector, column = (R, G, B); entries index into `candidates`.
    #   0: (V, t, p)   1: (q, V, p)   2: (p, V, t)
    #   3: (p, q, V)   4: (t, p, V)   5: (V, p, q)   6: same as 0
    sector_table = torch.tensor(
        [[0, 1, 2],
         [3, 0, 2],
         [2, 0, 1],
         [2, 3, 0],
         [1, 2, 0],
         [0, 2, 3],
         [0, 1, 2]],
        device=h.device, dtype=torch.long,
    )
    rgb = torch.gather(candidates, -1, sector_table[i.clamp(0, 6)])

    rgb = torch.where(s0_mask.unsqueeze(-1), v.unsqueeze(-1), rgb)

    return rgb


def interpolate_luts(
    lut1: torch.Tensor,
    lut2: Optional[torch.Tensor],
    weight: Optional[Union[torch.Tensor, float]]
) -> torch.Tensor:
    """Blend two LUTs for dual-illuminant processing: ``weight * lut1 + (1 - weight) * lut2``.

    Returns ``lut1`` if ``lut2`` or ``weight`` is None. ``weight`` 1.0 gives lut1, 0.0 gives lut2.
    """
    if lut2 is None or weight is None:
        return lut1

    if isinstance(weight, (int, float)):
        w = float(weight)
    elif isinstance(weight, torch.Tensor):
        w = weight if weight.requires_grad or weight.numel() != 1 else weight.item()
    else:
        w = float(weight)

    return w * lut1 + (1.0 - w) * lut2


def table_encoding_list(metadata, key: str, n: int) -> list:
    """Per-image table encoding (0 linear, 1 sRGB) from `key`; 0 when absent."""
    try:
        vals = metadata.per_image(key)
    except (KeyError, AttributeError):
        return [0] * n
    out = []
    for i in range(n):
        v = vals[i] if i < len(vals) else (vals[0] if vals else 0)
        if isinstance(v, torch.Tensor):
            v = v.flatten()[0].item() if v.numel() else 0
        try:
            out.append(int(v) if v is not None else 0)
        except (TypeError, ValueError):
            out.append(0)
    return out


def apply_hsv_lut_batched_vectorized(
    rgb_batch: torch.Tensor,
    lut_list_1: List[Optional[torch.Tensor]],
    lut_list_2: Optional[List[Optional[torch.Tensor]]],
    weights: Optional[List[Optional[float]]],
    softness: float = 0.0,
    clip_grad: bool = True,
    leaky: bool = False,
    encodings: Optional[List[int]] = None, tail=None,
) -> torch.Tensor:
    """Apply an HSV LUT to a batch of images, each with its own LUT, weight and encoding.

    Interpolation follows the DNG SDK: bilinear over (hue, sat) for 2D LUTs (val_divisions = 1), trilinear
    over (hue, sat, val) for 3D LUTs. Per pixel: ``h' = h + hue_shift * (6/360)``,
    ``s' = min(s * sat_scale, 1)``, ``v' = clip(v * val_scale, 0, 1)``.

    Args:
        rgb_batch: (N, H, W, 3)
        lut_list_1: primary LUT per image (or None)
        lut_list_2: secondary LUT per image, for dual-illuminant
        weights: interpolation weight per image (or None)
        encodings: per-image ProfileHueSatMapEncoding (0 linear, 1 sRGB); None means all linear

    Returns:
        (N, H, W, 3)
    """
    batch_size = rgb_batch.shape[0]
    enc = lambda i: int(encodings[i]) if encodings is not None and i < len(encodings) and encodings[i] is not None else 0

    # Shared-LUT fast path: one call on the whole (N, H, W, 3) tensor instead of a loop over images.
    if (batch_size > 1
            and all(l is not None for l in lut_list_1)
            and all(l is lut_list_1[0] for l in lut_list_1)):
        lut2_0 = (lut_list_2[0] if lut_list_2 and lut_list_2[0] is not None else None)
        all_same_lut2 = (lut_list_2 is None or all(l is lut2_0 for l in lut_list_2))
        # Images sharing a table can still differ in dual-illuminant weight (it comes from each image's
        # white balance), so the shared path needs one weight for all.
        all_same_weight = (not weights) or all((w is weights[0]) if isinstance(w, torch.Tensor) else w == weights[0] for w in weights)
        all_same_encoding = all(enc(i) == enc(0) for i in range(batch_size))
        if all_same_lut2 and all_same_weight and all_same_encoding:
            weight_0 = weights[0] if weights else None
            lut = interpolate_luts(lut_list_1[0], lut2_0, weight_0)
            while lut.dim() > 4 and lut.shape[0] == 1:
                lut = lut.squeeze(0)
            if lut.dim() == 4:
                return _apply_hsv_lut_single(rgb_batch, lut, softness, clip_grad=clip_grad,
                                             encoding=enc(0), leaky=leaky, tail=tail)

    results = []
    for i in range(batch_size):
        rgb = rgb_batch[i]  # (H, W, 3)

        lut1 = lut_list_1[i] if i < len(lut_list_1) else None

        if lut1 is None:
            results.append(rgb)
            continue

        lut2 = None
        weight = None
        if lut_list_2 is not None and i < len(lut_list_2):
            lut2 = lut_list_2[i]
        if weights is not None and i < len(weights):
            weight = weights[i]

        lut = interpolate_luts(lut1, lut2, weight)

        while lut.dim() > 4 and lut.shape[0] == 1:
            lut = lut.squeeze(0)

        if lut.dim() != 4:
            results.append(rgb)
            continue

        result = _apply_hsv_lut_single(rgb, lut, softness=softness,
                                       clip_grad=clip_grad, encoding=enc(i), leaky=leaky, tail=tail)
        results.append(result)

    return torch.stack(results, dim=0)


# Pixels per chunk. A whole large frame needs several GB of scratch, so work in chunks of about 2M pixels.
# Smaller images are not chunked.
_LUT_CHUNK_PIXELS = 2_000_000


def _lut_chunk_pixels(device: torch.device) -> int:
    """Pixels per LUT chunk for the device the tensor lives on."""
    return _LUT_CHUNK_PIXELS


def _apply_hsv_lut_single(rgb: torch.Tensor, lut: torch.Tensor,
                          softness: float = 0.0,
                          clip_grad: bool = True,
                          leaky: bool = False,
                          encoding: int = 0,
                          _inner: bool = False, tail=None) -> torch.Tensor:
    """Apply an HSV LUT to one image or a batch sharing the LUT, in pixel chunks.

    The LUT application is per-pixel (RGB->HSV, interpolation, HSV->RGB, no spatial neighborhood), so
    chunking gives identical values and only bounds peak memory.

    Args:
        rgb: (H, W, 3) or (N, H, W, 3)
        lut: (hue_div, sat_div, val_div, 3)

    Returns:
        Same shape as ``rgb``.
    """
    if leaky and softness > 0.0 and not _inner:
        # Soft mode: the table is read at the clipped color, the soft clip's tail is added per channel.
        c, e = leaky_split(rgb, 0.0, 1.0, softness, clip_grad, tail=tail)
        return _apply_hsv_lut_single(c, lut, softness, clip_grad, True, encoding, True, tail=tail) + e
    n_pixels = rgb.numel() // 3
    chunk_pixels = _lut_chunk_pixels(rgb.device)
    if n_pixels <= chunk_pixels:
        return _apply_hsv_lut_chunk(rgb, lut, softness, clip_grad=clip_grad, encoding=encoding, leaky=leaky, tail=tail)

    original_shape = rgb.shape
    flat = rgb.reshape(-1, 3)
    # Concatenate rather than fill a preallocated buffer, to keep the autograd graph intact.
    chunks = [
        _apply_hsv_lut_chunk(flat[i:i + chunk_pixels], lut, softness, clip_grad=clip_grad,
                             encoding=encoding, leaky=leaky, tail=tail)
        for i in range(0, n_pixels, chunk_pixels)
    ]
    return torch.cat(chunks, dim=0).reshape(original_shape)


def _srgb_encode(x: torch.Tensor) -> torch.Tensor:
    """sRGB encode (the SDK samples it into a 4096-entry table)."""
    return torch.where(x <= 0.0031308, x * 12.92,
                       1.055 * torch.exp(torch.log(bounded(x, 0.0031308)) * (1.0 / 2.4)) - 0.055)


def _srgb_decode(y: torch.Tensor) -> torch.Tensor:
    """sRGB decode."""
    return torch.where(y <= 0.0031308 * 12.92, y * (1.0 / 12.92),
                       torch.exp(torch.log((bounded(y, 0.0031308 * 12.92) + 0.055) * (1.0 / 1.055)) * 2.4))


def _apply_hsv_lut_chunk(rgb: torch.Tensor, lut: torch.Tensor, softness: float = 0.0,
                         clip_grad: bool = True, encoding: int = 0, leaky: bool = False, tail=None) -> torch.Tensor:
    """Apply an HSV LUT to a block of pixels of any shape.

    Args:
        rgb: (..., 3), e.g. (H, W, 3), (N, H, W, 3) or a flat (P, 3) chunk.
        lut: (hue_div, sat_div, val_div, 3) in SDK memory order (value outermost; see
            metadata.tag_readers.sdk_hue_sat_table).
        encoding: ProfileHueSatMapEncoding / ProfileLookTableEncoding. With 1 (sRGB), a 3D table is
            indexed by the sRGB-encoded value and the scaled value is decoded back, as in the SDK. The
            decode runs for any table with an encoding, the encode only for 3D tables.

    Returns:
        Same shape as ``rgb``.
    """
    # softness 0: the hard code path. clip_grad: backward of the clipping sites below (true
    # gradient if True, identity if False); the forward is the same either way.

    hue_div, sat_div, val_div, _ = lut.shape

    # RGB->HSV is only defined on [0, 1].
    rgb = clip(rgb, 0.0, 1.0, 0.0 if leaky else softness, clip_grad)  # soft mode: the caller already clipped

    hsv = rgb_to_hsv_dng(rgb)  # (H, W, 3)
    h = hsv[..., 0]  # (H, W)
    s = hsv[..., 1]
    v = hsv[..., 2]

    h_scale = 0.0 if hue_div < 2 else hue_div * (1.0 / 6.0)
    s_scale = float(sat_div - 1)
    v_scale = float(val_div - 1)

    # Largest valid lower-corner index per axis.
    max_hue_idx0 = hue_div - 1
    max_sat_idx0 = max(0, sat_div - 2)
    max_val_idx0 = max(0, val_div - 2)

    # Strides of the flattened table.
    hue_step = sat_div
    val_step = hue_div * hue_step

    table_base = lut.reshape(-1, 3)  # (hue_div * sat_div * val_div, 3)

    h_scaled = h * h_scale
    s_scaled = s * s_scale
    has_encoding = int(encoding) == 1
    # vEncoded: the value the table is indexed with and the scale is applied to.
    v_enc = _srgb_encode(bounded(v, 0.0, 1.0)) if (has_encoding and val_div >= 2) else v
    v_scaled = v_enc * v_scale

    h0 = torch.floor(h_scaled).long()
    s0 = torch.floor(s_scaled).long()
    v0 = torch.floor(v_scaled).long()

    h0 = torch.clamp(h0, 0, max_hue_idx0)
    s0 = torch.clamp(s0, 0, max_sat_idx0)
    v0 = torch.clamp(v0, 0, max_val_idx0)

    # Next hue cell wraps around.
    h1 = (h0 + 1) % hue_div

    h_frac = h_scaled - h0.float()
    s_frac = s_scaled - s0.float()
    v_frac = v_scaled - v0.float()

    h_inv = 1.0 - h_frac
    s_inv = 1.0 - s_frac
    v_inv = 1.0 - v_frac

    # One indexing op fetches all corners. The three components share the weights, so the blends run on
    # (..., 3) vectors.
    spatial_shape = h.shape
    h_inv_c = h_inv.unsqueeze(-1)
    h_frac_c = h_frac.unsqueeze(-1)
    s_inv_c = s_inv.unsqueeze(-1)
    s_frac_c = s_frac.unsqueeze(-1)

    if val_div < 2:
        # 2D LUT: bilinear over (hue, sat)
        base = h0 * hue_step + s0
        diff = (h1 - h0) * hue_step

        # (4, ...) corners (h0,s0), (h1,s0), (h0,s0+1), (h1,s0+1); corner-major so each e[k] is contiguous.
        corners = torch.stack([base, base + diff, base + 1, base + diff + 1], dim=0)
        e = table_base[corners.reshape(-1)].view(4, *spatial_shape, 3)

        # hue axis, at s0 and s0+1
        hsv0 = e[0] * h_inv_c + e[1] * h_frac_c
        hsv1 = e[2] * h_inv_c + e[3] * h_frac_c

        blended = hsv0 * s_inv_c + hsv1 * s_frac_c

    else:
        # 3D LUT: trilinear over (hue, sat, val)
        base = v0 * val_step + h0 * hue_step + s0
        diff = (h1 - h0) * hue_step

        # (8, ...) corners, corner-major so each e[k] is contiguous
        corners = torch.stack([
            base,
            base + diff,
            base + val_step,
            base + diff + val_step,
            base + 1,
            base + diff + 1,
            base + val_step + 1,
            base + diff + val_step + 1,
        ], dim=0)
        e = table_base[corners.reshape(-1)].view(8, *spatial_shape, 3)

        # hue at (v0, s0), (v1, s0), (v0, s0+1), (v1, s0+1)
        hsv00 = e[0] * h_inv_c + e[1] * h_frac_c
        hsv01 = e[2] * h_inv_c + e[3] * h_frac_c
        hsv10 = e[4] * h_inv_c + e[5] * h_frac_c
        hsv11 = e[6] * h_inv_c + e[7] * h_frac_c

        v_inv_c = v_inv.unsqueeze(-1)
        v_frac_c = v_frac.unsqueeze(-1)
        hsv0 = hsv00 * v_inv_c + hsv01 * v_frac_c
        hsv1 = hsv10 * v_inv_c + hsv11 * v_frac_c

        blended = hsv0 * s_inv_c + hsv1 * s_frac_c

    hue_shift = blended[..., 0]
    sat_scale = blended[..., 1]
    val_scale = blended[..., 2]

    hue_shift = hue_shift * (6.0 / 360.0)  # degrees to [0, 6) hue units

    h_out = h + hue_shift
    s_out = clip(s * sat_scale, None, torch.ones_like(s), softness, clip_grad, leaky, tail=tail)
    v_out = clip(v_enc * val_scale, 0.0, 1.0, softness, clip_grad, leaky, tail=tail)

    if has_encoding:
        v_out = _srgb_decode(v_out)

    hsv_out = torch.stack([h_out, s_out, v_out], dim=-1)
    rgb_out = hsv_to_rgb_dng(hsv_out)

    return rgb_out


# Planar version of _apply_hsv_lut_chunk: same arithmetic, component-major (3, ...) so each color / table
# component is a contiguous plane. The three components stay in one leading dimension so a per-pixel weight
# gets its gradient from one reduction. Corner indices are int32.

# hsv_to_rgb_dng's sector table transposed: row c is the candidate (0 = v, 1 = t, 2 = p, 3 = q)
# channel c takes in each sector 0-6.
_SECTOR_CHANNEL = (
    (0, 3, 2, 2, 1, 0, 0),  # R
    (1, 0, 0, 3, 2, 2, 1),  # G
    (2, 2, 1, 0, 0, 3, 2),  # B
)


_SECTOR_TABLES = {}


def _sector_table(device: torch.device) -> torch.Tensor:
    """_SECTOR_CHANNEL as a (3, 7) int64 tensor on ``device`` (built once)."""
    table = _SECTOR_TABLES.get(device)
    if table is None:
        table = _SECTOR_TABLES[device] = torch.tensor(_SECTOR_CHANNEL, device=device, dtype=torch.long)
    return table


def fast_lut_enabled() -> bool:
    """Whether the faster lookups and in-place temporaries of the HSV LUT kernel are used (off with
    MODISP_OPTIMIZE_RUNTIME=0). Values are bit-identical; applies to CPU tensors in blocks that record no graph."""
    return optimize_runtime()


def _table_lookup(table: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
    """``table[:, corners]`` for a (3, E) table and an int64 index tensor of any shape (no gradient)."""
    return table.index_select(1, corners.reshape(-1)).reshape((table.shape[0],) + tuple(corners.shape))


def _sector_index(i: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The (3, ...) candidate row each channel reads in sector ``i``."""
    table = _sector_table(like.device)
    flat = i.clamp(0, 6).reshape(-1)
    out = torch.empty((3,) + tuple(i.shape), dtype=torch.long)
    for c in range(3):
        torch.index_select(table[c], 0, flat, out=out[c].view(-1))
    return out


def _rgb_to_hsv_planar(r: torch.Tensor, g: torch.Tensor, b: torch.Tensor):
    """rgb_to_hsv_dng on separate planes; returns (h, s, v)."""
    v = torch.maximum(torch.maximum(r, g), b)
    min_val = torch.minimum(torch.minimum(r, g), b)
    gap = v - min_val

    mask_valid = gap > 0
    safe_v = torch.where(v > 0, v, torch.ones_like(v))
    s = torch.where(mask_valid & (v > 0), gap / safe_v, torch.zeros_like(v))

    safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
    h_red = (g - b) / safe_gap
    h_red = torch.where(h_red < 0, h_red + 6.0, h_red)
    h_green = 2.0 + (b - r) / safe_gap
    h_blue = 4.0 + (r - g) / safe_gap
    # Max channel (R, then G, then B on ties), one gather as in rgb_to_hsv_dng.
    r_not_max = r != v
    hue_choice = r_not_max.long() + (r_not_max & (g != v)).long()
    h = torch.gather(torch.stack([h_red, h_green, h_blue], dim=0), 0, hue_choice.unsqueeze(0)).squeeze(0)
    h = torch.where(mask_valid, h, torch.zeros_like(h))
    return h, s, v


def _hsv_to_rgb_planar(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """hsv_to_rgb_dng on planes; returns (3, ...) component-major RGB."""
    s0_mask = s <= 0
    h_norm = torch.fmod(h, 6.0)
    h_norm = torch.where(h_norm < 0, h_norm + 6.0, h_norm)

    i = torch.floor(h_norm).long()
    f = h_norm - i.float()

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    candidates = torch.stack([v, t, p, q], dim=0)  # (4, ...)
    table = torch.tensor(_SECTOR_CHANNEL, device=h.device, dtype=torch.long)  # (3, 7)
    rgb = torch.gather(candidates, 0, table[:, i.clamp(0, 6)])  # (3, ...)
    return torch.where(s0_mask.unsqueeze(0), v.unsqueeze(0), rgb)


def _apply_hsv_lut_planar_chunk(rgb: torch.Tensor, lut: torch.Tensor,
                                softness: float = 0.0,
                                clip_grad: bool = True, encoding: int = 0, leaky: bool = False, tail=None) -> torch.Tensor:
    """_apply_hsv_lut_chunk on a component-major (3, ...) block; returns (3, ...)."""
    hue_div, sat_div, val_div, _ = lut.shape

    rgb = clip(rgb, 0.0, 1.0, 0.0 if leaky else softness, clip_grad)  # soft mode: the caller already clipped

    h, s, v = _rgb_to_hsv_planar(rgb[0], rgb[1], rgb[2])

    h_scale = 0.0 if hue_div < 2 else hue_div * (1.0 / 6.0)
    s_scale = float(sat_div - 1)
    v_scale = float(val_div - 1)
    max_hue_idx0 = hue_div - 1
    max_sat_idx0 = max(0, sat_div - 2)
    max_val_idx0 = max(0, val_div - 2)
    hue_step = sat_div
    val_step = hue_div * hue_step

    # Component-major table (3, entries): hue shift, sat scale, val scale.
    table = lut.reshape(-1, 3).t().contiguous()

    h_scaled = h * h_scale
    s_scaled = s * s_scale
    has_encoding = int(encoding) == 1
    v_enc = _srgb_encode(bounded(v, 0.0, 1.0)) if (has_encoding and val_div >= 2) else v
    v_scaled = v_enc * v_scale

    h0 = torch.clamp(torch.floor(h_scaled).int(), 0, max_hue_idx0)
    s0 = torch.clamp(torch.floor(s_scaled).int(), 0, max_sat_idx0)
    v0 = torch.clamp(torch.floor(v_scaled).int(), 0, max_val_idx0)
    h1 = (h0 + 1) % hue_div

    h_frac = h_scaled - h0.float()
    s_frac = s_scaled - s0.float()
    v_frac = v_scaled - v0.float()
    h_inv = 1.0 - h_frac
    s_inv = 1.0 - s_frac
    v_inv = 1.0 - v_frac

    if val_div < 2:
        # 2D LUT: bilinear, corners (h0,s0), (h1,s0), (h0,s0+1), (h1,s0+1)
        base = h0 * hue_step + s0
        diff = (h1 - h0) * hue_step
        corners = torch.stack([base, base + diff, base + 1, base + diff + 1], dim=0)
        e = table[:, corners]  # (3, 4, ...)
        hsv0 = e[:, 0] * h_inv + e[:, 1] * h_frac
        hsv1 = e[:, 2] * h_inv + e[:, 3] * h_frac
        blended = hsv0 * s_inv + hsv1 * s_frac
    else:
        # 3D LUT: trilinear, same corner order as _apply_hsv_lut_chunk
        base = v0 * val_step + h0 * hue_step + s0
        diff = (h1 - h0) * hue_step
        corners = torch.stack([
            base,
            base + diff,
            base + val_step,
            base + diff + val_step,
            base + 1,
            base + diff + 1,
            base + val_step + 1,
            base + diff + val_step + 1,
        ], dim=0)
        e = table[:, corners]  # (3, 8, ...)
        hsv00 = e[:, 0] * h_inv + e[:, 1] * h_frac
        hsv01 = e[:, 2] * h_inv + e[:, 3] * h_frac
        hsv10 = e[:, 4] * h_inv + e[:, 5] * h_frac
        hsv11 = e[:, 6] * h_inv + e[:, 7] * h_frac
        hsv0 = hsv00 * v_inv + hsv01 * v_frac
        hsv1 = hsv10 * v_inv + hsv11 * v_frac
        blended = hsv0 * s_inv + hsv1 * s_frac

    hue_shift, sat_scale, val_scale = blended[0], blended[1], blended[2]
    hue_shift = hue_shift * (6.0 / 360.0)
    h_out = h + hue_shift
    s_out = clip(s * sat_scale, None, torch.ones_like(s), softness, clip_grad, leaky, tail=tail)
    v_out = clip(v_enc * val_scale, 0.0, 1.0, softness, clip_grad, leaky, tail=tail)

    if has_encoding:
        v_out = _srgb_decode(v_out)

    rgb_out = _hsv_to_rgb_planar(h_out, s_out, v_out)

    return rgb_out


def _apply_hsv_lut_planar_inplace(rgb: torch.Tensor, lut: torch.Tensor,
                                  softness: float = 0.0,
                                  clip_grad: bool = True, encoding: int = 0, leaky: bool = False, tail=None) -> torch.Tensor:
    """Same result as _apply_hsv_lut_planar_chunk for a block that records no graph, using less memory
    (in-place temporaries, scalar constants).

    Used by apply_hsv_lut_nchw for CPU tensors when no graph is needed and fast_lut_enabled(). ``rgb`` is
    (3, ...) component-major.
    """
    hue_div, sat_div, val_div, _ = lut.shape
    rgb = clip(rgb, 0.0, 1.0, 0.0 if leaky else softness, clip_grad)  # soft mode: the caller already clipped
    r, g, b = rgb[0], rgb[1], rgb[2]

    # _rgb_to_hsv_planar, with the max channel picked by where (r, else g, else b) instead of a gather.
    v = torch.maximum(r, g)
    torch.maximum(v, b, out=v)
    gap = torch.minimum(r, g)
    torch.minimum(gap, b, out=gap)
    torch.sub(v, gap, out=gap)
    mask_valid = gap > 0
    safe_v = torch.where(v > 0, v, 1.0)
    s = torch.div(gap, safe_v, out=safe_v)
    s = torch.where(mask_valid & (v > 0), s, 0.0)
    safe_gap = torch.where(mask_valid, gap, 1.0)
    h_red = torch.sub(g, b)
    h_red.div_(safe_gap)
    h_red = torch.where(h_red < 0, h_red + 6.0, h_red)
    h_green = torch.sub(b, r)
    h_green.div_(safe_gap).add_(2.0)
    h_blue = torch.sub(r, g)
    h_blue.div_(safe_gap).add_(4.0)
    h = torch.where(g == v, h_green, h_blue)
    h = torch.where(r == v, h_red, h)
    h = torch.where(mask_valid, h, 0.0)
    del h_red, h_green, h_blue, safe_gap, safe_v, gap

    h_scale = 0.0 if hue_div < 2 else hue_div * (1.0 / 6.0)
    s_scale = float(sat_div - 1)
    v_scale = float(val_div - 1)
    hue_step = sat_div
    val_step = hue_div * hue_step
    table = lut.reshape(-1, 3).t().contiguous()

    h_scaled = h * h_scale
    s_scaled = s * s_scale
    has_encoding = int(encoding) == 1
    v_enc = _srgb_encode(bounded(v, 0.0, 1.0)) if (has_encoding and val_div >= 2) else v
    v_scaled = v_enc * v_scale

    h0 = torch.clamp(torch.floor(h_scaled).long(), 0, hue_div - 1)
    s0 = torch.clamp(torch.floor(s_scaled).long(), 0, max(0, sat_div - 2))
    v0 = torch.clamp(torch.floor(v_scaled).long(), 0, max(0, val_div - 2))
    # ((h0 + 1) % hue_div - h0) * hue_step: the step to the next hue cell, wrapping at the last.
    diff = torch.where(h0 == hue_div - 1, (1 - hue_div) * hue_step, hue_step)

    h_frac = h_scaled - h0.float()
    s_frac = s_scaled - s0.float()
    v_frac = v_scaled - v0.float()
    h_inv = 1.0 - h_frac
    s_inv = 1.0 - s_frac
    v_inv = 1.0 - v_frac

    def lerp_h(idx0: torch.Tensor, idx1: torch.Tensor) -> torch.Tensor:
        e0 = _table_lookup(table, idx0).mul_(h_inv)
        return e0.add_(_table_lookup(table, idx1).mul_(h_frac))

    if val_div < 2:
        base = h0 * hue_step + s0
        hsv0 = lerp_h(base, base + diff).mul_(s_inv)
        base += 1
        hsv1 = lerp_h(base, base + diff).mul_(s_frac)
        blended = hsv0.add_(hsv1)
    else:
        base = v0 * val_step + h0 * hue_step + s0
        hsv00 = lerp_h(base, base + diff)
        hsv01 = lerp_h(base + val_step, base + diff + val_step)
        base += 1
        hsv10 = lerp_h(base, base + diff)
        hsv11 = lerp_h(base + val_step, base + diff + val_step)
        hsv0 = hsv00.mul_(v_inv).add_(hsv01.mul_(v_frac))
        hsv1 = hsv10.mul_(v_inv).add_(hsv11.mul_(v_frac))
        blended = hsv0.mul_(s_inv).add_(hsv1.mul_(s_frac))

    hue_shift, sat_scale, val_scale = blended[0], blended[1], blended[2]
    hue_shift = hue_shift * (6.0 / 360.0)
    h_out = h + hue_shift
    s_out = clip(s * sat_scale, None, torch.ones_like(s), softness, clip_grad, leaky, tail=tail)
    v_out = clip(v_enc * val_scale, 0.0, 1.0, softness, clip_grad, leaky, tail=tail)
    if has_encoding:
        v_out = _srgb_decode(v_out)

    # _hsv_to_rgb_planar
    s0_mask = s_out <= 0
    h_norm = torch.fmod(h_out, 6.0)
    h_norm = torch.where(h_norm < 0, h_norm + 6.0, h_norm)
    sector = torch.floor(h_norm)
    f = h_norm - sector
    candidates = torch.empty((4,) + tuple(v_out.shape), dtype=v_out.dtype)
    candidates[0].copy_(v_out)
    torch.mul(v_out, 1.0 - s_out * (1.0 - f), out=candidates[1])    # t
    torch.mul(v_out, 1.0 - s_out, out=candidates[2])                # p
    torch.mul(v_out, 1.0 - s_out * f, out=candidates[3])            # q
    picked = torch.gather(candidates, 0, _sector_index(sector.long(), h))
    return torch.where(s0_mask.unsqueeze(0), v_out.unsqueeze(0), picked)


def _apply_hsv_lut_one_pass(x: torch.Tensor, lut: torch.Tensor, encoding: int, ste: bool) -> torch.Tensor:
    """_apply_hsv_lut_planar_chunk (hard mode, no autograd) written for torch.compile.

    Each LUT corner is gathered from a 1-D table per component, and the max-channel and sector choices are
    torch.where chains, because the compiler materializes the stacked index buffers of the general form.
    Only used under torch.compile without gradients. ``x`` is (N, 3, H, W); returns NCHW.
    """
    hue_div, sat_div, val_div, _ = lut.shape
    rgb = bounded(x, 0.0, 1.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    # _rgb_to_hsv_planar, with the max channel (R, then G, then B) picked by where.
    v = torch.maximum(torch.maximum(r, g), b)
    min_val = torch.minimum(torch.minimum(r, g), b)
    gap = v - min_val
    mask_valid = gap > 0
    safe_v = torch.where(v > 0, v, torch.ones_like(v))
    s = torch.where(mask_valid & (v > 0), gap / safe_v, torch.zeros_like(v))
    safe_gap = torch.where(gap > 0, gap, torch.ones_like(gap))
    h_red = (g - b) / safe_gap
    h_red = torch.where(h_red < 0, h_red + 6.0, h_red)
    h_green = 2.0 + (b - r) / safe_gap
    h_blue = 4.0 + (r - g) / safe_gap
    h = torch.where(r == v, h_red, torch.where(g == v, h_green, h_blue))
    h = torch.where(mask_valid, h, torch.zeros_like(h))

    h_scale = 0.0 if hue_div < 2 else hue_div * (1.0 / 6.0)
    s_scale = float(sat_div - 1)
    v_scale = float(val_div - 1)
    hue_step = sat_div
    val_step = hue_div * hue_step
    table = lut.reshape(-1, 3).t().contiguous()

    h_scaled = h * h_scale
    s_scaled = s * s_scale
    has_encoding = int(encoding) == 1
    v_enc = _srgb_encode(bounded(v, 0.0, 1.0)) if (has_encoding and val_div >= 2) else v
    v_scaled = v_enc * v_scale
    h0 = torch.clamp(torch.floor(h_scaled).int(), 0, hue_div - 1)
    s0 = torch.clamp(torch.floor(s_scaled).int(), 0, max(0, sat_div - 2))
    v0 = torch.clamp(torch.floor(v_scaled).int(), 0, max(0, val_div - 2))
    h1 = (h0 + 1) % hue_div
    h_frac = h_scaled - h0.float()
    s_frac = s_scaled - s0.float()
    v_frac = v_scaled - v0.float()
    h_inv = 1.0 - h_frac
    s_inv = 1.0 - s_frac
    v_inv = 1.0 - v_frac

    # Same corners and blend order as _apply_hsv_lut_planar_chunk, per component.
    diff = (h1 - h0) * hue_step
    blended = []
    for t in (table[0], table[1], table[2]):
        if val_div < 2:
            base = h0 * hue_step + s0
            hsv0 = t[base] * h_inv + t[base + diff] * h_frac
            hsv1 = t[base + 1] * h_inv + t[base + diff + 1] * h_frac
        else:
            base = v0 * val_step + h0 * hue_step + s0
            hsv00 = t[base] * h_inv + t[base + diff] * h_frac
            hsv01 = t[base + val_step] * h_inv + t[base + diff + val_step] * h_frac
            hsv10 = t[base + 1] * h_inv + t[base + diff + 1] * h_frac
            hsv11 = t[base + val_step + 1] * h_inv + t[base + diff + val_step + 1] * h_frac
            hsv0 = hsv00 * v_inv + hsv01 * v_frac
            hsv1 = hsv10 * v_inv + hsv11 * v_frac
        blended.append(hsv0 * s_inv + hsv1 * s_frac)
    hue_shift, sat_scale, val_scale = blended

    h_out = h + hue_shift * (6.0 / 360.0)
    s_out = hard_minimum(s * sat_scale, torch.ones_like(s), ste=ste)
    v_out = hard_clamp(v_enc * val_scale, 0.0, 1.0, ste=ste)
    if has_encoding:
        v_out = _srgb_decode(v_out)

    # _hsv_to_rgb_planar, with each channel's candidate picked by where.
    s0_mask = s_out <= 0
    h_norm = torch.fmod(h_out, 6.0)
    h_norm = torch.where(h_norm < 0, h_norm + 6.0, h_norm)
    i = torch.floor(h_norm).long()
    f = h_norm - i.float()
    p = v_out * (1.0 - s_out)
    q = v_out * (1.0 - s_out * f)
    t_ = v_out * (1.0 - s_out * (1.0 - f))
    candidates = (v_out, t_, p, q)
    sector = i.clamp(0, 6)
    out = []
    for row in _SECTOR_CHANNEL:
        c = candidates[row[6]]
        for k in range(5, -1, -1):
            c = torch.where(sector == k, candidates[row[k]], c)
        out.append(torch.where(s0_mask, v_out, c))
    return torch.stack(out, 1)


def apply_hsv_lut_nchw(x: torch.Tensor, lut: torch.Tensor,
                       softness: float = 0.0,
                       clip_grad: bool = True,
                       leaky: bool = False,
                       encoding: int = 0,
                       _inner: bool = False, tail=None) -> torch.Tensor:
    """Apply one HSV LUT to an (N, 3, H, W) batch, planar and chunked by rows.

    Chunks hold about _lut_chunk_pixels pixels (whole rows of every image). Without autograd they are
    written into one preallocated NCHW output; with autograd they are concatenated along H.

    Under torch.compile there is no chunking: without gradients it runs _apply_hsv_lut_one_pass on the whole
    image, otherwise _apply_hsv_lut_chunk once on the NHWC view.

    ``leaky`` (soft mode, ``softness`` > 0): the table is read at the clipped color and the soft clip's
    tail is added per channel; the clips of the saturation and value results are soft too.
    """
    if leaky and softness > 0.0 and not _inner:
        c, e = leaky_split(x, 0.0, 1.0, softness, clip_grad, tail=tail)
        return apply_hsv_lut_nchw(c, lut, softness, clip_grad, True, encoding, True, tail=tail) + e
    if torch.compiler.is_compiling():
        if not graph_needed((x, lut)) and not leaky:
            return _apply_hsv_lut_one_pass(x, lut, encoding, not clip_grad)
        return _apply_hsv_lut_chunk(x.permute(0, 2, 3, 1), lut, softness,
                                    clip_grad=clip_grad, encoding=encoding, leaky=leaky, tail=tail).permute(0, 3, 1, 2)
    N, C, H, W = x.shape
    rows = max(1, _lut_chunk_pixels(x.device) // max(1, N * W))
    track = graph_needed(x)
    out = None if track else torch.empty((N, C, H, W), dtype=x.dtype, device=x.device)
    pieces = []
    # In-place kernel when no graph is recorded (neither x nor the table gets a gradient).
    chunk_fn = (_apply_hsv_lut_planar_inplace
                if x.device.type == 'cpu' and fast_lut_enabled() and not graph_needed((x, lut))
                else _apply_hsv_lut_planar_chunk)
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        # component-major (3, N, rows, W) view, no copy
        rgb = chunk_fn(x[:, :, r0:r1].transpose(0, 1), lut, softness, clip_grad=clip_grad, encoding=encoding, leaky=leaky, tail=tail)
        if track:
            pieces.append(rgb.transpose(0, 1))
        else:
            out[:, :, r0:r1] = rgb.transpose(0, 1)
    return torch.cat(pieces, dim=2) if track else out


def apply_hsv_lut_batched_nchw(
    rgb_batch: torch.Tensor,
    lut_list_1: List[Optional[torch.Tensor]],
    lut_list_2: Optional[List[Optional[torch.Tensor]]],
    weights: Optional[List[Optional[float]]],
    softness: float = 0.0,
    clip_grad: bool = True,
    leaky: bool = False,
    encodings: Optional[List[int]] = None, tail=None,
) -> torch.Tensor:
    """NCHW counterpart of apply_hsv_lut_batched_vectorized (same table selection), using apply_hsv_lut_nchw.

    Args:
        rgb_batch: (N, 3, H, W)
        lut_list_1: primary LUT per image (or None)
        lut_list_2: secondary LUT per image, for dual-illuminant
        weights: interpolation weight per image (or None)
        encodings: per-image ProfileHueSatMapEncoding (0 linear, 1 sRGB); None means all linear

    Returns:
        (N, 3, H, W)
    """
    batch_size = rgb_batch.shape[0]
    enc = lambda i: int(encodings[i]) if encodings is not None and i < len(encodings) and encodings[i] is not None else 0

    def apply(x, lut, encoding):
        return apply_hsv_lut_nchw(x, lut, softness, clip_grad=clip_grad, encoding=encoding, leaky=leaky, tail=tail)

    if (batch_size > 1
            and all(l is not None for l in lut_list_1)
            and all(l is lut_list_1[0] for l in lut_list_1)):
        lut2_0 = (lut_list_2[0] if lut_list_2 and lut_list_2[0] is not None else None)
        all_same_lut2 = (lut_list_2 is None or all(l is lut2_0 for l in lut_list_2))
        all_same_weight = (not weights) or all((w is weights[0]) if isinstance(w, torch.Tensor) else w == weights[0] for w in weights)
        all_same_encoding = all(enc(i) == enc(0) for i in range(batch_size))
        if all_same_lut2 and all_same_weight and all_same_encoding:
            lut = interpolate_luts(lut_list_1[0], lut2_0, weights[0] if weights else None)
            while lut.dim() > 4 and lut.shape[0] == 1:
                lut = lut.squeeze(0)
            if lut.dim() == 4:
                return apply(rgb_batch, lut, enc(0))

    results = []
    for i in range(batch_size):
        rgb = rgb_batch[i:i + 1]  # (1, 3, H, W)
        lut1 = lut_list_1[i] if i < len(lut_list_1) else None
        if lut1 is None:
            results.append(rgb)
            continue
        lut2 = lut_list_2[i] if lut_list_2 is not None and i < len(lut_list_2) else None
        weight = weights[i] if weights is not None and i < len(weights) else None
        lut = interpolate_luts(lut1, lut2, weight)
        while lut.dim() > 4 and lut.shape[0] == 1:
            lut = lut.squeeze(0)
        results.append(apply(rgb, lut, enc(i)) if lut.dim() == 4 else rgb)
    return results[0] if batch_size == 1 else torch.cat(results, dim=0)


def apply_hsv_lut_single_image(
    rgb: torch.Tensor,
    lut_table: torch.Tensor,
    softness: float = 0.0,
    clip_grad: bool = True,
    leaky: bool = False,
    encoding: int = 0, tail=None,
) -> torch.Tensor:
    """Apply an HSV LUT to one (H, W, 3) image; ``lut_table`` is (hue_div, sat_div, val_div, 3)."""
    return _apply_hsv_lut_single(rgb, lut_table, softness=softness,
                                 clip_grad=clip_grad, encoding=encoding, leaky=leaky, tail=tail)


def create_identity_lut(hue_div: int, sat_div: int, val_div: int,
                        device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Identity LUT (hue_shift 0, sat_scale 1, val_scale 1) of shape (hue_div, sat_div, val_div, 3)."""
    lut = torch.zeros(hue_div, sat_div, val_div, 3, device=device, dtype=dtype)
    lut[..., 0] = 0.0
    lut[..., 1] = 1.0
    lut[..., 2] = 1.0
    return lut
