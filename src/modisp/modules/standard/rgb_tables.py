"""RGBTables stage: masked 3-D color tables after the tone curve (DNG 1.6).

RGBTables (tag 52543) holds up to 20 RGB-to-RGB lookup tables, each tied to a semantic mask by
name (an empty name is the background table, used where no mask applies). Phone raws use it
for local sky / subject grades. It runs after the tone curve and before
the output color space (DNG SDK render stage 12).

Per table, on ProPhoto RGB: into the table's primaries and clip (keeping the clipped-off part
with GamutExtension), gamma encode through a 4096-entry 1D table, tetrahedral lookup on the
16-bit samples, clip, gamma decode, add the clipped part back, back to ProPhoto, then
Lerp(source, result, mask). Weighted sum (CompositeMethod 0) blends the masked results with the
background result by mask weight; sequential (1) applies the tables in tag order, each through
its own mask (the background's mask is 1 - min(1, sum of the others)). Masks are bicubic
resampled to the stage-3 image with the 16-bit path.

When no image in the batch has an applicable table, is_identity() drops the stage. An image with
tables is processed in row strips, each resampling only the mask rows and columns it covers, so
memory stays bounded and crops render exactly what the full image renders.

Arithmetic is float32 like the DNG SDK. Its arm64 build fuses multiply-adds (matrix rows,
tetrahedral sum, 1D table::Interpolate, Lerp, weighted sum); these are emulated with a float64
multiply-add rounded once to float32 (products of two float32 values are exact in float64).
"""

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ...core.base import Stage
from ..kernels.differentiable_ops import bounded
from ...crops.planner import crop_plans
from ...runtime import STRIP_PIXELS, for_each_strip, strip_spans, use_strips
from ...metadata.batch import Metadata
from ...metadata.color_spec import PCS_XYZ, sdk_invert
from ...color.spaces import SPACE_TO_PCS, dng_matmul, matrix_to_pcs
from ...crops.geometry import Geometry

_TABLE_COUNT = 4096                         # 1D table::kDefaultTableSize
_INV_65535 = float(np.float32(1.0 / 65535.0))

_SPACE_TO_PCS = SPACE_TO_PCS
_matmul = dng_matmul
_matrix_to_pcs = matrix_to_pcs


@lru_cache(maxsize=None)
def _table_matrices(primaries: str) -> Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    """(encode, decode) 3x3 matrices as row-major float32 values, or None for ProPhoto tables.

    encode = space.MatrixFromPCS * ProPhoto.MatrixToPCS, decode = ProPhoto.MatrixFromPCS * space.MatrixToPCS.
    """
    if primaries == 'prophoto':
        return None
    to_pcs = _matrix_to_pcs(primaries)
    pp_to_pcs = _matrix_to_pcs('prophoto')
    enc = _matmul(sdk_invert(to_pcs), pp_to_pcs)
    dec = _matmul(sdk_invert(pp_to_pcs), to_pcs)
    as32 = lambda m: tuple(float(np.float32(v)) for v in m.reshape(-1))
    return as32(enc), as32(dec)


def _spline_segment(x, x0, y0, s0, x1, y1, s1):
    """EvaluateSplineSegment."""
    A = x1 - x0
    B = (x - x0) / A
    C = (x1 - x) / A
    return ((y0 * (2.0 - C + B) + (s0 * A * B)) * (C * C)) + \
           ((y1 * (2.0 - B + C) - (s1 * A * C)) * (B * B))


def _numeric_inverse(f, y):
    """Inverse of the 1D function: secant iteration on [0, 1]."""
    x0, y0 = 0.0, f(0.0)
    x1, y1 = 1.0, f(1.0)
    for _ in range(30):
        if abs(y1 - y0) < 1.0e-10:
            break
        x2 = min(max(x1 + (y - y1) * (x1 - x0) / (y1 - y0), 0.0), 1.0)
        x0, y0 = x1, y1
        x1, y1 = x2, f(x2)
    return x1


def _power_with_toe(gamma, x1, y1, slope1):
    """Gamma 1.8 / 2.2: a spline toe of slope 32, then x^gamma."""
    def evaluate(x):
        if x <= x1:
            return _spline_segment(x, 0.0, 0.0, 32.0, x1, y1, slope1)
        return math.pow(x, gamma)

    def inverse(y):
        if 0.0 < y < y1:
            return _numeric_inverse(evaluate, y)
        return math.pow(y, 1.0 / gamma)
    return evaluate, inverse


def _two_part(alpha, beta, slope, gamma):
    """Two-part gamma (Rec. 709 / Rec. 2020)."""
    def evaluate(x):
        if x <= beta:
            return slope * x
        return alpha * math.pow(x, gamma) - (alpha - 1.0)

    def inverse(y):
        if y <= slope * beta:
            return y / slope
        return math.pow((y + (alpha - 1.0)) / alpha, 1.0 / gamma)
    return evaluate, inverse


def _srgb():
    def evaluate(x):
        return x * 12.92 if x <= 0.0031308 else 1.055 * math.pow(x, 1.0 / 2.4) - 0.055

    def inverse(y):
        return y * (1.0 / 12.92) if y <= 0.0031308 * 12.92 else math.pow((y + 0.055) * (1.0 / 1.055), 2.4)
    return evaluate, inverse


_GAMMAS = {
    'srgb': _srgb,
    'gamma_1_8': lambda: _power_with_toe(1.0 / 1.8, 8.2118790552e-4, 0.019310851, 13.064306598),
    'gamma_2_2': lambda: _power_with_toe(1.0 / 2.2, 0.0034800731, 0.0763027458, 9.9661890075),
    'rec2020': lambda: _two_part(1.0992968268094429, 0.0180539685108078, 4.5, 0.45),
}


@lru_cache(maxsize=None)
def _gamma_tables(gamma: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(encode, decode) 1D tables (4098 float32 entries), or None for linear tables.

    As 1D table::Initialize without subsampling: entry j = (real32) f(j / 4096), plus a copy of
    the last entry. The decode table samples the inverse function (EvaluateInverse).
    """
    if gamma not in _GAMMAS:
        return None
    evaluate, inverse = _GAMMAS[gamma]()
    out = []
    for f in (evaluate, inverse):
        t = np.empty(_TABLE_COUNT + 2, dtype=np.float32)
        for j in range(_TABLE_COUNT + 1):
            t[j] = np.float32(f(j * (1.0 / _TABLE_COUNT)))
        t[_TABLE_COUNT + 1] = t[_TABLE_COUNT]
        out.append(t)
    return out[0], out[1]


def _fma(a: torch.Tensor, b, c) -> torch.Tensor:
    """a * b + c rounded once to float32 (fused multiply-add)."""
    if a.device.type == 'mps':                  # no float64 on MPS
        return a * b + c
    if isinstance(c, torch.Tensor):
        c = c.double()
    return (a.double() * (b.double() if isinstance(b, torch.Tensor) else b) + c).float()


def _interpolate(table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """1D table::Interpolate for x in [0, 1] (the SDK throws outside it)."""
    y = bounded(x, 0.0, 1.0) * float(_TABLE_COUNT)
    index = y.to(torch.int64)
    fract = y - index.to(y.dtype)
    # fma(T[i], 1 - f, T[i + 1] * f), as the SDK's arm64 build compiles it
    return _fma(table[index], 1.0 - fract, table[index + 1] * fract)


def _encode_overrange(x: torch.Tensor) -> torch.Tensor:
    """Encode the over-range part."""
    x = bounded(x, 0.0)
    return x * (256.0 + x) / (256.0 * (1.0 + x))


def _decode_overrange(x: torch.Tensor) -> torch.Tensor:
    """Decode the over-range part."""
    x = bounded(x, 0.0)
    return 16.0 * ((8.0 * x) - 8.0 + torch.sqrt(64.0 * x * x - 127.0 * x + 64.0))


class RGBTables(Stage):
    """DNG RGBTables on (N, 3, H, W) ProPhoto RGB after the tone curve.

    Images without RGBTables (or whose tables name only masks the file lacks) pass through unchanged.
    """
    in_space = "prophoto"
    out_space = "prophoto"

    required_metadata: List[str] = []
    # rgb_tables is optional: without it the module is an identity.
    optional_metadata = ['rgb_tables', 'original_height', 'original_width', 'default_crop_origin',
                         'default_crop_size', 'default_scale', 'cfa_layout', 'support_overrange']

    # Reads the mask at each pixel's position, so the chain cannot strip it by row alone; it strips itself (see _forward).
    pointwise = False
    # Python-level per-image dispatch over tables that differ from file to file.
    compilable = False

    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add ``_rgbt_plans``: per image, the tables and masks to apply, or None."""
        if '_rgbt_plans' in metadata:
            return
        metadata.add('_rgbt_plans', self._build_plans(metadata, image_shape[0], self._metadata_device(metadata)),
                     uniform=False)

    def is_identity(self, metadata: Metadata) -> bool:
        if 'rgb_tables' not in metadata:
            return True
        if '_rgbt_plans' in metadata:
            return not any(p is not None for p in metadata.get('_rgbt_plans'))
        return False

    @staticmethod
    def _per_image(metadata: Metadata, key: str, n: int) -> List[Any]:
        try:
            vals = metadata.per_image(key)
        except (KeyError, AttributeError):
            return [None] * n
        return [vals[i] if i < len(vals) else (vals[0] if len(vals) == 1 else None) for i in range(n)]

    @staticmethod
    def _metadata_device(metadata: Metadata) -> torch.device:
        for v in metadata.tensors.values():
            if isinstance(v, torch.Tensor):
                return v.device
        return torch.device('cpu')

    def _build_plans(self, metadata: Metadata, n: int, device: torch.device) -> List[Optional[Dict[str, Any]]]:
        """Per-image plan: the applicable tables with their matrices, gamma tables and masks."""
        rgbs = self._per_image(metadata, 'rgb_tables', n)
        if not any(isinstance(r, dict) for r in rgbs):
            return [None] * n
        geom = Geometry.of(metadata, n)
        trimmed = geom.trimmed((51009, 51022), (0, 0))
        overrange = self._per_image(metadata, 'support_overrange', n)
        plans: List[Optional[Dict[str, Any]]] = []
        for i, rgb in enumerate(rgbs):
            if not isinstance(rgb, dict) or not rgb.get('tables'):
                plans.append(None)
                continue
            if trimmed is not None:
                h3, w3 = int(trimmed[i][0]), int(trimmed[i][1])
            else:
                h3, w3 = geom.images[i].raw_hw[0] or 0, geom.images[i].raw_hw[1] or 0
            masks = rgb.get('masks') or {}
            sequential = bool(rgb.get('sequential'))
            entries, background = [], None
            for t in rgb['tables']:
                if not t['name']:
                    background = self._prepare_table(t, device)
                    if sequential:
                        entries.append((background, None))
                elif t['name'] in masks and h3 > 0 and w3 > 0:
                    entries.append((self._prepare_table(t, device),
                                    self._prepare_mask(masks[t['name']], h3, w3, device)))
            if background is None and not entries:
                plans.append(None)          # every table names a missing mask: a NOP
                continue
            plans.append({'sequential': sequential, 'entries': entries, 'background': background,
                          'stage3': (h3, w3), 'overrange': bool(self._scalar(overrange[i]) or False),
                          'device': device})
        return plans

    @staticmethod
    def _scalar(v):
        if isinstance(v, torch.Tensor):
            return v.flatten()[0].item() if v.numel() else None
        if isinstance(v, (list, tuple, np.ndarray)):
            return v[0] if len(v) else None
        return v

    @staticmethod
    def _prepare_table(t: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
        d = int(t['divisions'])
        samples = np.asarray(t['samples'], dtype=np.uint16).reshape(d * d * d, 3)
        mats = _table_matrices(t['primaries'])
        gam = _gamma_tables(t['gamma'])
        return {
            'D': d,
            'lut': torch.from_numpy(samples.astype(np.float32)).to(device),
            'enc': mats[0] if mats else None,
            'dec': mats[1] if mats else None,
            'gamut': bool(t['gamut_extend']),
            'gamma_name': t['gamma'],
            'enc_gamma': torch.from_numpy(gam[0]).to(device) if gam else None,
            'dec_gamma': torch.from_numpy(gam[1]).to(device) if gam else None,
        }

    @staticmethod
    def _prepare_mask(mask: Dict[str, Any], h3: int, w3: int, device: torch.device) -> Dict[str, Any]:
        """The mask and, if it is not stage-3 sized, its ResampleImage geometry."""
        from .default_crop import DefaultCrop
        data = np.asarray(mask['data'])
        rng = mask.get('range')
        mh, mw = data.shape
        out = {'range': rng, 'size': (mh, mw),
               'src': torch.from_numpy(data.astype(np.float32 if rng is None else np.int64)).to(device)}
        if (mh, mw) == (h3, w3):
            return out
        # bicubic resample of the whole mask to the whole stage-3 image
        wv, rad_v = DefaultCrop._resample_weights16(h3 / mh)
        wh, rad_h = DefaultCrop._resample_weights16(w3 / mw)
        out.update(rows=torch.from_numpy(DefaultCrop._resample_coords(0, mh, h3)).to(device),
                   cols=torch.from_numpy(DefaultCrop._resample_coords(0, mw, w3)).to(device),
                   wv=torch.from_numpy(wv).to(device), rad_v=rad_v,
                   wh=torch.from_numpy(wh).to(device), rad_h=rad_h)
        return out

    def _origins(self, metadata: Metadata, x: torch.Tensor, plans) -> List[Tuple[int, int]]:
        """Stage-3 (row, col) of each image's pixel (0, 0): where its masks are read.

        This is DefaultCrop's integer origin. When the SDK resamples the crop (DefaultScale,
        staggered CFAs) it renders from a resampled copy whose bounds start at (0, 0) but reads the
        masks (resampled to stage-3 size) at those coordinates; that is kept. With no DefaultCrop
        in front, the tensor is the whole stage-3 image.
        """
        n = x.shape[0]
        cplans = crop_plans(metadata)
        if cplans is not None:
            return [(p.render_top, p.render_left) if p.resample is not None else (p.stage3.top, p.stage3.left)
                    for p in cplans]
        dc = _default_crop()
        out = []
        staggered = dc._staggered_render_params(metadata, n)
        origins = dc._extract_crop_params(metadata, 'default_crop_origin', n)
        sizes = dc._extract_crop_params(metadata, 'default_crop_size', n)
        for i in range(n):
            plan = plans[i]
            if plan is None:
                out.append((0, 0))
                continue
            h3, w3 = plan['stage3']
            if staggered is not None:
                p = staggered[i]
                if p is None or (p['w'], p['h']) != (p['out_w'], p['out_h']):
                    out.append((0, 0))
                else:
                    out.append((p['t'], p['l']))
                continue
            origin, size = origins[i], sizes[i]
            if origin is None or size is None or size[0] <= 0 or size[1] <= 0:
                out.append((0, 0))
            elif (x.shape[2], x.shape[3]) == (h3, w3) and (size[1], size[0]) != (h3, w3):
                out.append((0, 0))      # not cropped yet
            else:
                out.append((max(0, min(origin[1], h3 - 1)), max(0, min(origin[0], w3 - 1))))
        return out

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        if 'rgb_tables' not in metadata:
            return x
        plans = metadata.get('_rgbt_plans') if '_rgbt_plans' in metadata else None
        if plans is None or any(p is not None and p['device'] != x.device for p in plans):
            plans = self._build_plans(metadata, x.shape[0], x.device)
        if not any(p is not None for p in plans):
            return x
        origins = self._origins(metadata, x, plans)
        out = x.clone()
        _, _, H, W = x.shape
        for i, plan in enumerate(plans):
            if plan is None:
                continue
            oy, ox = origins[i]
            if not use_strips(x, metadata, self):
                out[i] = self._render_rows(x[i], plan, oy, ox, 0)
                continue
            dst = out[i]

            def one(span, xi=x[i], dst=dst, plan=plan, oy=oy, ox=ox):
                start, stop = span
                dst[:, start:stop] = self._render_rows(xi[:, start:stop], plan, oy, ox, start)

            for_each_strip(one, strip_spans(H, max(1, STRIP_PIXELS // W)))
        return out

    def _render_rows(self, img: torch.Tensor, plan: Dict[str, Any], oy: int, ox: int, first_row: int) -> torch.Tensor:
        """ProcessRGBTables on rows first_row.. of one image (3, h, W) -> (3, h, W)."""
        C, h, w = img.shape
        flat = img.reshape(3, -1).float()
        src = (flat[0], flat[1], flat[2])
        h3, w3 = plan['stage3']
        ys = (torch.arange(first_row, first_row + h, device=img.device) + oy).clamp(0, max(h3 - 1, 0))
        xs = (torch.arange(w, device=img.device) + ox).clamp(0, max(w3 - 1, 0))
        overrange = plan['overrange']
        entries = plan['entries']
        masks = [None if m is None else self._mask_window(m, ys, xs).reshape(-1) for _, m in entries]

        if plan['sequential']:
            # Background weight: 1 - min(1, sum of the other masks), in tag order.
            if any(m is None for m in masks) and len(masks) > 1:
                total = None
                for m in masks:
                    if m is not None:
                        total = m if total is None else total + m
                bg = 1.0 - bounded(total, None, 1.0)
                masks = [bg if m is None else m for m in masks]
            rgb = src
            for (table, _), m in zip(entries, masks):
                rgb = self._apply_table(rgb, table, m, overrange)
            res = rgb
        elif not entries:
            res = self._apply_table(src, plan['background'], None, overrange)
        else:
            # Weighted sum of the masked results plus the background (its table's result, or the source if none).
            cache: dict = {}
            done = [self._apply_table(src, table, None, overrange, cache) for table, _ in entries]
            bg = self._apply_table(src, plan['background'], None, overrange, cache) \
                if plan['background'] is not None else src
            del cache
            sums = [torch.zeros_like(src[0]) for _ in range(3)]
            msum = torch.zeros_like(src[0])
            for res_t, m in zip(done, masks):
                sums = [_fma(res_t[c], m, sums[c]) for c in range(3)]
                msum = msum + m
            bgw = 1.0 - bounded(msum, None, 1.0)
            sums = [_fma(bg[c], bgw, sums[c]) for c in range(3)]
            msum = msum + bgw
            norm = 1.0 / msum
            res = tuple(s * norm for s in sums)
        return torch.stack(res).reshape(C, h, w).to(img.dtype)

    @staticmethod
    def _mask_window(mask: Dict[str, Any], ys: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        """The stage-3 sized mask at rows ys and columns xs, as float32 weights.

        Two-pass integer bicubic resample (limited to the mask's pixel range) of just the needed
        rows and columns, then value * (1 / pixelRange). A float mask uses
        the 16-bit weights / 16384 instead of the SDK's float resample path, which is close but not bit-exact.
        """
        src, rng = mask['src'], mask['range']
        if 'rows' not in mask:
            win = src.index_select(0, ys).index_select(1, xs)
        else:
            mh, mw = mask['size']
            rc = mask['rows'][ys]
            row0 = (rc >> 7) + (1 - mask['rad_v'])
            fr = rc & 127
            cc = mask['cols'][xs]
            col0 = (cc >> 7) + (1 - mask['rad_h'])
            fc = cc & 127
            taps_v, taps_h = mask['wv'].shape[1], mask['wh'].shape[1]
            # Only the source columns the horizontal pass reads.
            c_lo = int(col0.min().clamp(0, mw - 1))
            c_hi = int((col0.max() + taps_h - 1).clamp(0, mw - 1))
            cols_src = src[:, c_lo:c_hi + 1]
            if rng is None:
                acc = torch.zeros((ys.numel(), cols_src.shape[1]), dtype=torch.float32, device=src.device)
                for k in range(taps_v):
                    acc = acc + (mask['wv'][fr, k].float() / 16384.0)[:, None] * \
                        cols_src.index_select(0, (row0 + k).clamp(0, mh - 1))
                tmp = acc
            else:
                acc = torch.full((ys.numel(), cols_src.shape[1]), 8192, dtype=torch.int64, device=src.device)
                for k in range(taps_v):
                    acc = acc + mask['wv'][fr, k][:, None] * cols_src.index_select(0, (row0 + k).clamp(0, mh - 1))
                tmp = torch.clamp(acc >> 14, 0, rng)
            out = None
            for k in range(taps_h):
                idx = (col0 + k).clamp(0, mw - 1) - c_lo
                term = (mask['wh'][fc, k][None, :].float() / 16384.0 if rng is None else mask['wh'][fc, k][None, :]) * \
                    tmp.index_select(1, idx)
                out = term if out is None else out + term
            win = out if rng is None else torch.clamp((out + 8192) >> 14, 0, rng)
        if rng is None:
            return win.float()
        return win.float() * float(np.float32(1.0) / np.float32(rng))

    def _clamp01(self, v: torch.Tensor, guard: bool = False) -> torch.Tensor:
        # Pin_real32: the clip of the mode. ``guard`` marks a clip the table values cannot reach (uint16
        # entries stay in [0, 1] up to rounding): plain clip in every mode, so later lookups see in-range values.
        if guard and self.leaky:
            return bounded(v, 0.0, 1.0)
        return self._clip(v)

    def _overrange(self, fn, v: torch.Tensor) -> torch.Tensor:
        """Over-range encode or decode of ``v`` (fn's guard clips v to >= 0).

        Soft mode: the continuation ``fn(clip(v)) + eps * (v - clip(v))``.
        """
        if self.leaky:
            return self._wrap_leaky(fn, v, 0.0, None)
        if not self.clip_grad:
            # straight_through: fn clips v to >= 0 first; clip it here with the gradient passed through
            # (fn's own clip then changes nothing and keeps the gradient).
            v = self._keep_gradient(v, torch.clamp(v, min=0.0))
        return fn(v)

    def _encode(self, rgb, t: Dict[str, Any], overrange: bool, cache: Optional[dict] = None) -> Dict[str, Any]:
        """Encode half up to the table read: matrix, gamut delta, gamma, tetrahedron.

        Depends only on the input and the table's primaries / gamma / gamut / size, so tables that
        share those share it through ``cache``.
        """
        enc, dec, gamut = t['enc'], t['dec'], t['gamut']
        if enc is None and overrange:
            enc = dec = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            gamut = True
        d = t['D']
        key = (enc, gamut, t['gamma_name'], d)
        if cache is not None and key in cache:
            return cache[key]
        r, g, b = rgb
        st = {'enc': enc, 'dec': dec, 'gamut': gamut}
        if enc is not None:
            rr = _fma(b, enc[2], _fma(g, enc[1], r * enc[0]))
            gg = _fma(b, enc[5], _fma(g, enc[4], r * enc[3]))
            bb = _fma(b, enc[8], _fma(g, enc[7], r * enc[6]))
            if overrange:
                rr, gg, bb = (self._overrange(_encode_overrange, v) for v in (rr, gg, bb))
            if self.leaky:
                # Soft mode: the table is read at the clipped value; what the clip took off is carried past
                # the table in encoded space (in full for gamut tables as in hard mode, times eps otherwise).
                from ..kernels.differentiable_ops import leaky_split
                r, dr_ = leaky_split(rr, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
                g, dg_ = leaky_split(gg, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
                b, db_ = leaky_split(bb, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
                st['delta'] = (rr - r, gg - g, bb - b) if gamut else (dr_, dg_, db_)
            else:
                r, g, b = self._clamp01(rr), self._clamp01(gg), self._clamp01(bb)
                if gamut:
                    st['delta'] = (rr - r, gg - g, bb - b)
        if t['enc_gamma'] is not None:
            r, g, b = (_interpolate(t['enc_gamma'], v) for v in (r, g, b))

        scale = float(d - 1)
        rs, gs, bs = r * scale, g * scale, b * scale
        # (int32) truncates; Pin_int32(0, ., d - 2)
        ri, gi, bi = (v.to(torch.int64).clamp(0, d - 2) for v in (rs, gs, bs))
        rf, gf, bf = rs - ri.to(rs.dtype), gs - gi.to(gs.dtype), bs - bi.to(bs.dtype)
        o001, o010, o100 = 1, d, d * d
        c_gr, c_bg, c_br = gf >= rf, bf >= gf, bf >= rf
        base = (ri * d + gi) * d + bi
        st['i0'] = base
        st['i1'] = base + torch.where(c_gr, torch.where(c_bg, o001, o010), torch.where(c_br, o001, o100))
        st['i2'] = base + torch.where(c_gr, torch.where(c_bg | c_br, o010 + o001, o100 + o010),
                                      torch.where(c_br | c_bg, o100 + o001, o100 + o010))
        st['i3'] = base + (o100 + o010 + o001)
        # (f1, f2, f3): the fractions in decreasing order (the SDK's six cases)
        f1 = torch.maximum(rf, torch.maximum(gf, bf))
        f3 = torch.minimum(rf, torch.minimum(gf, bf))
        f2 = torch.maximum(torch.minimum(rf, gf), torch.minimum(torch.maximum(rf, gf), bf))
        st['w'] = ((1.0 - f1)[:, None], (f1 - f2)[:, None], (f2 - f3)[:, None], f3[:, None])
        if cache is not None:
            cache[key] = st
        return st

    def _apply_table(self, rgb, t: Dict[str, Any], m: Optional[torch.Tensor], overrange: bool,
                     cache: Optional[dict] = None):
        """Apply one table to flat float32 channels; mask ``m`` None means 1."""
        r_src, g_src, b_src = rgb
        st = self._encode(rgb, t, overrange, cache)
        enc, dec, gamut = st['enc'], st['dec'], st['gamut']
        w0, w1, w2, w3 = st['w']
        lut = t['lut']
        acc = w0 * lut[st['i0']]
        acc = _fma(w1, lut[st['i1']], acc)
        acc = _fma(w2, lut[st['i2']], acc)
        acc = _fma(w3, lut[st['i3']], acc)
        out = self._clamp01(acc * _INV_65535, guard=True)
        r, g, b = out[:, 0], out[:, 1], out[:, 2]

        if t['dec_gamma'] is not None:
            r, g, b = (_interpolate(t['dec_gamma'], v) for v in (r, g, b))
        if enc is not None:
            if 'delta' in st:
                dr, dg, db = st['delta']
                r, g, b = r + dr, g + dg, b + db
            if overrange:
                r, g, b = (self._overrange(_decode_overrange, v) for v in (r, g, b))
            rd = _fma(b, dec[2], _fma(g, dec[1], r * dec[0]))
            gd = _fma(b, dec[5], _fma(g, dec[4], r * dec[3]))
            bd = _fma(b, dec[8], _fma(g, dec[7], r * dec[6]))
            if not overrange:
                rd, gd, bd = self._clamp01(rd), self._clamp01(gd), self._clamp01(bd)
            r, g, b = rd, gd, bd
        if m is None:
            # Lerp_real32 (src, dst, 1.0f): src + (dst - src), not exactly dst
            return r_src + (r - r_src), g_src + (g - g_src), b_src + (b - b_src)
        return _fma(m, r - r_src, r_src), _fma(m, g - g_src, g_src), _fma(m, b - b_src, b_src)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(trainable={self.trainable})'


_DEFAULT_CROP = None


def _default_crop():
    """A DefaultCrop instance, for its geometry helpers (it has no parameters)."""
    global _DEFAULT_CROP
    if _DEFAULT_CROP is None:
        from .default_crop import DefaultCrop
        _DEFAULT_CROP = DefaultCrop()
    return _DEFAULT_CROP


def create_rgb_tables_module(trainable: bool = False) -> RGBTables:
    """Create an RGBTables module."""
    return RGBTables(trainable=trainable)
