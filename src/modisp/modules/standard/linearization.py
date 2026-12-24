"""Linearization: maps raw sensor values to [0, 1].

normalized = clip((raw - black_level) / (white_level - black_level), 0, 1), with the DNG
LinearizationTable, BlackLevelRepeatDim and BlackLevelDeltaH/V applied as the DNG SDK does. Input
is an integer tensor (the stored values), or a float tensor holding stored / 65535 (the default of
``load_raw``; a float tensor whose largest value is above 2 is taken as the stored values). A raw
marked by ``load_raw(values="linear")`` passes through unchanged.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Any, Optional, Tuple, Union, List
import numpy as np
import warnings
from ...warnings import MetadataWarning, warn as _warn

from ...core.base import Stage
from ..kernels.differentiable_ops import bounded
from ...crops.planner import crop_plans
from ...metadata.batch import Metadata
from .demosaic import Demosaic
from ...runtime import graph_needed


def _sdk_round(x: np.ndarray) -> np.ndarray:
    """Half away from zero, then truncate."""
    return np.trunc(np.where(x > 0, x + 0.5, x - 0.5)).astype(np.int64)


def sdk_linearize_tables(black: np.ndarray, white: float, repeat: Tuple[int, int],
                         delta_v: Optional[np.ndarray], delta_h: Optional[np.ndarray],
                         lin_table: Optional[np.ndarray], H: int, W: int) -> Dict[str, Any]:
    """Host-side tables for the exact linearization of one single-plane integer raw.

    The DNG SDK linearizes a plane for a uint16 destination with Stage3BlackLevel 0
    (``SupportsPreservedBlackLevels`` is false, so ``forceClipBlackLevel`` is on):

      * scale = 1 / (WhiteLevel - MaxBlackLevel), in real64;
      * no per-pixel black (pattern 1x1, no deltas) -> one uint16 LUT,
        ``Pin_uint16 (round (Pin (0, (x - black) * scale, 1) * 65535))``;
      * otherwise the 1/256 fixed-point path: ``lut[v] = round (v *
        scale * 65535 * 256)``, a per-row table ``b1`` (BlackDeltaV, or a
        rows-only pattern) and a per-(row phase, col) table ``b2`` (pattern
        columns + BlackDeltaH), each rounded separately, and
        ``out = Pin_uint16 ((lut[v] - b1 - b2 + 128) >> 8)``.

    ``black`` holds the (RoundBlacks-rounded) BlackLevel pattern, row-major.
    Returns {'lut': int64 (65536,), 'black': int64 (H, W) or None}; with
    'black' None the LUT is the final uint16 value.
    """
    tables = sdk_linearize_lut(black, white, repeat, delta_v, delta_h, lin_table, H, W)
    return {'lut': tables['lut'], 'black': sdk_black_map(tables, H, W)}


def _plane_levels(black: np.ndarray, white: np.ndarray, repeat: Tuple[int, int],
                  C: int) -> List[Tuple[np.ndarray, float]]:
    """(black pattern, white level) of each of C planes. BlackLevel is stored row, column, sample; WhiteLevel has one value per sample or one for all."""
    phases = max(1, int(repeat[0])) * max(1, int(repeat[1]))
    blacks = ([black.reshape(phases, C)[:, p] for p in range(C)] if C > 1 and black.size == phases * C
              else [black] * C)
    return [(blacks[p], float(white[p] if white.size > p else white[0])) for p in range(C)]


def _stack_planes(preps: List[Dict[str, Any]], black_map, device: torch.device) -> Dict[str, Any]:
    """One _lin_sdk entry from per-plane sdk_linearize_lut results: (65536,) LUT and (H, W) black for one plane, stacked to (C, 65536) and (C, H, W) otherwise."""
    luts = [torch.from_numpy(np.clip(t['lut'], -2**31, 2**31 - 1).astype(np.int32)).to(device) for t in preps]
    blacks = [black_map(t) for t in preps]
    if len(preps) == 1:
        return {'lut': luts[0], 'black': blacks[0]}
    return {'lut': torch.stack(luts), 'black': None if blacks[0] is None else torch.stack(blacks)}


def sdk_linearize_lut(black: np.ndarray, white: float, repeat: Tuple[int, int],
                      delta_v: Optional[np.ndarray], delta_h: Optional[np.ndarray],
                      lin_table: Optional[np.ndarray], H: int, W: int,
                      apply_deltas: bool = True) -> Dict[str, Any]:
    """The position-independent part of sdk_linearize_tables, for an H x W image.

    Returns the 'lut' plus the rounded black tables sdk_black_map reads. With ``apply_deltas``
    False the deltas only set the scale (a crop without a known position cannot index them).
    """
    rr, rc = max(1, int(repeat[0])), max(1, int(repeat[1]))
    pat = np.asarray(black, np.float64).reshape(-1)
    pat = (np.resize(pat, rr * rc) if pat.size != rr * rc else pat).reshape(rr, rc)

    # MaxBlackLevel: max over pattern phases of black + max delta per phase.
    max_dv = np.zeros(rr)
    max_dh = np.zeros(rc)
    if delta_v is not None:
        for j in range(rr):
            max_dv[j] = delta_v[j::rr].max() if delta_v[j::rr].size else 0.0
    if delta_h is not None:
        for k in range(rc):
            max_dh[k] = delta_h[k::rc].max() if delta_h[k::rc].size else 0.0
    max_black = max(0.0, float((pat + max_dv[:, None] + max_dh[None, :]).max()))
    scale = 1.0 / (float(white) - max_black)
    if not apply_deltas:
        delta_v = delta_h = None

    x = np.arange(65536, dtype=np.float64)
    if lin_table is not None and len(lin_table) > 0:
        tab = np.asarray(lin_table, np.float64)
        x = tab[np.minimum(np.arange(65536), len(tab) - 1)]

    two_d = delta_h is not None or rc > 1
    one_d = delta_v is not None or (not two_d and rr > 1)
    if not one_d and not two_d:
        y = np.clip((x - pat[0, 0]) * scale, 0.0, 1.0)
        return {'lut': np.clip(_sdk_round(y * 65535.0), 0, 65535), 'b1': None, 'b2': None}

    K = 65535.0 * 256.0
    lut = _sdk_round(x * scale * K)
    b2 = b1 = None
    if two_d:
        cols = W if delta_h is not None else rc
        b2 = np.zeros((rr, cols))
        for j in range(rr):
            b2[j] = pat[j, np.arange(cols) % rc]
        if delta_h is not None:
            dh = np.zeros(cols)
            dh[:min(cols, delta_h.size)] = delta_h[:cols]
            b2 = b2 + dh[None, :]
        b2 = _sdk_round(b2 * scale * K)
    if one_d:
        rows = H if delta_v is not None else rr
        b1 = np.zeros(rows) if two_d else pat[np.arange(rows) % rr, 0].astype(np.float64)
        if delta_v is not None:
            dv = np.zeros(rows)
            dv[:min(rows, delta_v.size)] = delta_v[:rows]
            b1 = b1 + dv
        b1 = _sdk_round(b1 * scale * K) if np.any(b1 != 0.0) else None
    return {'lut': lut, 'b1': b1, 'b2': b2, 'fixed_point': True}


def sdk_black_map(tables: Dict[str, Any], H: int, W: int, top: int = 0,
                  left: int = 0) -> Optional[np.ndarray]:
    """Per-pixel black of the H x W rectangle at (top, left), or None on the LUT-only path."""
    if not tables.get('fixed_point'):
        return None
    black_map = np.zeros((H, W), np.int64)
    rows, cols = np.arange(H) + top, np.arange(W) + left
    b1, b2 = tables['b1'], tables['b2']
    if b2 is not None:
        black_map += b2[rows[:, None] % b2.shape[0], cols[None, :] % b2.shape[1]]
    if b1 is not None:
        black_map += b1[rows % b1.size][:, None]
    return black_map


def sdk_black_map_tensor(tables: Dict[str, Any], H: int, W: int, device: torch.device,
                         top: int = 0, left: int = 0) -> Optional[Tensor]:
    """sdk_black_map as int32 on ``device``, built there from the small row and column tables."""
    if not tables.get('fixed_point'):
        return None
    b1, b2 = tables['b1'], tables['b2']
    bound = sum(int(np.abs(b).max()) for b in (b1, b2) if b is not None and b.size)
    dtype = torch.int32 if bound < 2**31 else torch.int64
    black_map = torch.zeros((H, W), dtype=dtype, device=device)
    rows = torch.arange(top, top + H, device=device)
    cols = torch.arange(left, left + W, device=device)
    if b2 is not None:
        t = torch.from_numpy(b2).to(device=device, dtype=dtype)
        black_map += t[rows % t.shape[0]][:, cols % t.shape[1]]
    if b1 is not None:
        t = torch.from_numpy(b1).to(device=device, dtype=dtype)
        black_map += t[rows % t.numel()][:, None]
    return black_map.to(torch.int32)


LINEAR_MARKER = '_raw_values_linear'


def values_are_linear(metadata: Optional[Metadata]) -> bool:
    """True when every image is marked as already linearized (``load_raw(..., values="linear")``).

    The marker is a tensor field and also a key of the per-file source dicts, which is what survives
    ``Metadata.select`` (it drops unregistered private tensors).
    """
    if metadata is None:
        return False
    try:
        if LINEAR_MARKER in metadata:
            flags = [bool(v) for v in metadata.per_image(LINEAR_MARKER)]
        else:
            sources = getattr(metadata, '_sources', None)
            flags = [bool(d.get(LINEAR_MARKER)) for d in sources] if sources else []
    except (KeyError, AttributeError, TypeError):
        return False
    if any(flags) and not all(flags):
        raise ValueError("this batch mixes raw images loaded with values=\"linear\" and images that are not "
                         "linearized; render them in separate calls, or load them all with the same values=")
    return bool(flags) and all(flags)


class Linearization(Stage):
    """Normalizes raw values to [0, 1] with per-image black and white levels.

    Black level may be a scalar, a 2x2 (4 entries) or 4x2 (8 entries) pattern, or a per-plane
    pattern for multi-plane raws. Prenormalized input (divided by 65535) is scaled back to codes first.

        normalized = clip((raw - black) / (white - black), 0, 1)
    """
    needs_position = True
    in_space = "raw"
    out_space = "linear_raw"

    required_metadata = ['black_level', 'white_level']
    optional_metadata = ['black_level_repeat_dim', 'black_level_delta_v', 'black_level_delta_h',
                         'linearization_table', 'raw_is_float', 'raw_is_enhanced',
                         'original_height', 'original_width']

    UINT16_MAX = 65535.0
    # A float raw whose largest value is above this holds the stored values, not stored / 65535.
    CODES_ABOVE = 2.0

    def __init__(self, trainable: bool = False, clip_output: bool = True, **kwargs):
        """``clip_output``: clip the result to [0, 1]."""
        super().__init__(trainable=trainable, **kwargs)
        self.clip_output = clip_output
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache the exact SDK tables (``_lin_sdk``) and, if needed, ``_lin_black_mask`` / ``_lin_dynamic_range_mask`` ((N, 1, H, W), or (1, 1, H, W) if uniform)."""
        N, C, H, W = image_shape
        if '_lin_black_mask' in metadata or '_lin_sdk' in metadata:
            if self._caches_fit(metadata, N, H, W):
                return
            # Cached by an earlier render at another size (the caller's Metadata is reused): rebuild.
            for key in ('_lin_sdk', '_lin_black_mask', '_lin_dynamic_range_mask'):
                metadata.tensors.pop(key, None)
                metadata._uniform.pop(key, None)
                metadata._list_cache.pop(key, None)
        self._precompute_linearization_tables(metadata, N, metadata.device)

        # Built in every mode: soft mode keeps the exact forward (see _forward).
        self._precompute_sdk_tables(metadata, N, H, W, C)
        # Without a graph the exact tables are the whole answer. Whether a graph is needed
        # depends on the input, so _forward builds the masks when it is.
        if all(t is not None for t in metadata.get('_lin_sdk')):
            return
        self._precompute_masks(metadata, image_shape)

    @staticmethod
    def _caches_fit(metadata: Metadata, N: int, H: int, W: int) -> bool:
        """Whether the cached black maps / masks were built for an (N, H, W) image."""
        if '_lin_sdk' in metadata:
            sdk = metadata.get('_lin_sdk')
            if len(sdk) not in (1, N):
                return False
            for t in sdk:
                if t is not None and t['black'] is not None and tuple(t['black'].shape[-2:]) != (H, W):
                    return False
        if '_lin_black_mask' in metadata:
            for key in ('_lin_black_mask', '_lin_dynamic_range_mask'):
                m = metadata.get(key)
                if m.shape[0] not in (1, N) or tuple(m.shape[-2:]) not in ((H, W), (1, 1)):
                    return False
        return True

    def _precompute_masks(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """The analytic linearization's black level and dynamic range masks."""
        N, C, H, W = image_shape
        device = metadata.device
        dtype = torch.float32

        plans = crop_plans(metadata)
        if plans is not None:
            self._precompute_crop_masks(metadata, plans, C, H, W, device, dtype)
            self._precompute_float_stage(metadata, N, device)
            return

        both_uniform = metadata.is_uniform('black_level') and metadata.is_uniform('white_level')

        if both_uniform:
            black_levels = self._extract_levels(metadata, 'black_level', 1, device, dtype)
            white_levels = self._extract_levels(metadata, 'white_level', 1, device, dtype)
            black_mask, dr_mask = self._build_masks(black_levels, white_levels, 1, C, H, W, device, dtype,
                                                    self._extract_repeats(metadata, 1))
        else:
            black_levels = self._extract_levels(metadata, 'black_level', N, device, dtype)
            white_levels = self._extract_levels(metadata, 'white_level', N, device, dtype)
            black_mask, dr_mask = self._build_masks(black_levels, white_levels, N, C, H, W, device, dtype,
                                                    self._extract_repeats(metadata, N))

        # BlackLevelDeltaH/V (DNG tags 50715/50716) shift the black level per column / row.
        black_mask, dr_mask = self._apply_black_deltas(
            metadata, black_mask, dr_mask, H, W, device, dtype
        )

        # The DNG SDK normalizes every pixel of a plane by one scale, 1 / (WhiteLevel - MaxBlackLevel)
        # (`minRange = fWhiteLevel[plane] - info.MaxBlackLevel(plane)`), where MaxBlackLevel is the
        # largest black over the repeat pattern including the row/column deltas, not a per-pixel
        # `white - black(row, col)`. The two differ whenever the black pattern is uneven.
        dr_mask = self._dynamic_range_from_max_black(black_mask, dr_mask)

        metadata.add('_lin_black_mask', black_mask, uniform=both_uniform)
        metadata.add('_lin_dynamic_range_mask', dr_mask, uniform=both_uniform)
        self._precompute_float_stage(metadata, N, device)

    def _precompute_float_stage(self, metadata: Metadata, N: int, device: torch.device) -> None:
        """``_lin_float_stage``: (N, 1, 1, 1) bool, True where the SDK's linearized image is float.

        The SDK keeps it uint16 for integer raws, but float for enhanced images (Stage3BlackLevel is
        subtracted in the float render buffer) and floating-point raws. Those must not be snapped to
        the uint16 grid.
        """
        flags = []
        for key in ('raw_is_float', 'raw_is_enhanced'):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                vals = None
            row = []
            for i in range(N):
                v = vals[i] if vals is not None and i < len(vals) else (
                    vals[0] if vals is not None and len(vals) == 1 else None)
                if isinstance(v, torch.Tensor):
                    v = v.detach().cpu().flatten()[0].item() if v.numel() else 0
                try:
                    row.append(bool(float(np.asarray(v, dtype=np.float64).reshape(-1)[0])) if v is not None else False)
                except (TypeError, ValueError, IndexError):
                    row.append(False)
            flags.append(row)
        mask = [a or b for a, b in zip(*flags)]
        metadata.add('_lin_float_stage', torch.tensor(mask, device=device).view(N, 1, 1, 1))

    def _precompute_sdk_tables(self, metadata: Metadata, N: int, H: int, W: int, C: int = 1) -> None:
        """Per-image exact SDK linearization tables (see sdk_linearize_tables).

        Adds ``_lin_sdk``: list (length N, or 1 when uniform) of {'lut': int32 (65536,), 'black':
        int32 (H, W) or None} on the device, or None for images on the analytic path (float raws,
        enhanced). With C > 1 planes the SDK linearizes each plane with its own black pattern and
        white level, so 'lut' is (C, 65536) and 'black' (C, H, W).
        """
        device = metadata.device

        def per_image(key):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                return [None] * N
            vals = list(vals) if vals is not None else []
            return [vals[i] if i < len(vals) else (vals[0] if len(vals) == 1 else None) for i in range(N)]

        def host(v):
            if v is None:
                return None
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            a = np.asarray([float(e) for e in np.asarray(v, dtype=object).reshape(-1)], np.float64)
            return a if a.size else None

        names = ('black_level', 'white_level', 'black_level_repeat_dim', 'black_level_delta_v',
                 'black_level_delta_h', 'raw_is_float', 'raw_is_enhanced')
        cols = {k: per_image(k) for k in names}
        tables = metadata.get('_lin_tables') if '_lin_tables' in metadata else None
        plans = crop_plans(metadata)
        orig_h, orig_w = ((self._original_extents(metadata, N, H, W)) if plans is None else
                          ([p.full_height for p in plans], [p.full_width for p in plans]))
        uniform = all(metadata.is_uniform(k) for k in names if k in metadata) and (
            tables is None or len(tables) == 1)
        n = 1 if uniform else N
        if plans is not None:
            metadata.add('_lin_sdk', self._crop_sdk_tables(cols, tables, host, plans, n, H, W, device, C))
            return
        out = []
        for i in range(n):
            # Float stage 2 (see _precompute_float_stage).
            is_float = any(f is not None and f[0] > 0 for f in (host(cols['raw_is_float'][i]),
                                                                host(cols['raw_is_enhanced'][i])))
            black, white = host(cols['black_level'][i]), host(cols['white_level'][i])
            if is_float or black is None or white is None:
                out.append(None)
                continue
            rep = host(cols['black_level_repeat_dim'][i])
            dv, dh = host(cols['black_level_delta_v'][i]), host(cols['black_level_delta_h'][i])
            if dv is not None and dv.size == 1:
                dv = np.full(orig_h[i], dv[0])
            if dh is not None and dh.size == 1:
                dh = np.full(orig_w[i], dh[0])
            table = None
            if tables is not None:
                t = tables[i] if i < len(tables) else tables[0]
                table = t.detach().cpu().numpy() if t is not None else None
            repeat = (int(rep[0]), int(rep[1])) if rep is not None and rep.size >= 2 else (1, 1)
            preps = [sdk_linearize_lut(b, w, repeat, dv, dh, table, H, W)
                     for b, w in _plane_levels(black, white, repeat, C)]
            out.append(_stack_planes(preps, lambda t: sdk_black_map_tensor(t, H, W, device), device))
        metadata.add('_lin_sdk', out, uniform=uniform)

    def _crop_sdk_tables(self, cols: Dict[str, List], tables, host, plans, n: int, H: int, W: int,
                         device: torch.device, C: int = 1) -> List:
        """_lin_sdk for a batch of crops: one LUT per source image, one black map per crop."""
        shared = []
        for i in range(n):
            # Float stage 2 (see _precompute_float_stage).
            is_float = any(f is not None and f[0] > 0 for f in (host(cols['raw_is_float'][i]),
                                                                host(cols['raw_is_enhanced'][i])))
            black, white = host(cols['black_level'][i]), host(cols['white_level'][i])
            if is_float or black is None or white is None:
                shared.append(None)
                continue
            rep = host(cols['black_level_repeat_dim'][i])
            dv, dh = host(cols['black_level_delta_v'][i]), host(cols['black_level_delta_h'][i])
            full_h, full_w = plans[i].full_height, plans[i].full_width
            if dv is not None and dv.size == 1:
                dv = np.full(full_h, dv[0])
            if dh is not None and dh.size == 1:
                dh = np.full(full_w, dh[0])
            t = tables[i if i < len(tables) else 0] if tables is not None else None
            repeat = (int(rep[0]), int(rep[1])) if rep is not None and rep.size >= 2 else (1, 1)
            preps = [sdk_linearize_lut(b, w, repeat, dv, dh, t.detach().cpu().numpy() if t is not None else None,
                                       full_h, full_w, apply_deltas=plans[i].placed)
                     for b, w in _plane_levels(black, white, repeat, C)]
            shared.append(preps)
        out = []
        for i, p in enumerate(plans):
            entry = shared[i if n > 1 else 0]
            if entry is None:
                out.append(None)
                continue
            out.append(_stack_planes(entry, lambda t: sdk_black_map_tensor(t, H, W, device, p.window.top,
                                                                           p.window.left), device))
        return out

    def _precompute_crop_masks(self, metadata: Metadata, plans: List, C: int, H: int, W: int,
                               device: torch.device, dtype: torch.dtype) -> None:
        """_lin_black_mask and _lin_dynamic_range_mask for a batch of crops.

        The black pattern is built once on a small block and read at each crop's position, so no
        full-image mask is allocated. The dynamic range is the SDK's single per-plane scale (see
        _dynamic_range_from_max_black): it uses the whole image's maximum black, deltas included,
        whatever part the crop shows.
        """
        N = len(plans)
        uniform = all(metadata.is_uniform(k) for k in ('black_level', 'white_level') if k in metadata)
        n = 1 if uniform else N
        black_levels = self._extract_levels(metadata, 'black_level', n, device, dtype)
        white_levels = self._extract_levels(metadata, 'white_level', n, device, dtype)
        repeats = self._extract_repeats(metadata, n)

        blocks = []
        for k in range(n):
            rr, cc = repeats[k] if repeats[k] is not None else (1, 1)
            b, d = self._build_masks([black_levels[k]], [white_levels[k]], 1, C,
                                     rr * 4, cc * 4, device, dtype, [repeats[k]])
            blocks.append((b[0], (d + b)[0].amax(dim=(-2, -1), keepdim=True)))

        deltas = []
        for i, p in enumerate(plans):
            dv = self._delta_vector(metadata, 'black_level_delta_v', p.full_height, i, device, dtype)
            dh = self._delta_vector(metadata, 'black_level_delta_h', p.full_width, i, device, dtype)
            deltas.append((dv, dh))
        constant = (all(dv is None and dh is None for dv, dh in deltas)
                    and all(bool((b == b.flatten(1).amax(1).view(-1, 1, 1)).all()) for b, _ in blocks))

        masks, ranges = [], []
        for i, p in enumerate(plans):
            block, white = blocks[i if n > 1 else 0]
            dv, dh = deltas[i]
            _, bh, bw = block.shape
            rows = torch.arange(H, device=device) + p.window.top
            cols = torch.arange(W, device=device) + p.window.left
            mask = block[:, :1, :1] if constant else block[:, rows[:, None] % bh, cols[None, :] % bw]
            if p.placed and dv is not None:
                mask = mask + dv[rows.clamp(max=p.full_height - 1)].view(1, -1, 1)
            if p.placed and dh is not None:
                mask = mask + dh[cols.clamp(max=p.full_width - 1)].view(1, 1, -1)
            masks.append(mask)
            max_black = block
            if dv is not None:
                max_black = max_black + torch.stack([dv[j::bh].amax() for j in range(bh)]).view(1, -1, 1)
            if dh is not None:
                max_black = max_black + torch.stack([dh[j::bw].amax() for j in range(bw)]).view(1, 1, -1)
            dr = white - max_black.amax(dim=(-2, -1), keepdim=True)
            ranges.append(torch.where(dr == 0, torch.ones_like(dr), dr))

        metadata.add('_lin_black_mask', torch.stack(masks))
        metadata.add('_lin_dynamic_range_mask', torch.stack(ranges))

    def _sdk_exact(self, x: Tensor, metadata: Metadata,
                   prenormalized: Optional[List[bool]] = None) -> Union[Tensor, List[Optional[Tensor]], None]:
        """Exact SDK stage-2 values in [0, 1] for prenormalized integer input.

        Returns an (N, C, H, W) tensor when every image has them, None when none has, else a list of
        per-image (C, H, W) tensors or None. An image has none when it is on the analytic path
        (float raw, enhanced: no ``_lin_sdk`` table) or is not prenormalized. Deciding per image
        keeps a render independent of its batch.
        """
        if '_lin_sdk' not in metadata:
            return None
        sdk = metadata.get('_lin_sdk')
        N = x.shape[0]
        if len(sdk) == 1 and N > 1:
            sdk = sdk * N
        sdk = [sdk[i] if i < len(sdk) and (prenormalized is None or prenormalized[i]) else None
               for i in range(N)]
        if all(t is None for t in sdk):
            return None
        codes = torch.clamp(torch.round(x.detach() * self.UINT16_MAX), 0, 65535).long()
        if N > 1 and all(t is not None and t['black'] is None and t['lut'] is sdk[0]['lut'] for t in sdk) \
                and sdk[0]['lut'].dim() == 1:
            return sdk[0]['lut'][codes].to(x.dtype) / self.UINT16_MAX    # same table throughout
        outs = []
        for i in range(N):
            if sdk[i] is None:
                outs.append(None)
                continue
            lut = sdk[i]['lut']
            v = (lut[codes[i]] if lut.dim() == 1 else
                 torch.gather(lut, 1, codes[i].reshape(lut.shape[0], -1)).reshape(codes[i].shape))
            if sdk[i]['black'] is not None:
                v = torch.bitwise_right_shift(v - sdk[i]['black'] + 128, 8)
            outs.append(torch.clamp(v, 0, 65535))
        if all(o is not None for o in outs):
            return torch.stack(outs).to(x.dtype) / self.UINT16_MAX
        return [o.to(x.dtype) / self.UINT16_MAX if o is not None else None for o in outs]

    @staticmethod
    def _prenormalized(x: Tensor, metadata: Optional[Metadata] = None) -> List[bool]:
        """Per image: is the input prenormalized (stored value / 65535) rather than raw codes?

        Integer tensors are converted to prenormalized before this runs (see ``_forward``), so here
        a float tensor is prenormalized unless its largest value is above ``CODES_ABOVE``: only a
        float tensor holding the stored values themselves is that large. A network output
        that overshoots 1.0 is therefore still prenormalized. Uses each image's own extent (as
        demosaic does), so batch padding, NaN included, cannot change the decision.
        """
        N, _, H, W = x.shape
        xd = x.detach()
        top = Linearization.CODES_ABOVE
        extents = Demosaic._tensor_extents(metadata, N, H, W) if metadata is not None else [(H, W)] * N
        if all(e == (H, W) for e in extents):
            if N == 1:
                return [not (xd.max().item() > top)]
            return [bool(v) for v in ~(xd.amax(dim=(1, 2, 3)) > top)]
        mx = torch.stack([xd[i, :, :h, :w].amax() for i, (h, w) in enumerate(extents)])
        return [bool(v) for v in ~(mx > top)]

    @classmethod
    def _stored_to_scaled(cls, x: Tensor) -> Tensor:
        """An integer raw tensor (stored values) as stored / 65535 float32."""
        from ...core.base import normalize_raw_batch
        return normalize_raw_batch(x)

    @staticmethod
    def _dynamic_range_from_max_black(black_mask: Tensor, dr_mask: Tensor) -> Tensor:
        """Turn the per-pixel (white - black) map from _build_masks into the SDK's one denominator per plane, ``white - max(black over the plane)``.

        White is recovered as ``dr_mask + black_mask`` (it can differ per plane).
        """
        white = dr_mask + black_mask
        max_black = black_mask.amax(dim=(-2, -1), keepdim=True)
        # White is constant across a plane.
        white_per_plane = white.amax(dim=(-2, -1), keepdim=True)
        dr = white_per_plane - max_black
        dr = torch.where(dr == 0, torch.ones_like(dr), dr)
        return dr.expand_as(black_mask)

    @staticmethod
    def _original_extents(metadata: Metadata, N: int, H: int, W: int):
        """Per-image (height, width) of the real image inside a padded batch; the tensor extent if the metadata is absent."""
        def _dim(key: str, cap: int):
            out = []
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                vals = []
            for i in range(N):
                v = vals[i] if i < len(vals) else None
                try:
                    if isinstance(v, torch.Tensor):
                        v = v.flatten()[0].item() if v.numel() else None
                    v = int(v) if v is not None else None
                except (TypeError, ValueError):
                    v = None
                out.append(cap if not v or v <= 0 or v > cap else v)
            return out
        return _dim('original_height', H), _dim('original_width', W)

    @staticmethod
    def _delta_vector(metadata: Metadata, key: str, expected: int, idx: int,
                      device: torch.device, dtype: torch.dtype) -> Optional[Tensor]:
        """Image idx's BlackLevelDeltaH/V as a vector of ``expected`` entries, or None."""
        try:
            vals = metadata.per_image(key)
        except (KeyError, AttributeError):
            return None
        if not vals or idx >= len(vals) or vals[idx] is None:
            return None
        v = vals[idx]
        if isinstance(v, torch.Tensor):
            t = v.flatten().to(device=device, dtype=dtype)
        else:
            t = torch.tensor([float(e) for e in np.asarray(v).flatten()],
                             device=device, dtype=dtype)
        if t.numel() == 0:
            return None
        if t.numel() == 1:
            return t.expand(expected).clone()
        if t.numel() != expected:
            # A length other than the active-area extent would misalign the correction.
            _warn("linearization", f"{key} has {t.numel()} entries but the image has {expected}; this delta is ignored",
                  "pass one value per active-area row or column.", MetadataWarning)
            return None
        return t

    def _apply_black_deltas(self, metadata: Metadata, black_mask: Tensor,
                            dr_mask: Tensor, H: int, W: int,
                            device: torch.device, dtype: torch.dtype):
        """Add BlackLevelDeltaV (per row) and BlackLevelDeltaH (per column).

        Per the DNG spec the effective black is ``BlackLevel[pattern] + BlackDeltaV[row] + BlackDeltaH[col]``,
        with deltas indexed in ActiveArea coordinates (the frame the raw loader crops to).

        Returns (black_mask, dr_mask), unchanged when neither tag is present.
        """
        # Per image: the deltas are indexed in the image's own ActiveArea, so in a padded batch both
        # the vector and the extent it is validated against must be the image's own.
        # The mask may be built with N=1 (uniform black levels) while the deltas are per image, so
        # loop over the real batch size.
        N = max(black_mask.shape[0], getattr(metadata, '_batch_size', 1) or 1)
        orig_h, orig_w = self._original_extents(metadata, N, H, W)

        have_any = False
        deltas = []
        for i in range(N):
            dv = self._delta_vector(metadata, 'black_level_delta_v', orig_h[i], i, device, dtype)
            dh = self._delta_vector(metadata, 'black_level_delta_h', orig_w[i], i, device, dtype)
            deltas.append((dv, dh))
            have_any = have_any or dv is not None or dh is not None
        if not have_any:
            return black_mask, dr_mask

        # The masks may be broadcast views.
        black_mask = black_mask.expand(N, -1, H, W).clone()
        dr_mask = dr_mask.expand(N, -1, H, W).clone()

        for i, (dv, dh) in enumerate(deltas):
            # Only the unpadded region is corrected.
            h_i, w_i = orig_h[i], orig_w[i]
            if dv is not None:
                d = dv.view(1, h_i, 1)
                black_mask[i, :, :h_i, :w_i] += d
                dr_mask[i, :, :h_i, :w_i] -= d
            if dh is not None:
                d = dh.view(1, 1, w_i)
                black_mask[i, :, :h_i, :w_i] += d
                dr_mask[i, :, :h_i, :w_i] -= d

        dr_mask = torch.where(dr_mask == 0, torch.ones_like(dr_mask), dr_mask)
        return black_mask, dr_mask

    def _precompute_linearization_tables(self, metadata: Metadata, N: int,
                                         device: torch.device) -> None:
        """Cache the per-image LinearizationTable (DNG tag 50712) as ``_lin_tables``: a list (length N, or 1 when uniform) of 1-D float tensors, None where absent."""
        if '_lin_tables' in metadata:
            return

        is_uniform = (metadata.is_uniform('linearization_table')
                      if 'linearization_table' in metadata else True)
        n = 1 if is_uniform else N

        try:
            raw_tables = metadata.per_image('linearization_table')
        except (KeyError, AttributeError):
            metadata.add('_lin_tables', [None] * n, uniform=is_uniform)
            return

        tables: List[Optional[torch.Tensor]] = []
        for i in range(n):
            t = raw_tables[i] if i < len(raw_tables) else None
            if t is None:
                tables.append(None)
                continue
            if isinstance(t, torch.Tensor):
                tt = t.flatten().to(device=device, dtype=torch.float32)
            else:
                arr = np.asarray(t).astype(np.float32).flatten()
                tt = torch.from_numpy(arr).to(device)
            tables.append(tt if tt.numel() > 1 else None)

        metadata.add('_lin_tables', tables, uniform=is_uniform)

    def _apply_linearization_table(self, raw: Tensor, metadata: Metadata) -> Tensor:
        """Map raw codes (0..65535, the SDK's stored-value domain) through the DNG LinearizationTable, if present.

        Per the DNG spec, ``x = lut[min(stored_value, lutEntries - 1)]``: a clipped lookup without
        interpolation, applied before black-level subtraction and normalization.
        """
        if '_lin_tables' not in metadata:
            return raw

        tables = metadata.get('_lin_tables')
        if not tables or all(t is None for t in tables):
            return raw

        N = raw.shape[0]
        if len(tables) == 1 and N > 1:
            tables = tables * N

        outputs = []
        for i in range(N):
            table = tables[i] if i < len(tables) else None
            if table is None:
                outputs.append(raw[i:i + 1])
                continue
            codes = raw[i:i + 1]
            idx = torch.clamp(torch.round(codes), 0, table.numel() - 1).long()
            out = table[idx]
            if codes.requires_grad:
                # Exact lookup forward; the table's local slope backward.
                out = out + torch.gradient(table)[0][idx] * (codes - codes.detach())
            outputs.append(out)

        return torch.cat(outputs, dim=0)

    def _build_masks(
        self,
        black_levels: List[Tensor],
        white_levels: List[Tensor],
        N: int, C: int, H: int, W: int,
        device: torch.device,
        dtype: torch.dtype,
        repeats: Optional[List[Optional[Tuple[int, int]]]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Build black level and dynamic range masks from extracted levels.

        Per the DNG spec BlackLevel holds ``BlackLevelRepeatRows x BlackLevelRepeatCols x
        SamplesPerPixel`` values. Single-plane (CFA) raws give 1, 4 (2x2) or 8 (4x2 / 2x4) entries
        and a channel-independent mask; multi-plane raws (LinearRaw RGB, dual-pixel) give
        a multiple of the plane count and need a per-channel mask. ``repeats`` (BlackLevelRepeatDim)
        settles the layout when the count is ambiguous: a 2-plane raw with a 2x2 pattern also has 8
        entries, which must not be read as a 4x2 single-plane pattern.
        """
        def rep_of(i):
            r = repeats[i] if repeats is not None and i < len(repeats) else None
            return r if r is not None and r[0] >= 1 and r[1] >= 1 else None

        def plane_whites(i):
            # One WhiteLevel per plane (DNG allows it), only when they differ; else None.
            w = white_levels[i].flatten()
            return w if C > 1 and w.numel() == C and bool((w != w[0]).any()) else None

        def is_per_channel(i, bl):
            if plane_whites(i) is not None:
                return True
            n, r = bl.numel(), rep_of(i)
            if C > 1 and r is not None and n > 1 and n == r[0] * r[1] * C:
                return True
            return n not in (1, 4, 8) or (C > 1 and n == C)

        # Channel-independent masks are built once and broadcast (1/C the memory).
        per_channel = any(is_per_channel(i, bl) for i, bl in enumerate(black_levels))
        mask_c = C if per_channel else 1

        black_mask = torch.zeros(N, mask_c, H, W, device=device, dtype=dtype)
        dr_mask = torch.zeros(N, mask_c, H, W, device=device, dtype=dtype)

        for i in range(N):
            bl = black_levels[i].flatten()
            wl = white_levels[i].flatten()
            dr = wl[0] - bl
            n = bl.numel()

            r = rep_of(i)
            if not per_channel:
                if r is not None and n == r[0] * r[1] and n > 1:
                    rr, cc = r
                    for row in range(rr):
                        for col in range(cc):
                            black_mask[i, 0, row::rr, col::cc] = bl[row * cc + col]
                            dr_mask[i, 0, row::rr, col::cc] = dr[row * cc + col]
                elif n == 1:
                    black_mask[i, 0, :, :] = bl[0]
                    dr_mask[i, 0, :, :] = dr[0]
                elif n == 4:
                    black_mask[i, 0, 0::2, 0::2] = bl[0]
                    black_mask[i, 0, 0::2, 1::2] = bl[1]
                    black_mask[i, 0, 1::2, 0::2] = bl[2]
                    black_mask[i, 0, 1::2, 1::2] = bl[3]
                    dr_mask[i, 0, 0::2, 0::2] = dr[0]
                    dr_mask[i, 0, 0::2, 1::2] = dr[1]
                    dr_mask[i, 0, 1::2, 0::2] = dr[2]
                    dr_mask[i, 0, 1::2, 1::2] = dr[3]
                else:  # n == 8, 4x2 repeat pattern
                    for row_offset in range(4):
                        black_mask[i, 0, row_offset::4, 0::2] = bl[row_offset * 2]
                        black_mask[i, 0, row_offset::4, 1::2] = bl[row_offset * 2 + 1]
                        dr_mask[i, 0, row_offset::4, 0::2] = dr[row_offset * 2]
                        dr_mask[i, 0, row_offset::4, 1::2] = dr[row_offset * 2 + 1]
                continue

            # Per-channel (multi-plane raw); white is one value per plane when they differ.
            pw = plane_whites(i)
            wl_c = pw if pw is not None else wl[0].expand(C)
            if n == C:
                for c in range(C):
                    black_mask[i, c, :, :] = bl[c]
                    dr_mask[i, c, :, :] = wl_c[c] - bl[c]
            elif n % C == 0:
                # repeat_rows x repeat_cols x C, row-major with the sample index fastest (DNG spec order).
                cells = n // C
                if r is not None and r[0] * r[1] == cells:
                    rr, cc = r
                else:
                    rr = 2 if cells % 2 == 0 else 1
                    cc = cells // rr
                for r in range(rr):
                    for col in range(cc):
                        base = (r * cc + col) * C
                        for c in range(C):
                            black_mask[i, c, r::rr, col::cc] = bl[base + c]
                            dr_mask[i, c, r::rr, col::cc] = wl_c[c] - bl[base + c]
            elif n == 1:
                black_mask[i, :, :, :] = bl[0]
                dr_mask[i, :, :, :] = (wl_c - bl[0]).view(C, 1, 1)
            else:
                raise ValueError(
                    f"Unsupported black level with {n} elements for a "
                    f"{C}-plane raw (expected 1, {C}, or a multiple of {C})"
                )

        dr_mask = torch.where(dr_mask == 0, torch.ones_like(dr_mask), dr_mask)

        if mask_c == 1 and C > 1:
            black_mask = black_mask.expand(N, C, H, W)
            dr_mask = dr_mask.expand(N, C, H, W)

        return black_mask, dr_mask

    def _forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """Linearize an (N, C, H, W) raw batch (codes or prenormalized) to [0, 1]."""
        if values_are_linear(metadata):
            return x    # load_raw(values="linear"): already linearized
        if not x.is_floating_point():
            x = self._stored_to_scaled(x)
        prenormalized = self._prenormalized(x, metadata)
        any_prenormalized = any(prenormalized)

        # A standalone call (no Pipeline) has not run preprocess_metadata yet.
        if '_lin_black_mask' not in metadata and '_lin_sdk' not in metadata:
            self.preprocess_metadata(metadata, x.shape)

        exact = None
        if any_prenormalized:
            exact = self._sdk_exact(x, metadata, prenormalized)
            if isinstance(exact, Tensor) and not graph_needed(x, metadata, self) and not self.leaky:
                return exact
        if '_lin_black_mask' not in metadata:
            self._precompute_masks(metadata, x.shape)

        black_mask = metadata.get('_lin_black_mask')
        dr_mask = metadata.get('_lin_dynamic_range_mask')

        # Back to code space, then the LinearizationTable before black/white normalization.
        if all(prenormalized):
            raw = x * self.UINT16_MAX
        elif not any_prenormalized:
            raw = x
        else:
            scale = torch.tensor(prenormalized, device=x.device).view(-1, *([1] * (x.dim() - 1)))
            raw = torch.where(scale, x * self.UINT16_MAX, x)
        raw = self._apply_linearization_table(raw, metadata)
        result = (raw - black_mask) / dr_mask

        leak = None
        if self.clip_output:
            if self.leaky:
                # Soft mode: in range this is the exact integer path below; past black or white it
                # adds eps * (x_norm - clip(x_norm)).
                unclipped = result
                result = bounded(unclipped, 0.0, 1.0)
                leak = self._linearization_leak(unclipped, result, metadata)
                if not self.clip_grad:
                    result = unclipped
            else:
                # Exact clip; its gradient follows the mode.
                result = self._clip(result)

        # Use the SDK's exact integer arithmetic where available (integer raws: LUT + 1/256
        # fixed-point black per plane, see sdk_linearize_tables), else snap to the uint16 grid, per
        # image. The gradient is that of the affine map above.
        if not isinstance(exact, Tensor):
            snapped = torch.round(result * self.UINT16_MAX) / self.UINT16_MAX
            if '_lin_float_stage' in metadata:
                snapped = torch.where(metadata.get('_lin_float_stage'), result, snapped)
            if exact is not None:
                snapped = torch.stack([e if e is not None else snapped[i] for i, e in enumerate(exact)])
            exact = snapped
        result = exact.detach() + (result - result.detach())
        if leak is not None:
            result = result + leak

        return result
    
    def _linearization_leak(self, unclipped: Tensor, clipped: Tensor, metadata: Metadata) -> Tensor:
        """The soft-mode term eps * (x_norm - clip(x_norm)).

        Value: from x_norm snapped to the uint16 grid (float-stage images keep x_norm), so a code
        inside the range but one rounding error outside adds exactly 0.
        Gradient: that of the term itself; none with ``clip_grad=False`` (the clip's own path carries the identity gradient).
        """
        from ..kernels.differentiable_ops import _excess
        xd = unclipped.detach()
        q = torch.round(xd * self.UINT16_MAX) / self.UINT16_MAX
        if '_lin_float_stage' in metadata:
            q = torch.where(metadata.get('_lin_float_stage'), xd, q)
        value = _excess(q, 0.0, 1.0, self.clip_softness, torch.clamp(q, 0.0, 1.0), tail=self.soft_tail)
        if not self.clip_grad:
            return value
        # slope eps outside, 0 inside; gradient only
        eps_part = _excess(unclipped, 0.0, 1.0, self.clip_softness, clipped, tail=self.soft_tail)
        return value + (eps_part - eps_part.detach())

    @staticmethod
    def _extract_repeats(metadata: Metadata, n: int) -> List[Optional[Tuple[int, int]]]:
        """Per-image BlackLevelRepeatDim as (rows, cols), None where absent."""
        try:
            vals = metadata.per_image('black_level_repeat_dim')
        except (KeyError, AttributeError):
            return [None] * n
        out = []
        for i in range(n):
            v = vals[i] if vals is not None and i < len(vals) else None
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().flatten().tolist()
            try:
                v = [int(e) for e in np.asarray(v, dtype=np.float64).reshape(-1)] if v is not None else []
            except (TypeError, ValueError):
                v = []
            out.append((v[0], v[1]) if len(v) >= 2 else None)
        return out

    def _extract_levels(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype
    ) -> List[torch.Tensor]:
        """Per-image level tensors for ``key`` ('black_level' or 'white_level')."""
        try:
            levels = metadata.per_image(key)
        except KeyError:
            raise ValueError(f"Required metadata '{key}' not found")
        
        result = []
        for i in range(batch_size):
            if i < len(levels) and levels[i] is not None:
                level = levels[i]
                
                if isinstance(level, torch.Tensor):
                    level = level.to(device=device, dtype=dtype)
                elif isinstance(level, (list, tuple, np.ndarray)):
                    level = torch.tensor(level, device=device, dtype=dtype).flatten()
                else:
                    level = torch.tensor([float(level)], device=device, dtype=dtype)
                
                result.append(level)
            else:
                raise ValueError(f"Missing {key} for image {i}")
        
        return result
    
    def _apply_linearization_batched(
        self,
        x: torch.Tensor,
        black_levels: List[torch.Tensor],
        white_levels: List[torch.Tensor],
        metadata: Optional[Metadata] = None,
    ) -> torch.Tensor:
        """Linearize an (N, C, H, W) batch with per-image black / white level tensors (scalar, 4- or 8-entry)."""
        batch_size, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        result = x.clone()

        # Per image (see _prenormalized). A raw image holding only 0 and 1 would be taken as prenormalized.
        prenormalized = self._prenormalized(x, metadata)
        is_prenormalized = prenormalized[0]

        bl_sizes = [bl.numel() for bl in black_levels]

        if len(set(prenormalized)) > 1:
            # Images disagree on the input scale: one at a time, each with its own.
            for i in range(batch_size):
                result[i] = self._apply_single_image_linearization(
                    result[i], black_levels[i], white_levels[i], prenormalized[i]
                )
        elif all(size == 1 for size in bl_sizes):
            result = self._apply_scalar_levels_vectorized(
                result, black_levels, white_levels, is_prenormalized
            )
        elif all(size == 4 for size in bl_sizes):
            result = self._apply_bayer_levels_vectorized(
                result, black_levels, white_levels, is_prenormalized
            )
        elif all(size == 8 for size in bl_sizes):
            result = self._apply_8element_levels_vectorized(
                result, black_levels, white_levels, is_prenormalized
            )
        else:
            # Mixed black level types: per-image loop.
            for i in range(batch_size):
                result[i] = self._apply_single_image_linearization(
                    result[i], black_levels[i], white_levels[i], is_prenormalized
                )

        return result
    
    def _apply_scalar_levels_vectorized(
        self,
        x: torch.Tensor,
        black_levels: List[torch.Tensor],
        white_levels: List[torch.Tensor],
        is_prenormalized: bool = False
    ) -> torch.Tensor:
        """Linearize (N, C, H, W) with scalar black / white levels; ``is_prenormalized``: input was divided by 65535."""
        N = x.shape[0]

        bl = torch.stack([bl.flatten()[0] for bl in black_levels]).view(N, 1, 1, 1)
        C = x.shape[1]
        if any(w.numel() == C > 1 and bool((w != w[0]).any()) for w in white_levels):
            wl = torch.stack([w.flatten() if w.numel() == C else w.flatten()[:1].expand(C)
                              for w in white_levels]).view(N, C, 1, 1)
        else:
            wl = torch.stack([wl.flatten()[0] for wl in white_levels]).view(N, 1, 1, 1)

        if is_prenormalized:
            raw = x * self.UINT16_MAX
            dynamic_range = wl - bl
            dynamic_range = torch.where(
                dynamic_range == 0, torch.ones_like(dynamic_range), dynamic_range
            )
            result = (raw - bl) / dynamic_range
        else:
            dynamic_range = wl - bl
            dynamic_range = torch.where(
                dynamic_range == 0, torch.ones_like(dynamic_range), dynamic_range
            )
            result = (x - bl) / dynamic_range

        return result
    
    def _apply_bayer_levels_vectorized(
        self,
        x: torch.Tensor,
        black_levels: List[torch.Tensor],
        white_levels: List[torch.Tensor],
        is_prenormalized: bool = False
    ) -> torch.Tensor:
        """Linearize (N, C, H, W) with 4-entry black levels laid out as [[0, 1], [2, 3]], per-pixel (white - black)."""
        N, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        if is_prenormalized:
            raw = x * self.UINT16_MAX
        else:
            raw = x

        black_masks = torch.zeros(N, 1, H, W, device=device, dtype=dtype)
        dynamic_range_masks = torch.zeros(N, 1, H, W, device=device, dtype=dtype)

        for i, bl in enumerate(black_levels):
            bl = bl.flatten()
            wl_i = white_levels[i].flatten()[0]

            dr = wl_i - bl

            black_masks[i, 0, 0::2, 0::2] = bl[0]
            black_masks[i, 0, 0::2, 1::2] = bl[1]
            black_masks[i, 0, 1::2, 0::2] = bl[2]
            black_masks[i, 0, 1::2, 1::2] = bl[3]

            dynamic_range_masks[i, 0, 0::2, 0::2] = dr[0]
            dynamic_range_masks[i, 0, 0::2, 1::2] = dr[1]
            dynamic_range_masks[i, 0, 1::2, 0::2] = dr[2]
            dynamic_range_masks[i, 0, 1::2, 1::2] = dr[3]

        black_masks = black_masks.expand(N, C, H, W)
        dynamic_range_masks = dynamic_range_masks.expand(N, C, H, W)

        dynamic_range_masks = torch.where(
            dynamic_range_masks == 0,
            torch.ones_like(dynamic_range_masks),
            dynamic_range_masks
        )

        result = (raw - black_masks) / dynamic_range_masks

        return result

    def _apply_8element_levels_vectorized(
        self,
        x: torch.Tensor,
        black_levels: List[torch.Tensor],
        white_levels: List[torch.Tensor],
        is_prenormalized: bool = False
    ) -> torch.Tensor:
        """Linearize (N, C, H, W) with 8-entry black levels, a 4x2 tile (4 rows, 2 columns) in row-major order."""
        N, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        if is_prenormalized:
            raw = x * self.UINT16_MAX
        else:
            raw = x

        black_masks = torch.zeros(N, 1, H, W, device=device, dtype=dtype)
        dynamic_range_masks = torch.zeros(N, 1, H, W, device=device, dtype=dtype)

        for i, bl in enumerate(black_levels):
            bl = bl.flatten()
            wl_i = white_levels[i].flatten()[0]

            dr = wl_i - bl

            black_masks[i, 0, 0::4, 0::2] = bl[0]
            black_masks[i, 0, 0::4, 1::2] = bl[1]
            black_masks[i, 0, 1::4, 0::2] = bl[2]
            black_masks[i, 0, 1::4, 1::2] = bl[3]
            black_masks[i, 0, 2::4, 0::2] = bl[4]
            black_masks[i, 0, 2::4, 1::2] = bl[5]
            black_masks[i, 0, 3::4, 0::2] = bl[6]
            black_masks[i, 0, 3::4, 1::2] = bl[7]

            dynamic_range_masks[i, 0, 0::4, 0::2] = dr[0]
            dynamic_range_masks[i, 0, 0::4, 1::2] = dr[1]
            dynamic_range_masks[i, 0, 1::4, 0::2] = dr[2]
            dynamic_range_masks[i, 0, 1::4, 1::2] = dr[3]
            dynamic_range_masks[i, 0, 2::4, 0::2] = dr[4]
            dynamic_range_masks[i, 0, 2::4, 1::2] = dr[5]
            dynamic_range_masks[i, 0, 3::4, 0::2] = dr[6]
            dynamic_range_masks[i, 0, 3::4, 1::2] = dr[7]

        black_masks = black_masks.expand(N, C, H, W)
        dynamic_range_masks = dynamic_range_masks.expand(N, C, H, W)

        dynamic_range_masks = torch.where(
            dynamic_range_masks == 0,
            torch.ones_like(dynamic_range_masks),
            dynamic_range_masks
        )

        result = (raw - black_masks) / dynamic_range_masks

        return result

    def _apply_single_image_linearization(
        self,
        x: torch.Tensor,
        black_level: torch.Tensor,
        white_level: torch.Tensor,
        is_prenormalized: bool = False
    ) -> torch.Tensor:
        """Linearize one (C, H, W) image.

        ``black_level`` is a scalar, a 4/8-entry CFA pattern, or a multiple of the plane count for
        multi-plane raws. ``is_prenormalized``: input was divided by 65535.
        """
        C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        bl = black_level.flatten()
        wl = white_level.flatten()[0]

        if is_prenormalized:
            raw = x * self.UINT16_MAX
        else:
            raw = x

        # Other layouts (notably multi-plane raws, with repeat_rows*repeat_cols*C black entries) use _build_masks.
        wf = white_level.flatten()
        plane_white = C > 1 and wf.numel() == C and bool((wf != wf[0]).any())
        if bl.numel() not in (1, 4, 8) or (C > 1 and bl.numel() == C) or plane_white:
            black_mask, dr_mask = self._build_masks(
                [black_level], [white_level], 1, C, H, W, device, dtype
            )
            return (raw - black_mask[0]) / dr_mask[0]

        if bl.numel() == 1:
            dynamic_range = wl - bl[0]
            if dynamic_range != 0:
                result = (raw - bl[0]) / dynamic_range
            else:
                result = raw - bl[0]
        elif bl.numel() == 4:
            black_mask = torch.zeros(H, W, device=device, dtype=dtype)
            dr_mask = torch.zeros(H, W, device=device, dtype=dtype)

            dr = wl - bl

            black_mask[0::2, 0::2] = bl[0]
            black_mask[0::2, 1::2] = bl[1]
            black_mask[1::2, 0::2] = bl[2]
            black_mask[1::2, 1::2] = bl[3]

            dr_mask[0::2, 0::2] = dr[0]
            dr_mask[0::2, 1::2] = dr[1]
            dr_mask[1::2, 0::2] = dr[2]
            dr_mask[1::2, 1::2] = dr[3]

            dr_mask = torch.where(dr_mask == 0, torch.ones_like(dr_mask), dr_mask)

            result = (raw - black_mask.unsqueeze(0)) / dr_mask.unsqueeze(0)
        elif bl.numel() == 8:
            black_mask = torch.zeros(H, W, device=device, dtype=dtype)
            dr_mask = torch.zeros(H, W, device=device, dtype=dtype)

            dr = wl - bl

            black_mask[0::4, 0::2] = bl[0]
            black_mask[0::4, 1::2] = bl[1]
            black_mask[1::4, 0::2] = bl[2]
            black_mask[1::4, 1::2] = bl[3]
            black_mask[2::4, 0::2] = bl[4]
            black_mask[2::4, 1::2] = bl[5]
            black_mask[3::4, 0::2] = bl[6]
            black_mask[3::4, 1::2] = bl[7]

            dr_mask[0::4, 0::2] = dr[0]
            dr_mask[0::4, 1::2] = dr[1]
            dr_mask[1::4, 0::2] = dr[2]
            dr_mask[1::4, 1::2] = dr[3]
            dr_mask[2::4, 0::2] = dr[4]
            dr_mask[2::4, 1::2] = dr[5]
            dr_mask[3::4, 0::2] = dr[6]
            dr_mask[3::4, 1::2] = dr[7]

            dr_mask = torch.where(dr_mask == 0, torch.ones_like(dr_mask), dr_mask)

            result = (raw - black_mask.unsqueeze(0)) / dr_mask.unsqueeze(0)
        else:
            raise ValueError(f"Unsupported black level with {bl.numel()} elements")

        return result
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Linearize one raw image given dict metadata.

        Args:
            image: (H, W), (C, H, W) or (1, C, H, W) tensor, or an (H, W) array.
            metadata: dict with 'black_level' (scalar or 4-entry list/array) and 'white_level' (scalar).

        Returns:
            (C, H, W) in [0, 1].
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()
       
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            image = image.unsqueeze(0)
        
        device = image.device
        dtype = image.dtype
        
        black_level = metadata['black_level']
        white_level = metadata['white_level']
        
        if isinstance(black_level, (list, tuple)) and len(black_level) == 1:
            black_level = float(black_level[0])
        if isinstance(white_level, (list, tuple)) and len(white_level) == 1:
            white_level = float(white_level[0])
        
        if isinstance(black_level, (list, tuple, np.ndarray)):
            black_level = torch.tensor(black_level, device=device, dtype=dtype).flatten()
        else:
            black_level = torch.tensor([float(black_level)], device=device, dtype=dtype)
        
        if isinstance(white_level, (list, tuple, np.ndarray)):
            white_level = torch.tensor(white_level, device=device, dtype=dtype).flatten()
        else:
            white_level = torch.tensor([float(white_level)], device=device, dtype=dtype)
        
        result = self._apply_single_image_linearization(
            image.squeeze(0), black_level, white_level
        )
        
        if self.clip_output:
            result = self._keep_gradient(result, torch.clamp(result, 0.0, 1.0))
        
        return result
    
    def extra_repr(self) -> str:
        return f'trainable={self.trainable}, clip_output={self.clip_output}'


def create_linearization_module(
    trainable: bool = False,
    clip_output: bool = True
) -> Linearization:
    """Factory function to create a Linearization module."""
    return Linearization(trainable=trainable, clip_output=clip_output)