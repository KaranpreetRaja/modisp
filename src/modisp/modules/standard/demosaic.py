"""Demosaic of CFA mosaics (N, 1, H, W) in [0, 1] to RGB (N, 3, H, W) in [0, 1].

Two algorithms: "ahd" (default for 2x2 Bayer CFAs, see demosaic_ahd.py) and "bilinear". The bilinear
one matches the DNG SDK's uint16 integer arithmetic: weights 64 (0.25 * 256) and 128 (0.5 * 256),
rounding bias 128, shift right by 8, saturation at 65535. All four Bayer patterns share the same
interpolation; only the R/G/B positions differ, so every candidate average is computed once and
per-image masks (from the CFA pattern id) select the channels. Staggered and non-2x2 CFAs go through
the general kernel demosaic (kernels/general_demosaic.py).
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, Union, List, Optional
import numpy as np

from ..kernels.differentiable_ops import leaky_clip, leaky_round_clip, ste_floor_clamp


def _ste_round(x):
    """round(x) forward, identity backward."""
    return x + (torch.round(x) - x).detach()


def _ste_floor(x):
    """floor(x) forward, identity backward."""
    return x + (torch.floor(x) - x).detach()


# Floor and limit in one op, with identity backward (plain floor/clip would give zero gradient).
_ste_floor_clamp = ste_floor_clamp


# Per-pixel position class:
#   0 = red site, 1 = green on a red row, 2 = green on a blue row, 3 = blue site
# Indexed as _ROLE_TABLE[cfa_id][row & 1][col & 1].
_ROLE_TABLE_CPU = torch.tensor(
    [
        [[0, 1], [2, 3]],  # 0 RGGB
        [[3, 2], [1, 0]],  # 1 BGGR
        [[1, 0], [3, 2]],  # 2 GRBG
        [[2, 3], [0, 1]],  # 3 GBRG
    ],
    dtype=torch.int8,
)

# Per-device copies of _ROLE_TABLE_CPU and the (H,) / (W,) parity vectors, so they are not rebuilt per forward.
_ROLE_TABLE_CACHE: Dict[torch.device, torch.Tensor] = {}
_PARITY_CACHE: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def _role_table(device: torch.device) -> torch.Tensor:
    if not optimize_runtime():
        return _ROLE_TABLE_CPU.to(device)
    table = _ROLE_TABLE_CACHE.get(device)
    if table is None:
        table = _ROLE_TABLE_CPU.to(device)
        _ROLE_TABLE_CACHE[device] = table
    return table


def _parity(length: int, device: torch.device) -> torch.Tensor:
    """Cached (length,) int64 vector of index parities (0 = even, 1 = odd)."""
    if not optimize_runtime():
        return torch.arange(length, device=device) & 1
    key = (device, length)
    parity = _PARITY_CACHE.get(key)
    if parity is None:
        parity = torch.arange(length, device=device) & 1
        _PARITY_CACHE[key] = parity
    return parity


def _position_roles(cfa_ids: torch.Tensor, H: int, W: int,
                    device: torch.device) -> torch.Tensor:
    """Per-pixel position class (N, H, W), int8 in 0-3, from the (4, 2, 2) role table and 1-D parity vectors."""
    if cfa_ids.device != device:
        cfa_ids = cfa_ids.to(device)
    per_image = _role_table(device)[cfa_ids]           # (N, 2, 2)
    rows = _parity(H, device)                          # (H,)
    cols = _parity(W, device)                          # (W,)
    return per_image[:, rows][:, :, cols]              # (N, H, W)

from ...core.base import Stage, MixedCFABatchError
from ...runtime import STRIP_PIXELS, for_each_strip, optimize_runtime, strip_spans, use_strips
from ...crops.geometry import Geometry
from ...crops.planner import Rect, crop_plans, extend_edges
from ...metadata.batch import Metadata
from ...warnings import FallbackWarning, warn
from .demosaic_ahd import AHD_MARGIN, AHDInterpolation


# CFA id of a Bayer pattern read from an image offset by (row & 1, col & 1).
_CFA_ID_SHIFTED_CPU = torch.tensor(
    [
        [[0, 2], [3, 1]],  # 0 RGGB
        [[1, 3], [2, 0]],  # 1 BGGR
        [[2, 0], [1, 3]],  # 2 GRBG
        [[3, 1], [0, 2]],  # 3 GBRG
    ],
    dtype=torch.long,
)


class Layout:
    """Bayer pattern layout constants."""
    RGGB = 'rggb'
    BGGR = 'bggr'
    GRBG = 'grbg'
    GBRG = 'gbrg'


ALGORITHMS = ("ahd", "bilinear")


class Demosaic(AHDInterpolation, Stage):
    """Demosaic for any mix of RGGB / BGGR / GRBG / GBRG in a batch.

    Args:
        algorithm: "ahd" or "bilinear". None (default) is AHD on 2x2 Bayer CFAs and the generic
            bilinear-type path on other CFAs (X-Trans, staggered, 4-colour), without a warning. An explicit
            "ahd" on such a file warns once (FallbackWarning) and also uses the generic path. "bilinear" is
            the DNG SDK's interpolation and is needed for SDK-exact output.
        balance_mosaic: AHD only: scale the mosaic to the camera neutral (``camera_neutral``, else
            ``as_shot_neutral``, else unit gains) before interpolating, and undo it after. The output is
            camera RGB either way; white balance itself happens in ``camera_to_xyz``.
        trainable: Unused; the algorithm is fixed.

    Monochrome and LinearRaw images pass through. AHD reads 5 px around each output pixel, bilinear 1 px.
    AHD output is clipped to [0, 1] but not rounded to the 16-bit grid.
    """
    needs_position = True
    in_space = "linear_raw"
    out_space = "camera_rgb"
    
    required_metadata = ['cfa_pattern']
    optional_metadata = ['cfa_layout', 'cfa_repeat_pattern_dim', 'cfa_plane_color', 'color_channels', 'cfa_samples_per_pixel',
                         'camera_neutral', 'as_shot_neutral']
    
    CFA_RGGB = 0
    CFA_BGGR = 1
    CFA_GRBG = 2
    CFA_GBRG = 3

    _pattern_to_id = {
        (0, 1, 1, 2): 0,  # RGGB: R=0, G=1, B=2
        (2, 1, 1, 0): 1,  # BGGR
        (1, 0, 2, 1): 2,  # GRBG
        (1, 2, 0, 1): 3,  # GBRG
    }
    
    _layout_to_id = {
        Layout.RGGB: 0,
        Layout.BGGR: 1,
        Layout.GRBG: 2,
        Layout.GBRG: 3,
    }
    
    _layout_map = {
        'rggb': Layout.RGGB,
        'bggr': Layout.BGGR,
        'grbg': Layout.GRBG,
        'gbrg': Layout.GBRG,
    }
    
    def __init__(self, trainable: bool = False, algorithm: Optional[str] = None, balance_mosaic: bool = True,
                 **kwargs):
        super().__init__(trainable, **kwargs)
        if algorithm is not None and algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown demosaic algorithm {algorithm!r}; supported: {', '.join(ALGORITHMS)}")
        self.algorithm = algorithm or "ahd"
        self._explicit = algorithm is not None
        self._warned = False
        self.balance_mosaic = bool(balance_mosaic)
        # Bilinear reads one pixel around on a 2x2 Bayer CFA; crops are planned through input_rect either way.
        self.receptive_field = AHD_MARGIN if self.algorithm == "ahd" else 1

    def _use_ahd(self, metadata: Metadata) -> bool:
        """AHD applies: selected, and the CFA is 2x2 Bayer. An explicit request on another CFA warns once."""
        if self.algorithm != "ahd":
            return False
        if self._get_general_cfa_spec(metadata) is None:
            return True
        if self._explicit and not self._warned:
            self._warned = True
            warn("demosaic", 'algorithm="ahd" supports 2x2 Bayer CFAs only; this image has another CFA',
                 "using the generic demosaic for it.", category=FallbackWarning, stacklevel=2)
        return False
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache ``_cfa_pattern_ids``: (N,) or (1,) int tensor of CFA pattern IDs (0-3)."""
        if '_cfa_pattern_ids' in metadata:
            return

        # The general demosaic needs no 2x2 pattern id (extracting one would reject the pattern).
        if self._get_general_cfa_spec(metadata) is not None:
            return

        N = image_shape[0]
        device = metadata.device
        is_uniform = metadata.is_uniform('cfa_pattern')
        extract_n = 1 if is_uniform else N
        cfa_ids = self._extract_cfa_ids(metadata, extract_n, device)
        metadata.add('_cfa_pattern_ids', cfa_ids, uniform=is_uniform)

    def crop_scale(self, metadata: Metadata) -> Tuple[int, int]:
        """(rows, cols) by which this batch's demosaic scales the image."""
        from ..kernels.general_demosaic import full_scale
        spec = self._get_general_cfa_spec(metadata)
        return full_scale(spec.layout) if spec is not None else (1, 1)

    def input_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        """The raw window that interpolates ``rect`` of the demosaiced image."""
        from ..kernels.general_demosaic import build_kernels
        H, W = ctx.stage2_hw or (ctx.full_height, ctx.full_width)   # after OpcodeList2's TrimBounds
        info = ctx.shared.get('demosaic')
        if info is None:
            spec = self._get_general_cfa_spec(metadata)
            mosaic = spec is not None or (not self._is_monochrome(metadata)
                                          and (ctx.planes == 1 or self._is_multisample_cfa(metadata)))
            info = ctx.shared['demosaic'] = (spec, build_kernels(spec) if spec is not None else None, mosaic)
        spec, kernels, mosaic = info
        if not mosaic:
            return rect
        if spec is None:
            return rect.expanded(AHD_MARGIN if self.algorithm == "ahd" else 1).clipped(H, W)

        sv, sh = ctx.scale
        top, left = rect.top // sv, rect.left // sh
        raw = Rect(top, left, (rect.bottom + sv - 1) // sv - top, (rect.right + sh - 1) // sh - left)
        pr, pc = kernels["base_rows"], kernels["base_cols"]
        if (sv, sh) == (1, 1):
            raw = raw.expanded(kernels["max_off"])
        else:
            # The staggered grid has no phase offset: start on a CFA period.
            raw = raw.expanded(pr, pc)
            raw = Rect(raw.top - raw.top % pr, raw.left - raw.left % pc,
                       raw.height + raw.top % pr, raw.width + raw.left % pc)
        # Block replication at the image edge needs one whole period.
        raw = Rect(raw.top, raw.left, max(raw.height, pr), max(raw.width, pc))
        return raw.clipped(H, W)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Demosaic a (N, 1, H, W) Bayer batch in [0, 1] to (N, 3, H, W) RGB.

        Already-demosaiced multi-plane input (LinearRaw DNGs) passes through unchanged.
        """
        batch_size = x.shape[0]
        device = x.device

        if x.shape[1] != 1:
            # Multi-plane stage-2 image; the DNG SDK splits on whether it is a CFA:
            #  - CFA with several samples per pixel (dual-pixel): the SDK takes the first plane and
            #    demosaics it as an ordinary CFA. The matching brightness compensation (Stage3Gain =
            #    2^BaselineExposure) is applied in the exposure stage, gated on the same
            #    detect_samples_per_pixel signal.
            #  - LinearRaw (PhotometricInterpretation 34892): already demosaiced, stage 2 is copied
            #    to stage 3.
            # A staggered / non-2x2 CFA stored with several samples per pixel takes plane 0 through
            # the general demosaic.
            spec = self._get_general_cfa_spec(metadata)
            if spec is not None:
                return self._demosaic_general(x[:, 0:1].contiguous(), spec, metadata)

            if self._is_multisample_cfa(metadata):
                x = x[:, 0:1].contiguous()  # grab plane 0; demosaic below
            else:
                return x

        if self._is_monochrome(metadata):
            # Single-plane non-CFA image (monochrome LinearRaw): the SDK copies stage 2 to stage 3.
            # CameraToXYZ then copies the gray plane into R, G and B.
            return x

        # Staggered layouts and repeats larger than 2x2 take the general kernel demosaic.
        use_ahd = self._use_ahd(metadata)
        spec = self._get_general_cfa_spec(metadata)
        if spec is not None:
            return self._demosaic_general(x, spec, metadata)
        if use_ahd:
            return self._ahd_forward(x, metadata)

        if '_cfa_pattern_ids' in metadata:
            cfa_ids = metadata.get('_cfa_pattern_ids')
            if cfa_ids.shape[0] == 1 and batch_size > 1:
                cfa_ids = cfa_ids.expand(batch_size)
        else:
            cfa_ids = self._extract_cfa_ids(metadata, batch_size, device)

        # A crop starting on an odd row or column reads the pattern from there.
        plans = crop_plans(metadata)
        if plans is not None:
            rows = torch.tensor([p.window.top & 1 for p in plans], device=device)
            cols = torch.tensor([p.window.left & 1 for p in plans], device=device)
            cfa_ids = _CFA_ID_SHIFTED_CPU.to(device)[cfa_ids, rows, cols]

        # Mixed-size batch: replace the collate zeros past each image's edge with its own edge, so
        # the border matches a solo render.
        x = self._extend_valid_edges(x, metadata)

        if not use_strips(x, metadata, self):
            result = self._demosaic_fully_vectorized(x, cfa_ids)
        else:
            result = self._demosaic_strips(x, cfa_ids)

        return result

    def _demosaic_strips(self, x: torch.Tensor, cfa_ids: torch.Tensor) -> torch.Tensor:
        """_demosaic_fully_vectorized in row strips on the strip workers.

        Each strip carries 2 neighbor rows per side, so only the image's own top and bottom rows
        see the edge padding. Strips start on an even row, so the CFA ids still hold.
        """
        N, _, H, W = x.shape
        rows = max(2, (STRIP_PIXELS // (N * W)) & ~1)
        if H <= rows or torch.get_num_threads() <= 1:
            return self._demosaic_fully_vectorized(x, cfa_ids)
        out = x.new_empty((N, 3, H, W))

        def one(span: Tuple[int, int]) -> None:
            start, stop = span
            top, bottom = max(0, start - 2), min(H, stop + 2)
            out[:, :, start:stop] = self._demosaic_fully_vectorized(
                x[:, :, top:bottom], cfa_ids)[:, :, start - top:stop - top]

        for_each_strip(one, strip_spans(H, rows))
        return out

    @staticmethod
    def _is_monochrome(metadata: Metadata) -> bool:
        """ColorChannels() == 1. 'cfa_pattern' cannot tell: a missing pattern is filled with the default (RGGB)."""
        try:
            channels = metadata.per_image('color_channels')
        except (KeyError, AttributeError):
            return False
        vals = []
        for c in channels:
            if isinstance(c, torch.Tensor):
                c = c.flatten()[0].item() if c.numel() else None
            vals.append(c)
        return bool(vals) and all(c is not None and int(c) == 1 for c in vals)

    @staticmethod
    def _is_multisample_cfa(metadata: Metadata) -> bool:
        """True for a CFA image with more than one sample per pixel (SDK DoMergeStage3).

        Reads ``cfa_samples_per_pixel`` (``derived.detect_samples_per_pixel``: WhiteLevel has one
        entry per plane, gated on a CFA; the same signal that sets ``_stage3_gain``). This covers
        two-plane CFAs with one black level per plane as well as dual-pixel. Without the
        field, falls back to an 8-entry black level. Assumes a uniform batch.
        """
        try:
            spp = metadata.per_image('cfa_samples_per_pixel')[0]
            if spp is not None:
                return float(spp.flatten()[0] if hasattr(spp, 'flatten') else spp) > 1
        except (KeyError, AttributeError, IndexError, TypeError):
            pass
        # Metadata without the field: a 2x2 black pattern stored for 2 samples.
        try:
            bl0 = metadata.per_image('black_level')[0]
        except (KeyError, AttributeError, IndexError):
            return False
        try:
            return len(bl0) == 8
        except TypeError:
            return False

    @staticmethod
    def cfa_group_ids(metadata: Metadata, n: int) -> List[int]:
        """Group id per image; one group is one demosaicable batch (Pipeline.forward partitions with it).

        Images with different kernels cannot share a batch, and staggered layouts change the
        output resolution.
        """
        sigs = [Demosaic._cfa_signature(metadata, i) for i in range(n)]
        order: List[tuple] = []
        for s in sigs:
            if s not in order:
                order.append(s)
        return [order.index(s) for s in sigs]

    @staticmethod
    def _cfa_signature(metadata: Metadata, i: int) -> tuple:
        """What image i's demosaic depends on, beyond the per-image Bayer phase.

        The general path applies one kernel set to the whole batch, so outside 3-color 2x2 Bayer
        the pattern must match too (two X-Trans bodies can share layout and 6x6 repeat but not pattern).
        """
        def g(key, default):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                return default
            if i >= len(vals) or vals[i] is None:
                return default
            v = vals[i]
            if hasattr(v, 'tolist'):
                v = v.tolist()
            try:
                return tuple(int(x) for x in v)
            except TypeError:
                return int(v)
        layout, dim = g('cfa_layout', 1), g('cfa_repeat_pattern_dim', (2, 2))
        if isinstance(layout, tuple):
            layout = layout[0] if len(layout) == 1 else 1
        colours = g('cfa_plane_color', (0, 1, 2))
        if layout == 1 and dim == (2, 2) and len(colours) <= 3:
            return (layout, dim)
        return (layout, dim, colours, g('cfa_pattern', ()))

    @staticmethod
    def _assert_uniform_cfa(metadata: Metadata) -> None:
        """Raise MixedCFABatchError if the batch mixes CFA layouts.

        Standard 2x2 Bayer and staggered / non-2x2 CFAs need different kernels, and staggered
        layouts change the output resolution, so they must be batched separately.
        """
        try:
            n = len(metadata.per_image('cfa_pattern'))
        except (KeyError, AttributeError):
            return
        if n <= 1:
            return
        sigs = [Demosaic._cfa_signature(metadata, i) for i in range(n)]
        if len(set(sigs)) > 1:
            raise MixedCFABatchError(
                "Batch mixes CFA layouts, which cannot be demosaiced together "
                f"(per-image CFA signatures = {sigs}). "
                "Staggered / non-2x2 CFAs need a different kernel and can "
                "change the output resolution, so they must be batched "
                "separately from standard 2x2 Bayer files."
            )

    def _get_general_cfa_spec(self, metadata: Metadata):
        """A CFASpec if the batch needs the general demosaic (CFALayout != 1 or a repeat other than 2x2), else None.

        Assumes one CFA across the batch; None keeps the 2x2 fast path.
        """
        from ..kernels.general_demosaic import CFASpec

        def _first(key, default=None):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                return default
            return vals[0] if vals and vals[0] is not None else default

        # Reads index 0 only, so a mixed batch would be demosaiced with the wrong pattern (and
        # possibly the wrong size): refuse it.
        self._assert_uniform_cfa(metadata)

        layout = _first('cfa_layout', 1)
        dim = _first('cfa_repeat_pattern_dim', (2, 2))
        try:
            layout = int(layout)
            dim = (int(dim[0]), int(dim[1]))
        except (TypeError, ValueError, IndexError):
            return None

        plane_colors = _first('cfa_plane_color', (0, 1, 2))
        plane_colors = tuple(int(x) for x in (plane_colors.tolist()
                             if hasattr(plane_colors, 'tolist') else plane_colors))

        # 3-color Bayer takes the fast path. A 2x2 four-color CFA (CMYG, RGBE) is demosaiced to 4 planes
        # by the SDK's InterpolateGeneric, which the general path reproduces.
        if layout == 1 and dim == (2, 2) and len(plane_colors) <= 3:
            return None

        pattern = _first('cfa_pattern')
        if pattern is None:
            return None
        pattern = tuple(int(x) for x in (pattern.tolist()
                        if hasattr(pattern, 'tolist') else pattern))
        return CFASpec(pattern=pattern, pattern_rows=dim[0], pattern_cols=dim[1],
                       layout=layout, plane_colors=plane_colors)

    def _demosaic_general(self, x: torch.Tensor, spec, metadata: Metadata) -> torch.Tensor:
        """General (staggered / non-2x2) demosaic for a batch sharing one CFA.

        Output is (N, P, H*sv, W*sh) with P = 3 or 4 color planes. Kernels are cached per CFASpec by
        build_kernels. Each image is demosaiced at its own extent, so a padded batch matches a solo
        render at its border.
        """
        from ..kernels.general_demosaic import (
            build_kernels, apply_general_demosaic, full_scale,
        )

        kernels = build_kernels(spec)
        sv, sh = full_scale(spec.layout)
        N, _, H, W = x.shape
        plans = crop_plans(metadata)
        extents = Geometry.of(metadata, N).input_extents(H, W)
        phases = ([(0, 0)] * N if plans is None
                  else [(p.window.top * sv, p.window.left * sh) for p in plans])
        if N == 1:
            h, w = extents[0]
            return apply_general_demosaic(x[0, 0, :h, :w], kernels, spec.layout, phases[0],
                                          self.clip_softness if self.leaky else 0.0, self.clip_grad, tail=self.soft_tail).unsqueeze(0)
        out = x.new_zeros((N, len(kernels["planes"]), H * sv, W * sh))
        for i, (h, w) in enumerate(extents):
            out[i, :, :h * sv, :w * sh] = apply_general_demosaic(x[i, 0, :h, :w], kernels, spec.layout, phases[i],
                                                                    self.clip_softness if self.leaky else 0.0, self.clip_grad, tail=self.soft_tail)
        return out

    def _extract_cfa_ids(
        self, 
        metadata: Metadata, 
        batch_size: int,
        device: torch.device
    ) -> torch.Tensor:
        """(N,) long tensor of CFA pattern IDs (0-3)."""
        try:
            patterns = metadata.per_image('cfa_pattern')
        except KeyError:
            raise ValueError("Required metadata 'cfa_pattern' not found")
        
        ids = []
        for i in range(batch_size):
            if i < len(patterns) and patterns[i] is not None:
                cfa_id = self._get_cfa_id(patterns[i])
                ids.append(cfa_id)
            else:
                raise ValueError(f"Missing cfa_pattern for image {i}")
        
        return torch.tensor(ids, device=device, dtype=torch.long)
    
    def _get_cfa_id(self, cfa_pattern) -> int:
        """ID (0=RGGB, 1=BGGR, 2=GRBG, 3=GBRG) of a pattern given as string, list, tuple or tensor."""
        if isinstance(cfa_pattern, str):
            pattern_str = cfa_pattern.lower()
            if pattern_str not in self._layout_map:
                raise ValueError(f"Unknown CFA pattern: {pattern_str}")
            return self._layout_to_id[self._layout_map[pattern_str]]
        
        elif isinstance(cfa_pattern, torch.Tensor):
            cfa_pattern = tuple(cfa_pattern.tolist())
        elif isinstance(cfa_pattern, (list, np.ndarray)):
            cfa_pattern = tuple(cfa_pattern)
        
        if cfa_pattern in self._pattern_to_id:
            return self._pattern_to_id[cfa_pattern]

        # Longer patterns are non-2x2 CFAs (2x4 / 4x2 repeats, X-Trans), which this Bayer demosaic
        # does not implement.
        if isinstance(cfa_pattern, tuple) and len(cfa_pattern) != 4:
            raise NotImplementedError(
                f"Unsupported non-2x2 CFA pattern with {len(cfa_pattern)} "
                f"elements {cfa_pattern}; only 2x2 Bayer demosaic is "
                f"implemented (missing capability)"
            )
        raise ValueError(f"Unknown CFA pattern: {cfa_pattern}")
    
    @staticmethod
    def _extend_valid_edges(x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Replicate each image's own edge into the batch padding, with period 2 to keep the CFA phase.

        In a mixed-size batch the pixels past a smaller image's edge are collate zeros, which
        ``_cfa_aware_pad`` (it only knows the tensor extent) would interpolate into the outermost
        line. Filling the first two padding rows/columns gives exactly what a solo render would see
        (the demosaic halo is 1 px). No-op, no copy, when nothing is padded.
        """
        N, _, H, W = x.shape
        return extend_edges(x, Geometry.of(metadata, N).input_extents(H, W))

    @staticmethod
    def _tensor_extents(metadata: Metadata, N: int, H: int, W: int) -> List[Tuple[int, int]]:
        """Per-image (h, w) of the real pixels in a tensor padded to (H, W)."""
        return Geometry.of(metadata, N).input_extents(H, W)

    def _cfa_aware_pad(self, bayer: torch.Tensor, pad_size: int = 2) -> torch.Tensor:
        """Edge padding that keeps the 2x2 Bayer phase, as in the DNG SDK.

        Top/bottom rows repeat the first/last 2 image rows by parity; left/right columns do the
        same with columns, so padding pixels have the right CFA color.

        Args:
            bayer: (N, H, W) in uint16 scale.
            pad_size: pixels added on each side.

        Returns:
            (N, H + 2*pad_size, W + 2*pad_size)
        """
        N, H, W = bayer.shape
        if H < 2 or W < 2:
            raise ValueError(f"demosaicing needs a mosaic of at least 2x2 pixels, got {H}x{W}")
        device = bayer.device
        dtype = bayer.dtype
        pH = H + 2 * pad_size
        pW = W + 2 * pad_size

        padded = torch.zeros((N, pH, pW), device=device, dtype=dtype)

        padded[:, pad_size:H + pad_size, pad_size:W + pad_size] = bayer

        for i in range(pad_size):
            src_row = (i - pad_size) % 2
            padded[:, i, pad_size:W + pad_size] = bayer[:, src_row, :]

        for i in range(pad_size):
            src_row = H - 2 + (i % 2)
            src_row = min(src_row, H - 1)
            padded[:, H + pad_size + i, pad_size:W + pad_size] = bayer[:, src_row, :]

        # Columns copy from the padded array, so the corners follow the padded rows.
        for j in range(pad_size):
            src_col = pad_size + ((j - pad_size) % 2)
            padded[:, :, j] = padded[:, :, src_col]

        for j in range(pad_size):
            src_col = W + pad_size - 2 + (j % 2)
            src_col = min(src_col, W + pad_size - 1)
            padded[:, :, W + pad_size + j] = padded[:, :, src_col]

        return padded

    def _demosaic_fully_vectorized(
        self,
        x: torch.Tensor,
        cfa_ids: torch.Tensor
    ) -> torch.Tensor:
        """Demosaic a (N, 1, H, W) batch in [0, 1] with per-image CFA ids (N,), emulating the SDK's integer arithmetic.

        Returns (N, 3, H, W) in [0, 1].
        """
        import gc

        N, _, H, W = x.shape
        device = x.device

        bayer = x[:, 0, :, :]  # (N, H, W)

        # uint16 grid, for exact integer arithmetic
        leaky = self.leaky
        if leaky:
            # Soft mode: continuation around the 16-bit snap, then the rounding with its identity gradient.
            # Codes past 0 / 65535 stay valid floats through the averages below.
            bayer_uint = leaky_round_clip(bayer, 0.0, 1.0, self.clip_softness, self.clip_grad, 65535.0, tail=self.soft_tail)
        else:
            bayer_uint = _ste_round(self._clip(bayer, 0.0, 1.0) * 65535.0)
        del bayer

        pad_size = 2
        bayer_padded = self._cfa_aware_pad(bayer_uint, pad_size)
        del bayer_uint

        # Neighbors in uint16 scale; the center sits at offset pad_size
        p = pad_size
        center = bayer_padded[:, p:p+H, p:p+W]
        north  = bayer_padded[:, p-1:p-1+H, p:p+W]
        south  = bayer_padded[:, p+1:p+1+H, p:p+W]
        west   = bayer_padded[:, p:p+H, p-1:p-1+W]
        east   = bayer_padded[:, p:p+H, p+1:p+1+W]
        nw     = bayer_padded[:, p-1:p-1+H, p-1:p-1+W]
        ne     = bayer_padded[:, p-1:p-1+H, p+1:p+1+W]
        sw     = bayer_padded[:, p+1:p+1+H, p-1:p-1+W]
        se     = bayer_padded[:, p+1:p+1+H, p+1:p+1+W]
        del bayer_padded

        # result = min(65535, (128 + sum(weight * pixel)) >> 8); weight 64 for 4 neighbors, 128 for 2.
        if leaky:
            # No clip at 0 / 65535 here: it never binds in range, and the continuation values must stay valid floats.
            avg = lambda t: t + (torch.floor(t) - t).detach()
            avg_4_cardinal = avg((128.0 + 64.0 * (north + south + east + west)) / 256.0)
            avg_2_ns = avg((128.0 + 128.0 * (north + south)) / 256.0)
            avg_2_ew = avg((128.0 + 128.0 * (east + west)) / 256.0)
            del north, south, east, west
            avg_4_corner = avg((128.0 + 64.0 * (nw + ne + sw + se)) / 256.0)
            del nw, ne, sw, se
        else:
            avg_4_cardinal = _ste_floor_clamp(
                (128.0 + 64.0 * (north + south + east + west)) / 256.0, 0.0, 65535.0)

            avg_2_ns = _ste_floor_clamp(
                (128.0 + 128.0 * (north + south)) / 256.0, 0.0, 65535.0)

            avg_2_ew = _ste_floor_clamp(
                (128.0 + 128.0 * (east + west)) / 256.0, 0.0, 65535.0)

            del north, south, east, west

            avg_4_corner = _ste_floor_clamp(
                (128.0 + 64.0 * (nw + ne + sw + se)) / 256.0, 0.0, 65535.0)
            del nw, ne, sw, se

        # 0=R, 1=G on a red row, 2=G on a blue row, 3=B
        roles = _position_roles(cfa_ids, H, W, device)
        r_pos = roles == 0
        g_r_row = roles == 1
        g_b_row = roles == 2
        b_pos = roles == 3
        g_pos = g_r_row | g_b_row
        del roles

        r_channel = torch.where(r_pos, center,
                   torch.where(g_r_row, avg_2_ew,
                   torch.where(g_b_row, avg_2_ns, avg_4_corner)))

        g_channel = torch.where(g_pos, center, avg_4_cardinal)

        b_channel = torch.where(b_pos, center,
                   torch.where(g_b_row, avg_2_ew,
                   torch.where(g_r_row, avg_2_ns, avg_4_corner)))

        del center, r_pos, b_pos, g_r_row, g_b_row, g_pos
        del avg_4_cardinal, avg_4_corner, avg_2_ns, avg_2_ew

        # back to [0, 1]
        r_channel = r_channel / 65535.0
        g_channel = g_channel / 65535.0
        b_channel = b_channel / 65535.0

        # Output limit to [0, 1]: the clip of the mode (zero gradient where it binds in exact_hard).
        if leaky:
            # Soft mode: continuation past 1 (keeps eps * excess).
            r_channel = leaky_clip(r_channel, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
            g_channel = leaky_clip(g_channel, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
            b_channel = leaky_clip(b_channel, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
        else:
            r_channel = self._clip(r_channel, 0.0, 1.0)
            g_channel = self._clip(g_channel, 0.0, 1.0)
            b_channel = self._clip(b_channel, 0.0, 1.0)

        rgb = torch.stack([r_channel, g_channel, b_channel], dim=1)
        del r_channel, g_channel, b_channel
        return rgb
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Dict[str, Any]
    ) -> torch.Tensor:
        """Demosaic one Bayer image, as a call of this stage does (so with this stage's algorithm and mode).

        Args:
            image: (H, W), (1, H, W), (H, W, 1) or (1, 1, H, W) tensor, or an (H, W) array, in [0, 1].
            metadata: dict with 'cfa_pattern' (string or list).

        Returns:
            (3, H, W) RGB in [0, 1].
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()
        
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            if image.shape[0] == 1:
                image = image.unsqueeze(0)
            else:
                image = image.permute(2, 0, 1).unsqueeze(0)
        
        if 'cfa_pattern' not in metadata:
            raise ValueError("CFA pattern not found in metadata")

        return self(image, metadata).squeeze(0)  # (3, H, W)
    
    def extra_repr(self) -> str:
        return f'algorithm={self.algorithm!r}'


def create_demosaic_module(trainable: bool = False) -> Demosaic:
    """Factory function to create a Demosaic module."""
    return Demosaic(trainable=trainable)