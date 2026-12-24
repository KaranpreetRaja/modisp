"""The DNG warp opcodes, as the DNG specification describes them:

- WarpRectilinear (ID 1): radial r' = r * (kr0 + kr1*r^2 + kr2*r^4 + kr3*r^6) plus tangential terms kt0, kt1;
- WarpRectilinear2 (ID 14): radial polynomial of 15 terms in r, optionally its reciprocal, with r
  limited to a valid radius range per plane, plus the same tangential terms;
- WarpFisheye (ID 2): r' = (k0 t + k1 t^3 + k2 t^5 + k3 t^7) with t = atan(r).

One coefficient set for all planes or one per plane. Several warps in one list apply in order,
each stored back to the uint16 stage image. WarpRectilinear / WarpFisheye directly after an
optional WarpRectilinear2 are skipped by the opcode-list parent (spec p121).

The DNG SDK applies a warp in whichever list holds it, so this module also runs in OpcodeList1 and
2: the image is then the stage-1 raw page or the stage-2 mosaic (1 or 2 planes, each warped with its
own coefficient set, CFA colors mixed as in the SDK). Its bounds set the optical center and the
PixelAspectRatio is the pre-demosaic one.

Resampling is bicubic with precomputed 2D weight tables (32 subsample positions), as in the DNG SDK.
Input and output: (N, C, H, W) float32 in [0, 1].
"""

import functools
import os

import torch
import numpy as np
from typing import Tuple, Optional, Dict, Any, List

from ....core.base import Stage
from ...kernels.differentiable_ops import bounded
from ....runtime import STRIP_PIXELS, for_each_strip, graph_needed, optimize_runtime, strip_spans, use_strips
from ....crops.geometry import Geometry
from ....crops.planner import Rect, crop_plans
from ....metadata.batch import Metadata
from .base import (float_stages, list_extents, list_opcodes, load_uint16, stage3_scales,
                                                 store_uint16)


_SUBSAMPLE_BITS = 5
_SUBSAMPLE_COUNT = 1 << _SUBSAMPLE_BITS  # 32


def _f64_device(device: torch.device) -> torch.device:
    """Device for the float64 position math.

    Positions are quantized to 1/32 subsample bins and float32 rounding can push one across a bin
    boundary (isolated wrong pixels at high-contrast edges), so they stay float64. MPS has no
    float64, so there it runs on the CPU (see ``_forward``); other backends use the image's device.
    """
    return torch.device('cpu') if torch.device(device).type == 'mps' else torch.device(device)
_KERNEL_RADIUS = 2
_KERNEL_WIDTH = _KERNEL_RADIUS * 2  # 4
_KERNEL_SIZE = _KERNEL_WIDTH * _KERNEL_WIDTH  # 16

# Maximum tile size of the DNG SDK's warp filter. The tile layout changes the output (see
# _sdk_tile_bounds), so it is reproduced.
_SDK_MAX_TILE = 256


def _sdk_tile_size(extent: int) -> int:
    """Tile size along one axis: the extent is split into ceil(extent / 256) tiles of (nearly) equal
    size."""
    count = max(1, (extent + _SDK_MAX_TILE - 1) // _SDK_MAX_TILE)
    return (extent + count - 1) // count


def _bicubic_kernel(x: float) -> float:
    """Bicubic kernel (Keys cubic, A=-0.75), in the DNG SDK's Horner form; the expanded form
    rounds differently and perturbs the resample weights."""
    A = -0.75
    x = abs(x)
    if x >= 2.0:
        return 0.0
    elif x >= 1.0:
        return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    else:
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0


def _create_weight_table() -> np.ndarray:
    """2D bicubic weight table, (32, 32, 16) float32, built tap by tap as the DNG SDK does."""
    SC = _SUBSAMPLE_COUNT
    W = _KERNEL_WIDTH
    R = _KERNEL_RADIUS
    WS = _KERNEL_SIZE

    table = np.zeros((SC, SC, WS), dtype=np.float32)

    for y_sub in range(SC):
        y_fract = np.float64(y_sub) / np.float64(SC)
        for x_sub in range(SC):
            x_fract = np.float64(x_sub) / np.float64(SC)

            total = np.float64(0.0)
            weights = []

            for i in range(W):
                y_pos = np.float64(i - R + 1) - y_fract
                for j in range(W):
                    x_pos = np.float64(j - R + 1) - x_fract
                    # The SDK casts each 1D kernel value to real32 before multiplying in real32;
                    # a float64 product rounds differently.
                    ky = np.float32(_bicubic_kernel(float(y_pos)))
                    kx = np.float32(_bicubic_kernel(float(x_pos)))
                    w32 = np.float32(ky * kx)
                    weights.append(w32)
                    total += np.float64(w32)      # sum accumulated in real64

            if total != 0.0:
                # SDK: s32 = (real32)(1.0 / t32); w32[i] *= s32, in float32.
                scale_f32 = np.float32(np.float64(1.0) / total)
                for k in range(WS):
                    table[y_sub, x_sub, k] = weights[k] * scale_f32
            else:
                for k in range(WS):
                    table[y_sub, x_sub, k] = weights[k]

    return table


def _create_weight_table_vec() -> np.ndarray:
    """_create_weight_table as array ops: the same IEEE operations in the same order (float64
    kernel, float32 casts and product, float64 sum over the 16 taps in order, float32 scale), so
    the result is bit-identical."""
    SC, W, R = _SUBSAMPLE_COUNT, _KERNEL_WIDTH, _KERNEL_RADIUS
    A = -0.75

    def kernel(x):
        x = np.abs(x)
        far = ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
        near = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        return np.where(x >= 2.0, 0.0, np.where(x >= 1.0, far, near))

    fract = np.arange(SC, dtype=np.float64) / np.float64(SC)
    taps = np.arange(W, dtype=np.float64) - R + 1
    k32 = kernel(taps[None, :] - fract[:, None]).astype(np.float32)  # (SC, W)
    # w[ys, xs, i, j] = float32(ky[ys, i] * kx[xs, j]), tap k = i * W + j
    w = (k32[:, None, :, None] * k32[None, :, None, :]).reshape(SC, SC, W * W)
    total = np.zeros((SC, SC), dtype=np.float64)
    for k in range(W * W):
        total += w[:, :, k].astype(np.float64)
    nz = total != 0.0
    with np.errstate(divide="ignore"):
        scale = (np.float64(1.0) / np.where(nz, total, 1.0)).astype(np.float32)
    scaled = w * scale[:, :, None]
    return np.where(nz[:, :, None], scaled, w).astype(np.float32)


@functools.lru_cache(maxsize=2)
def _weight_table_cached(fast: bool) -> np.ndarray:
    return _create_weight_table_vec() if fast else _create_weight_table()


def resample_full() -> bool:
    """Resample the whole tap grid, padding included, instead of each image's true extent (MODISP_WARP_FULL=1 or the global switch off)."""
    return os.environ.get('MODISP_WARP_FULL') == '1' or not optimize_runtime()


def source_bound_enabled() -> bool:
    """Plan crops with the cached conservative source bound; off with MODISP_WARP_EXACT=1 or the global switch off (exact box)."""
    return os.environ.get('MODISP_WARP_EXACT') != '1' and optimize_runtime()


def vectorised_weight_table() -> bool:
    """Whether the bicubic table is built vectorized (scalar version with the global switch off)."""
    return optimize_runtime()


def _weight_table() -> np.ndarray:
    """The bicubic table, computed once per process."""
    return _weight_table_cached(vectorised_weight_table())


class WarpRectilinear(Stage):
    """WarpRectilinear / WarpRectilinear2 / WarpFisheye lens distortion correction.

    Bicubic resampling with precomputed weight tables (not grid_sample). Images without a warp are
    skipped; batches of different sizes (padded to the max) are supported.
    """

    OPCODE_IDS = (1, 2, 14)

    required_metadata = []
    optional_metadata = ['opcode_lists', 'pixel_aspect_ratio', 'original_height', 'original_width']
    # Original sizes give the warp and the in-bounds mask of images padded in a batch.

    # list_tag selects the opcode list this instance reads; None means OpcodeList3.
    DEFAULT_LIST_TAG = 51022

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag
        weight_table = _weight_table()
        # Only OpcodeList3's copy is saved, so OpcodeList1/2 instances add no state_dict keys.
        self.register_buffer('weight_table', torch.from_numpy(weight_table.copy()),
                             persistent=list_tag in (None, self.DEFAULT_LIST_TAG))


    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache ``_warp_params`` (from _warp_param_dict) and, when any image warps, ``_warp_taps`` ({'hw', 'base', 'bin'} from _build_taps).

        Only when no image has more than one warp in the list; otherwise each warp's are built in the forward pass.
        """
        if '_warp_params' in metadata:
            return

        N = image_shape[0]
        H_padded, W_padded = image_shape[2], image_shape[3]
        if max((len(w) for w in self._warp_opcodes(metadata, N)), default=0) > 1:
            return
        wp = self._warp_param_dict(metadata, N, H_padded, W_padded, metadata.device)
        is_uniform = metadata.is_uniform('opcode_lists') if 'opcode_lists' in metadata else True
        metadata.add('_warp_params', wp, uniform=is_uniform)
        # A staggered CFA's stage-3 image is larger than ``image_shape``: its taps are built in the forward pass.
        staggered = any(s != (1, 1) for s in stage3_scales(metadata, N))
        if wp['has_warp'].any() and not staggered:
            metadata.add('_warp_taps', self._build_taps(wp, N, H_padded, W_padded, wp['has_warp'].device,
                                                        crop_plans(metadata)), uniform=is_uniform)


    # Warp opcodes this module applies: WarpRectilinear, WarpFisheye, WarpRectilinear2.
    WARP_IDS = (1, 2, 14)

    def _warp_opcodes(self, metadata: Metadata, N: int) -> List[List]:
        """Per image, the warp opcodes of this list that are not no-ops, in file order."""
        tag = self.list_tag if self.list_tag is not None else self.DEFAULT_LIST_TAG
        per_image = list_opcodes(metadata, N, tag, self.WARP_IDS)
        return [[o for o in ops if self._opcode_params(o) is not None] for ops in per_image]

    def _warp_param_dict(self, metadata: Metadata, N: int, H_padded: int, W_padded: int,
                         device: torch.device, pass_index: int = 0) -> Dict[str, torch.Tensor]:
        """Parameters of each image's ``pass_index``-th warp (see _extract_warp_params_batch)."""
        return self._extract_warp_params_batch(metadata, N, H_padded, W_padded, device, pass_index)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        N = x.shape[0]
        passes = max((len(w) for w in self._warp_opcodes(metadata, N)), default=0)
        # Each warp's output is stored back into the uint16 stage image before the next reads it.
        # For crops the list parent hands over one warp at a time, with the tensor's rectangles
        # before and after it (``crop_warp_rects``). Cached parameters are OpcodeList3's.
        cached = passes == 1 and self.list_tag in (None, self.DEFAULT_LIST_TAG)
        for k in range(passes):
            x = self._forward_pass(x, metadata, k, cached=cached)
        return x

    def _forward_pass(self, x: torch.Tensor, metadata: Metadata, pass_index: int,
                      cached: bool) -> torch.Tensor:
        """Apply each image's ``pass_index``-th warp opcode."""
        N, C, H_padded, W_padded = x.shape
        device = x.device

        wp = (metadata.get('_warp_params') if cached and '_warp_params' in metadata
              else self._warp_param_dict(metadata, N, H_padded, W_padded, device, pass_index))
        has_warp = wp['has_warp']
        plans = crop_plans(metadata)
        if plans is not None:
            has_warp = has_warp & torch.tensor([p.placed for p in plans], device=has_warp.device)

        if not has_warp.any():
            return x

        # MPS has no float64 (see _f64_device): run the whole opcode on the CPU and copy back.
        # Autograd passes through the copies.
        if device.type == 'mps':
            warped_cpu = self._forward_pass(x.to('cpu'), metadata, pass_index, cached)
            return warped_cpu.to(device)

        # Top-left tap index and subsample bin, with the SDK's tile clip folded in. Depends only on
        # metadata and shape, so preprocess_metadata caches it.
        taps = metadata.get('_warp_taps') if cached and '_warp_taps' in metadata else None
        rects = getattr(metadata, 'crop_warp_rects', None) if plans is not None else None
        if taps is None or taps['hw'] != (H_padded, W_padded) or rects is not None:
            taps = self._build_taps(wp, N, H_padded, W_padded, device, plans, rects, channels=C)
        base, binidx = taps['base'], taps['bin']
        if not graph_needed(x, metadata, self) and plans is None:
            # Not needed after this; a later pass rebuilds them.
            metadata.tensors.pop('_warp_taps', None)

        # Input as the SDK reads uint16 stage values into its float buffer (float stages as is).
        floats = float_stages(metadata, N)
        x_f = x.float()
        if not any(floats):
            x_f = load_uint16(x_f)
        # OpcodeList1 on an 8-bit raw: the SDK's stage-1 image is 8-bit, the warp reads
        # v * (1/255) and stores (uint8) (y * 255 + 0.5).
        eight = None
        if self.list_tag == 51008 and 'stage1_8bit' in metadata:
            eight = torch.tensor([bool(v) for v in metadata.per_image('stage1_8bit')], device=x_f.device)
            eight = eight.view(N, 1, 1, 1) if eight.any() else None
        if eight is not None:
            exact = torch.round(x_f.detach() * 65535.0) * torch.tensor(1.0 / 255.0, dtype=torch.float32)
            x_f = torch.where(eight, x_f * 257.0 + (exact - x_f * 257.0).detach(), x_f)
        # Only warped images are resampled, over their true extent (a crop's destination
        # rectangle); the others come back as zeros and the caller replaces them.
        extents = self._resample_extents(has_warp, wp, plans, rects, base.shape[-2:])
        if base.shape[1] == 1:
            # One coordinate map shared by all planes.
            warped = self._dng_resample(x_f, base, binidx, extents)
        else:
            # Per-plane warp (lateral chromatic aberration).
            warped = torch.cat([
                self._dng_resample(x_f[:, c:c + 1], base[:, c:c + 1], binidx[:, c:c + 1], extents)
                for c in range(base.shape[1])
            ], dim=1)

        if wp['kr'].requires_grad or wp['kt0'].requires_grad:
            s = self._position_surrogate(x_f, wp, plans, rects, warped.shape[-2], warped.shape[-1])
            warped = warped + (s - s.detach())

        if eight is not None:
            q = torch.floor(torch.clamp(warped.detach(), 0.0, 1.0) * 255.0 + 0.5) / 65535.0
            warped = torch.where(eight, warped / 257.0 + (q - warped / 257.0).detach(), warped)

        warped = warped.to(x.dtype)
        if not any(floats):
            # The SDK stores the result in the uint16 stage image (y * 65535 + 0.5, truncated):
            # round to that grid (identity backward) for bit parity.
            warped = store_uint16(warped, True, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)

        if plans is not None:
            result = self._blend_crops(x, warped, has_warp, plans, rects)
        else:
            # Warp only the pixels inside each image's original bounds.
            rows = torch.arange(H_padded, device=device).view(1, 1, H_padded, 1)
            cols = torch.arange(W_padded, device=device).view(1, 1, 1, W_padded)
            in_bounds = (rows < wp['orig_heights'].view(N, 1, 1, 1)) & (cols < wp['orig_widths'].view(N, 1, 1, 1))
            apply_warp_mask = has_warp.view(N, 1, 1, 1) & in_bounds

            result = warped if apply_warp_mask.all() else torch.where(apply_warp_mask, warped, x)

        return result

    @staticmethod
    def _crop_rects(plans, rects, n: int) -> Tuple[Rect, Rect]:
        """(source, destination) rectangle of crop n: the parent's, else OpcodeList3's single warp."""
        if rects is not None:
            return rects[0][n], rects[1][n]
        return plans[n].stage3_input, plans[n].stage3

    @staticmethod
    def _blend_crops(x: torch.Tensor, warped: torch.Tensor, has_warp: torch.Tensor, plans,
                     rects=None) -> torch.Tensor:
        """Images without a warp in a batch of crops: their own pixels at the warp's output size."""
        if has_warp.all():
            return warped
        keep = []
        for i, p in enumerate(plans):
            if has_warp[i]:
                keep.append(warped[i])
                continue
            src, dst = WarpRectilinear._crop_rects(plans, rects, i)
            image = warped[i].new_zeros(warped[i].shape)
            t, l = dst.top - src.top, dst.left - src.left
            image[:, :dst.height, :dst.width] = x[i, :, t:t + dst.height, l:l + dst.width]
            keep.append(image)
        return torch.stack(keep)

    @staticmethod
    def _resample_extents(has_warp: torch.Tensor, wp: Dict[str, torch.Tensor], plans, rects,
                          grid_hw) -> Optional[List[Optional[Tuple[int, int]]]]:
        """Per image, the (h, w) rectangle of the tap grid that is resampled, None to skip the image.

        Images without a warp are skipped. The rest are cut to their true extent (orig height/width;
        a crop's destination rectangle), so the padding is not gathered. MODISP_WARP_FULL=1 resamples the full grid.
        """
        if resample_full():
            return None
        H, W = grid_hw
        out: List[Optional[Tuple[int, int]]] = []
        for n, flag in enumerate(has_warp.tolist()):
            if not flag:
                out.append(None)
            elif plans is not None:
                d = WarpRectilinear._crop_rects(plans, rects, n)[1]
                out.append((min(d.height, H), min(d.width, W)))
            else:
                out.append((min(int(wp['orig_heights'][n].item()), H), min(int(wp['orig_widths'][n].item()), W)))
        return out

    def _dng_resample(
        self,
        image: torch.Tensor,
        base: torch.Tensor,
        binidx: torch.Tensor,
        extents: Optional[List[Optional[Tuple[int, int]]]] = None,
    ) -> torch.Tensor:
        """2D bicubic resampling from precomputed taps (see _build_taps).

        Args:
            image: (N, C, H, W) float32
            base: (N, P, H, W) int64 linear index of each pixel's top-left kernel tap in the padded
                image; P == 1 shares one map across the C channels, P == C is a per-plane warp
            binidx: (N, P, H, W) int16 subsample bin, v_bin * 32 + h_bin. A crop's destination
                (H, W) can be smaller than the image.
        Returns:
            (N, C, H, W) float32
        """
        N, C, _, W = image.shape
        P, H, W_out = base.shape[1:]
        KW = _KERNEL_WIDTH

        image_flat = image.reshape(N, C, -1)
        base_flat = base.reshape(N, P, -1)
        bin_flat = binidx.reshape(N, P, -1).int()

        # The table follows the image: _forward runs this on the CPU when the module is on MPS.
        # One contiguous (1024,) weight row per tap, indexed by the bin.
        weight_table = self.weight_table
        if weight_table.device != image.device:
            weight_table = weight_table.to(image.device)
        tap_weights = weight_table.reshape(-1, _KERNEL_SIZE).t().contiguous()  # (16, 1024)

        # Accumulate from zeros, adding w_k * p_k in tap order. One plain tensor per plane: adding
        # into views of one tensor makes the backward copy the whole batch for every tap.
        if torch.compiler.is_compiling():
            # Inductor fuses gathers into one loop but not this loop of lookups.
            result = image.new_zeros(N, C, H * W_out)
            for k in range(_KERNEL_SIZE):
                i, j = divmod(k, KW)
                linear = base_flat + (i * W + j)
                if P == 1:
                    linear = linear.expand(-1, C, -1)
                result = result + tap_weights[k][bin_flat] * image_flat.gather(2, linear)
            return (self._opcode_clip(result, 0.0, 1.0) if (self.soft or not self.clip_grad) else bounded(result, 0.0, 1.0)).view(N, C, H, W_out)

        # extents[n] = (h, w): resample only that top-left part of image n's grid (None: skip, zeros).
        if extents is None:
            extents = [(H, W_out)] * N
        planes = [[image.new_zeros(extents[n][0] * extents[n][1] if extents[n] else 0) for _ in range(C)]
                  for n in range(N)]
        cut = {}
        for n in range(N):
            if extents[n] is None:
                continue
            h, w = extents[n]
            for p in range(P):
                if (h, w) == (H, W_out):
                    cut[n, p] = (base_flat[n, p], bin_flat[n, p])
                else:
                    cut[n, p] = (base[n, p, :h, :w].reshape(-1), binidx[n, p, :h, :w].reshape(-1).int())

        def accumulate(n: int, p: int, start: Optional[int] = None, stop: Optional[int] = None) -> None:
            channels = range(C) if P == 1 else (p,)
            index, bins = cut[n, p][0][start:stop], cut[n, p][1][start:stop]
            # A whole plane is added to directly (a view makes the backward copy it per tap).
            targets = {c: planes[n][c] if start is None else planes[n][c][start:stop] for c in channels}
            # A strip's 16 tap weights in one lookup (a whole plane's would be 16 planes);
            # index_select takes the int32 bins as they are, indexing would widen them to int64.
            weights = torch.index_select(tap_weights, 1, bins) if start is not None else None
            for k in range(_KERNEL_SIZE):
                i, j = divmod(k, KW)
                # The tile clip in _taps_for_rows keeps every tap inside the image
                # (hMax = r - 5 <= W - 5), so no per-tap clip. A shifted view keeps one index for
                # all 16 taps, and a 1-D lookup is multithreaded where gather along the long dim is not.
                w_k = weights[k] if weights is not None else torch.index_select(tap_weights[k], 0, bins)
                for c in channels:
                    targets[c].add_(w_k * image_flat[n, c, i * W + j:][index])

        jobs = [(n, p) for n in range(N) if extents[n] is not None for p in range(P)]
        if not use_strips(image, None, self):
            for job in jobs:
                accumulate(*job)
        else:
            # Output rows are independent.
            for_each_strip(lambda job: accumulate(*job),
                           [job + span for job in jobs
                            for span in strip_spans(extents[job[0]][0] * extents[job[0]][1], STRIP_PIXELS)])

        # Pin to [0, 1]; pad back to the grid with zeros.
        def canvas(n: int) -> torch.Tensor:
            if extents[n] is None:
                return image.new_zeros(C, H, W_out)
            h, w = extents[n]
            part = torch.stack(planes[n]).view(C, h, w)
            return part if (h, w) == (H, W_out) else torch.nn.functional.pad(part, (0, W_out - w, 0, H - h))

        stacked = torch.stack([canvas(n) for n in range(N)])
        return self._opcode_clip(stacked, 0.0, 1.0) if (self.soft or not self.clip_grad) else bounded(stacked, 0.0, 1.0)

    def _build_taps(self, wp: Dict[str, torch.Tensor], N: int, H_padded: int, W_padded: int,
                    device: torch.device, plans=None, rects=None, channels: int = 3) -> Dict[str, Any]:
        """Top-left tap index and subsample bin of every destination pixel.

        Returns {'hw': (H_padded, W_padded), 'base': (N, P, H, W) int64, 'bin': (N, P, H, W) int16}.
        base is v * W_padded + h of the kernel's top-left tap, 0 outside each image's real extent
        (masked by the caller); bin is v_bin * 32 + h_bin. P is 1 when all planes share one
        coefficient set, else 3 (lateral chromatic aberration).

        With crops the grid is each plan's stage-3 rectangle and base is relative to the demosaiced
        window of width W_padded (or to the ``rects`` the list parent chose).
        ``channels``: the image's plane count; the SDK warps only the image's planes.
        """
        planes = self._plane_coefficients(wp, channels)
        if plans is not None:
            return self._build_crop_taps(planes, wp, plans, H_padded, W_padded, device, rects)
        P = planes['kr'].shape[1]
        base = torch.zeros((N, P, H_padded, W_padded), dtype=torch.long, device=device)
        binidx = torch.zeros((N, P, H_padded, W_padded), dtype=torch.int16, device=device)
        for n in range(N):
            if not wp['has_warp'][n]:
                continue
            geo = self._image_geometry(planes, n)
            windows = self._sdk_tile_bounds(geo)

            def fill(tile):
                r0, r1, v = tile
                int_v, int_h, k = self._taps_for_rows(geo, windows, v, r0, r1, 0, geo['W'])
                base[n, :, r0:r1, :geo['W']] = int_v * W_padded + int_h
                binidx[n, :, r0:r1, :geo['W']] = k

            # SDK tile rows cut into strips: the math is per pixel, and smaller pieces keep the
            # float64 temporaries small.
            rows = max(1, STRIP_PIXELS // geo['W']) if optimize_runtime() else geo['H']
            for_each_strip(fill, [(a, min(a + rows, r1), v) for r0, r1, v in self._tile_rows(windows, 0, geo['H'])
                                  for a in range(r0, r1, rows)])
        return {'hw': (H_padded, W_padded), 'base': base, 'bin': binidx}

    def _crop_taps(self, planes: Dict[str, torch.Tensor], n: int, rect: Rect,
                   cache: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(int_v, int_h, bin), (P, H, W) of destination ``rect``, in image coordinates."""
        key = tuple(v for k in sorted(planes) for v in planes[k][n].reshape(-1).tolist())
        geo, windows = cache.get(key, (None, None))
        if geo is None:
            geo = self._image_geometry(planes, n)
            windows = self._sdk_tile_bounds(geo)
            cache[key] = (geo, windows)
        parts = [self._taps_for_rows(geo, windows, v, r0, r1, rect.left, rect.right)
                 for r0, r1, v in self._tile_rows(windows, rect.top, rect.bottom)]
        return tuple(torch.cat(t, dim=1) if len(parts) > 1 else t[0] for t in zip(*parts))

    def _build_crop_taps(self, planes, wp, plans, H_in: int, W_in: int, device, rects=None) -> Dict[str, Any]:
        N = len(plans)
        P = planes['kr'].shape[1]
        dst = [self._crop_rects(plans, rects, n)[1] for n in range(N)]
        H = max(d.height for d in dst)
        W = max(d.width for d in dst)
        base = torch.zeros((N, P, H, W), dtype=torch.long, device=device)
        binidx = torch.zeros((N, P, H, W), dtype=torch.int16, device=device)
        cache: Dict = {}
        for n, p in enumerate(plans):
            if not (p.placed and wp['has_warp'][n]):
                continue
            w, d = self._crop_rects(plans, rects, n)
            int_v, int_h, k = self._crop_taps(planes, n, d, cache)
            # A window with no margin clips to its own edge.
            int_v = torch.clamp(int_v - w.top, 0, max(0, w.height - _KERNEL_WIDTH))
            int_h = torch.clamp(int_h - w.left, 0, max(0, w.width - _KERNEL_WIDTH))
            base[n, :, :d.height, :d.width] = int_v * W_in + int_h
            binidx[n, :, :d.height, :d.width] = k
        return {'hw': (H_in, W_in), 'base': base, 'bin': binidx}

    def input_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        """Bounding box of the kernels that produce ``rect`` (OpcodeList3's single warp)."""
        shared = ctx.shared.setdefault('warp', {})
        if 'wp' not in shared:
            n = metadata.batch_size
            shared['wp'] = self._warp_param_dict(metadata, n, ctx.full_height, ctx.full_width,
                                                 torch.device('cpu'))
            shared['planes'] = self._plane_coefficients(shared['wp'])
            shared['cache'] = {}
        if not shared['wp']['has_warp'][i]:
            return rect
        return self._source_box(shared['planes'], i, rect, shared['cache'])

    def source_rect(self, rect: Rect, metadata: Metadata, i: int, channels: int,
                    cache: Dict) -> Rect:
        """Bounding box of the kernels that produce ``rect`` of image ``i``, for the one warp in ``metadata``.

        ``metadata`` is a list parent's view with one warp per image and the images' current sizes
        (the geometry record's ``running``). ``cache`` is shared within one planning pass.
        """
        n = metadata.batch_size
        hw = tuple(Geometry.of(metadata, n).running[i])
        wp = self._warp_param_dict(metadata, n, hw[0], hw[1], torch.device('cpu'))
        if not wp['has_warp'][i]:
            return rect
        return self._source_box(self._plane_coefficients(wp, channels), i, rect, cache)

    def _source_box(self, planes, i: int, rect: Rect, cache: Dict) -> Rect:
        """Box of the source pixels the kernels of ``rect`` read: a conservative bound (see _source_bound).

        It contains the exact box (_source_box_exact) and over-reads a few pixels. MODISP_WARP_EXACT=1
        (or MODISP_OPTIMIZE_RUNTIME=0) uses the exact box, which evaluates every tap of the rectangle.
        """
        if source_bound_enabled():
            box = self._source_bound(planes, i, rect, cache)
            if box is not None:
                return box
        return self._source_box_exact(planes, i, rect, cache)

    def _source_box_exact(self, planes, i: int, rect: Rect, cache: Dict) -> Rect:
        int_v, int_h, _ = self._crop_taps(planes, i, rect, cache)
        t, l = int(int_v.min()), int(int_h.min())
        return Rect(t, l, int(int_v.max()) + _KERNEL_WIDTH - t, int(int_h.max()) + _KERNEL_WIDTH - l)

    # Lattice spacing (pixels) and size cap of _source_bound's displacement samples.
    _BOUND_STEP = 16
    _bound_cache: Dict = {}
    _BOUND_MAX_POINTS = 65

    @staticmethod
    def _bound_coefficients(planes: Dict[str, torch.Tensor], i: int, geo: Dict[str, Any]) -> Dict[str, Any]:
        """Image ``i``'s warp as plain numbers for _displacement_gradient."""
        g = lambda k: planes[k][i].detach().reshape(-1).cpu().numpy()
        kr = planes['kr'][i].detach().cpu().numpy()                      # (P, 15)
        psv = float(geo['pixel_scale_v'])
        return {'kr': kr, 'kt': np.abs(g('kt0')) + np.abs(g('kt1')) if planes['kt0'][i].numel() else np.zeros(1),
                'vmin': g('vmin'), 'vmax': g('vmax'),
                'fisheye': geo['fisheye'], 'reciprocal': geo['reciprocal'],
                'rad_nop': geo['rad_nop'], 'tan_nop': geo['tan_nop'],
                'kappa': max(psv, 1.0 / psv, 1.0),
                'cx': float(geo['pixel_center_h']), 'cy': float(geo['pixel_center_v']),
                'R': float(geo['norm_radius']), 'psv': psv, 'H': geo['H'], 'W': geo['W']}

    @staticmethod
    def _displacement_gradient(co: Dict[str, Any], rho_n: float) -> Optional[float]:
        """Upper bound on the gradient of (src - dst), per component in pixel units, where the normalized radius
        is at most rho_n. Returns None when no bound is derived."""
        kappa = co['kappa']
        worst = 0.0
        for p in range(co['kr'].shape[0]):
            kr = np.abs(co['kr'][p])
            rho = min(rho_n, 1.0)
            if co['rad_nop']:
                radial = 0.0
            elif co['fisheye']:
                t = float(np.arctan(rho))
                a_dev = 1.0 - t / rho if rho > 0 else 0.0
                k = kr[:4]
                even = t ** (2.0 * np.arange(4))
                q, q1 = float((k * even).sum()), abs(float(co['kr'][p][0]) - 1.0) + float((k[1:] * even[1:]).sum())
                qp = float((2.0 * np.arange(1, 4) * k[1:] * t ** (2.0 * np.arange(1, 4) - 1.0)).sum())
                radial = (a_dev * q + q1) + kappa * ((2.0 / 3.0) * rho * rho * q + rho * qp)
            else:
                vmin, vmax = float(co['vmin'][min(p, len(co['vmin']) - 1)]), float(co['vmax'][min(p, len(co['vmax']) - 1)])
                b = max(vmin, min(rho, vmax))
                j = np.arange(1, kr.shape[0])
                s0, s1 = float((kr[1:] * b ** j).sum()), float((j * kr[1:] * b ** j).sum())
                if co['reciprocal']:
                    r = np.linspace(vmin, b, 513)
                    poly = np.polynomial.polynomial.polyval(r, co['kr'][p])
                    lip = float((j * kr[1:] * b ** (j - 1)).sum())
                    pmin = float(poly.min()) - lip * (b - vmin) / 512 / 2
                    if not pmin > 1e-9:
                        return None
                    radial = (abs(1.0 - co['kr'][p][0]) + s0) / pmin + kappa * s1 / (pmin * pmin)
                else:
                    radial = abs(co['kr'][p][0] - 1.0) + s0 + kappa * s1
            tangential = 0.0 if co['tan_nop'] else 9.0 * kappa * rho_n * float(co['kt'][min(p, len(co['kt']) - 1)])
            worst = max(worst, radial + tangential)
        return worst

    def _source_bound(self, planes, i: int, rect: Rect, cache: Dict) -> Optional[Rect]:
        """Conservative box of the source pixels read for ``rect``; it contains _source_box_exact's box.

        Built from sampled displacements plus a gradient bound (_displacement_gradient). Returns None where no
        bound is derived (the exact box is used).
        """
        key = ('bound',) + tuple(v for k in sorted(planes) for v in planes[k][i].reshape(-1).tolist())
        entry = cache.get(key) or WarpRectilinear._bound_cache.get(key)
        if entry is None:
            with torch.no_grad():
                geo = self._image_geometry(planes, i)
                co = self._bound_coefficients(planes, i, geo)
                windows = self._sdk_tile_bounds(geo)
                co['tiles'] = {k: windows[k].numpy() for k in 'ltrb'} | {'th': windows['th'], 'tw': windows['tw']}
            entry = (geo, co)
            if len(WarpRectilinear._bound_cache) >= 64:
                WarpRectilinear._bound_cache.pop(next(iter(WarpRectilinear._bound_cache)))
            WarpRectilinear._bound_cache[key] = entry
        cache[key] = entry
        geo, co = entry
        top, left, h, w = rect.top, rect.left, rect.height, rect.width
        bottom, right = top + h - 1, left + w - 1
        # Farthest corner, as normalized radius.
        rho = max(np.hypot((c - co['cx']) / co['R'], (r - co['cy']) * co['psv'] / co['R'])
                  for r in (top, bottom) for c in (left, right))
        grad = self._displacement_gradient(co, float(rho))
        if grad is None:
            return None
        nr = min(self._BOUND_MAX_POINTS, max(2, -(-(h - 1) // self._BOUND_STEP) + 1))
        nc = min(self._BOUND_MAX_POINTS, max(2, -(-(w - 1) // self._BOUND_STEP) + 1))
        with torch.no_grad():
            rows = torch.linspace(float(top), float(bottom), nr, dtype=torch.float64)
            cols = torch.linspace(float(left), float(right), nc, dtype=torch.float64)
            sh, sv = self._source_positions(geo, rows, cols)
            dh, dv = sh - cols.view(1, 1, -1), sv - rows.view(1, -1, 1)

            def corners(d):
                c = torch.stack([d[:, :-1, :-1], d[:, 1:, :-1], d[:, :-1, 1:], d[:, 1:, 1:]])
                return c.amin((0, 1)), c.amax((0, 1))
            (v_lo, v_hi), (h_lo, h_hi) = corners(dv), corners(dh)
            margin = grad * float(np.hypot((h - 1) / (nr - 1), (w - 1) / (nc - 1))) / 2.0 + 1e-6
            lo_v = float((rows[:-1].view(-1, 1) + v_lo).min()) - margin
            hi_v = float((rows[1:].view(-1, 1) + v_hi).max()) + margin
            lo_h = float((cols[:-1].view(1, -1) + h_lo).min()) - margin
            hi_h = float((cols[1:].view(1, -1) + h_hi).max()) + margin

        def clip(v, size):
            return min(max(v, 0.0), size - 1.0)

        # Kernel origin = floor(src) - 1, then the SDK tile clip into each overlapped tile's window
        # (monotone, so the clipped bounds bound the clipped origins).
        tl = co['tiles']
        v0, v1, j0, j1 = top // tl['th'], bottom // tl['th'], left // tl['tw'], right // tl['tw']
        sel = (slice(v0, v1 + 1), slice(j0, j1 + 1))

        def origins(lo, hi, size, first, last):
            lo_i, hi_i = int(np.floor(clip(lo, size))) - 1, int(np.floor(clip(hi, size))) - 1
            low, high = tl[first][sel], tl[last][sel] - _KERNEL_WIDTH - 1
            return (int(np.minimum(np.maximum(lo_i, low), high).min()),
                    int(np.minimum(np.maximum(hi_i, low), high).max()) + _KERNEL_WIDTH)
        t, b = origins(lo_v, hi_v, co['H'], 't', 'b')
        l, r = origins(lo_h, hi_h, co['W'], 'l', 'r')
        return Rect(t, l, b - t, r - l)


    @staticmethod
    def _plane_coefficients(wp: Dict[str, torch.Tensor], channels: int = 3) -> Dict[str, torch.Tensor]:
        """Per-plane parameters as float64 (N, P, ...) with P in {1, min(3, channels)}.

        When every plane shares one set (the common case, PropagateToAllPlanes) it collapses to a
        single plane: a third of the position math, one coordinate map for all channels. Only
        per-plane correction (lateral chromatic aberration) keeps P=3. An image with fewer planes
        (a mosaic in OpcodeList1/2) uses the first ``channels`` sets, as the SDK's filter loops
        over the image's planes.
        """
        names = ('kr', 'kt0', 'kt1', 'vmin', 'vmax')
        if channels < wp['kr'].shape[1]:
            wp = dict(wp, **{k: wp[k][:, :max(1, channels)] for k in names})
        differ = any(bool((wp[k][:, :1] != wp[k]).any()) for k in names)
        out = {k: (wp[k] if differ else wp[k][:, :1]).double() for k in names}
        for k in ('center_h', 'center_v', 'pixel_aspect_ratio', 'orig_heights', 'orig_widths'):
            out[k] = wp[k].double()
        for k in ('fisheye', 'reciprocal', 'rad_nop', 'tan_nop'):
            out[k] = wp[k]
        return out


    @staticmethod
    def _image_geometry(planes: Dict[str, torch.Tensor], n: int) -> Dict[str, Any]:
        """Per-image scalars of the warp (everything that is not per pixel)."""
        H = int(planes['orig_heights'].reshape(-1)[n])
        W = int(planes['orig_widths'].reshape(-1)[n])
        bounds_r = planes['orig_widths'][n, 0, 0]
        bounds_b = planes['orig_heights'][n, 0, 0]
        center_h, center_v = planes['center_h'][n, 0, 0], planes['center_v'][n, 0, 0]
        pixel_aspect_ratio = planes['pixel_aspect_ratio'][n, 0, 0]
        bounds_l = torch.zeros_like(bounds_r)
        bounds_t = torch.zeros_like(bounds_b)

        pixel_center_h = bounds_l + center_h * (bounds_r - bounds_l)
        pixel_center_v = bounds_t + center_v * (bounds_b - bounds_t)

        pixel_scale_v = 1.0 / pixel_aspect_ratio

        # Normalization radius as in the SDK: squareBounds.b = t + (fPixelScaleV * H)
        square_bounds_b = bounds_t + torch.floor(pixel_scale_v * (bounds_b - bounds_t) + 0.5)
        square_center_v = bounds_t + center_v * (square_bounds_b - bounds_t)
        square_center_h = pixel_center_h

        max_dist_h = torch.maximum(torch.abs(bounds_l - square_center_h),
                                   torch.abs(bounds_r - square_center_h))
        max_dist_v = torch.maximum(torch.abs(bounds_t - square_center_v),
                                   torch.abs(square_bounds_b - square_center_v))
        norm_radius = torch.sqrt(max_dist_h * max_dist_h + max_dist_v * max_dist_v)

        kr = planes['kr'][n]                                      # (P, terms)
        nonzero = torch.nonzero((kr != 0.0).any(0)).reshape(-1)
        geo = {'kr': [kr[:, j].view(-1, 1, 1) for j in range(kr.shape[1])],     # each (P, 1, 1)
               'kr_nonzero': [bool((kr[:, j] != 0.0).any()) for j in range(kr.shape[1])],
               'terms': int(nonzero.max()) + 1 if nonzero.numel() else 1}
        if kr.requires_grad:
            # Learnable coefficients: every term carries a gradient, zero ones included (exact
            # zero terms leave the positions unchanged).
            geo['kr_nonzero'] = [True] * kr.shape[1]
            geo['terms'] = 7 if not bool((kr[:, 7:] != 0.0).any()) else kr.shape[1]
        for k in ('kt0', 'kt1', 'vmin', 'vmax'):
            geo[k] = planes[k][n].view(-1, 1, 1)
        # rr is already in [0, 1], so a [0, 1] valid range (every WarpRectilinear) pins nothing.
        geo['pin_rr'] = bool((geo['vmin'] > 0.0).any() or (geo['vmax'] < 1.0).any())
        geo.update(fisheye=bool(planes['fisheye'][n]), reciprocal=bool(planes['reciprocal'][n]),
                   rad_nop=bool(planes['rad_nop'][n]), tan_nop=bool(planes['tan_nop'][n]))
        geo.update(H=H, W=W, bounds_r=bounds_r, bounds_b=bounds_b,
                   pixel_center_h=pixel_center_h, pixel_center_v=pixel_center_v,
                   pixel_scale_v=pixel_scale_v, pixel_scale_v_inv=1.0 / pixel_scale_v,
                   norm_radius=norm_radius, inv_norm_radius=1.0 / norm_radius)
        return geo


    @staticmethod
    def _ratio(geo: Dict[str, Any], rr: torch.Tensor) -> torch.Tensor:
        """The radial ratio of each plane at normalized squared radius rr.

        Rectilinear (WarpRectilinear, WarpRectilinear2): rr pinned to the plane's valid range
        squared, r = sqrt(rr), then a Horner evaluation over r of the 15 radial terms
        (WarpRectilinear's kr0..kr3 are terms 0, 2, 4, 6), reciprocal for WarpRectilinear2's
        reciprocal model. The exact mul/add sequence matters: r*r != rr in floating point and a
        position one ulp off can land in the next 1/32 subsample bin. Zero terms are skipped
        (0 * r + 0 is exactly 0).

        Fisheye: 1 for rr < 1e-12, else t = atan(r), t * (k0 + t^2 (k1 + t^2 (k2 + t^2 k3))) / r.
        atan is libm's (numpy); torch's atan can differ by an ulp.
        """
        kr = geo['kr']
        if geo['fisheye']:
            r = torch.sqrt(rr)
            t = torch.from_numpy(np.arctan(r.detach().cpu().numpy())).to(r.device)
            t2 = t * t
            val = t * (kr[0] + t2 * (kr[1] + t2 * (kr[2] + t2 * kr[3])))
            return torch.where(rr < 1.0e-12, torch.ones_like(val), val / torch.where(r > 0, r, 1.0))
        if geo.get('pin_rr', True):
            rr = torch.minimum(torch.maximum(rr, geo['vmin'] * geo['vmin']), geo['vmax'] * geo['vmax'])
        r = torch.sqrt(rr)
        # Positions carry no gradient, so the steps run in place.
        nonzero = geo.get('kr_nonzero') or [True] * len(kr)
        poly = kr[geo['terms'] - 1]
        for j in range(geo['terms'] - 2, -1, -1):
            poly = poly * r if poly is kr[geo['terms'] - 1] else poly.mul_(r)
            if nonzero[j]:
                poly = poly.add_(kr[j])
        return 1.0 / poly if geo['reciprocal'] else poly

    @staticmethod
    def _source_positions(geo: Dict[str, Any], rows: torch.Tensor,
                          cols: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unclipped source position of every destination pixel in rows x cols.

        Follows the DNG specification's three branches: radial only when every plane's tangential
        terms are zero (always for WarpFisheye), tangential only when every plane's radial function
        is the identity, else both. Returns (src_h, src_v), float64 (P, len(rows), len(cols)), one
        map per color plane.

        The per-axis geometry is computed once per row and once per column and broadcast to the grid
        only where the polynomial needs it. Everything is float64, as the SDK's real64 pipeline:
        positions are quantized to 1/32 bins and float32 error can cross a bin boundary.
        """
        diff_v = (rows - geo['pixel_center_v']).view(1, -1, 1)
        diff_h = (cols - geo['pixel_center_h']).view(1, 1, -1)

        diff_norm_h = diff_h * geo['inv_norm_radius']
        diff_norm_v = diff_v * geo['inv_norm_radius']

        diff_norm_scaled_h = diff_norm_h
        diff_norm_scaled_v = diff_norm_v * geo['pixel_scale_v']

        diff_norm_sqr_h = diff_norm_scaled_h * diff_norm_scaled_h
        diff_norm_sqr_v = diff_norm_scaled_v * diff_norm_scaled_v

        # Normalized radius squared, at most 1.
        rr = bounded(diff_norm_sqr_v + diff_norm_sqr_h, None, 1.0)

        if geo['tan_nop']:
            ratio = WarpRectilinear._ratio(geo, rr)
            dSrc_h = diff_h * ratio
            dSrc_v = diff_v * ratio
        else:
            # Tangential terms, in the SDK's operation order.
            kt0, kt1 = geo['kt0'], geo['kt1']
            tan_v = kt0 * (rr + 2.0 * diff_norm_sqr_v) + 2.0 * kt1 * diff_norm_scaled_h * diff_norm_scaled_v
            tan_h = kt1 * (rr + 2.0 * diff_norm_sqr_h) + 2.0 * kt0 * diff_norm_scaled_h * diff_norm_scaled_v
            norm_radius = geo['norm_radius']
            if geo['rad_nop']:
                dSrc_h = diff_h + norm_radius * tan_h
                dSrc_v = diff_v + norm_radius * tan_v * geo['pixel_scale_v_inv']
            else:
                ratio = WarpRectilinear._ratio(geo, rr)
                dSrc_h = norm_radius * (diff_norm_h * ratio + tan_h)
                dSrc_v = norm_radius * (diff_norm_v * ratio + tan_v * geo['pixel_scale_v_inv'])

        # Full grid: a radius-independent ratio (kr0 alone, a pure scale) leaves dSrc_h constant
        # over rows and dSrc_v over columns.
        src_h, src_v = geo['pixel_center_h'] + dSrc_h, geo['pixel_center_v'] + dSrc_v
        shape = torch.broadcast_shapes(src_h.shape, src_v.shape, (1, rows.numel(), cols.numel()))
        return src_h.expand(shape), src_v.expand(shape)

    @staticmethod
    def _tile_rows(windows: Dict[str, Any], top: int, bottom: int):
        """(r0, r1, v) for each SDK tile row overlapping destination rows [top, bottom)."""
        th = windows['th']
        for v in range(top // th, (bottom - 1) // th + 1):
            yield max(top, v * th), min(bottom, (v + 1) * th), v

    @staticmethod
    def _taps_for_rows(geo: Dict[str, Any], windows: Dict[str, Any], v: int, r0: int, r1: int,
                       c0: int, c1: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(int_v, int_h, bin) of destination rows [r0, r1) x columns [c0, c1) inside tile row v.

        Integer part and 1/32 subsample bin of the source position clipped to the image, then the
        SDK's per-tile kernel clip with fractional reset (hMin = srcArea.l, hMax = srcArea.r -
        wCount - 1; a clipped axis resamples at bin 0).
        """
        SC, R, KW = _SUBSAMPLE_COUNT, _KERNEL_RADIUS, _KERNEL_WIDTH
        device = windows['l'].device
        rows = torch.arange(r0, r1, dtype=torch.float64, device=device)
        cols = torch.arange(c0, c1, dtype=torch.float64, device=device)
        sh, sv = WarpRectilinear._source_positions(geo, rows, cols)

        # Clip to the image bounds, as the SDK before resampling.
        sh = torch.minimum(bounded(sh, 0.0), geo['bounds_r'] - 1.0)
        sv = torch.minimum(bounded(sv, 0.0), geo['bounds_b'] - 1.0)

        tj = torch.arange(c0, c1, device=device) // windows['tw']
        h_lo, h_hi = windows['l'][v, tj], (windows['r'] - KW - 1)[v, tj]
        v_lo, v_hi = windows['t'][v, tj], (windows['b'] - KW - 1)[v, tj]

        fl_h = torch.floor(sh)
        fl_v = torch.floor(sv)
        # Subsample bins, truncated as the SDK's int().
        fct_h = torch.clamp(((sh - fl_h) * SC).long(), 0, SC - 1)
        fct_v = torch.clamp(((sv - fl_v) * SC).long(), 0, SC - 1)
        # Kernel origin: floor(src) + 1 - radius.
        int_h = fl_h.long() + (1 - R)
        int_v = fl_v.long() + (1 - R)

        low, high = int_h < h_lo, int_h > h_hi
        int_h = torch.where(high, h_hi, torch.where(low, h_lo, int_h))
        fct_h = torch.where(low | high, 0, fct_h)

        low, high = int_v < v_lo, int_v > v_hi
        int_v = torch.where(high, v_hi, torch.where(low, v_lo, int_v))
        fct_v = torch.where(low | high, 0, fct_v)

        return int_v, int_h, (fct_v * SC + fct_h).to(torch.int16)

    @staticmethod
    def _sdk_tile_bounds(geo: Dict[str, Any]) -> Dict[str, Any]:
        """Kernel-origin clip window of the SDK's warp filter, per tile.

        The SDK warps in tiles (_sdk_tile_size). For each destination tile the filter maps the
        tile's boundary pixels through every plane, takes floor/ceil of the source positions, pads
        by the filter radius and intersects with the image; ProcessArea then clips each 4x4 kernel
        window into that buffer (hMin = l, hMax = r - 4 - 1), resetting the subsample fraction to 0
        when it clips. The padding is one pixel short on the right/bottom: a plane whose source
        position sits exactly on the tile's last column/row (e.g. the identity green plane of a
        lateral-CA warp) is clipped there and those pixels copy their left/upper neighbour.

        Only the tiles' boundary rows and columns are evaluated: O(H + W) per tile line, shared by
        every crop of an image.

        Returns the real extent 'H', 'W', tile size 'th', 'tw' and (nv, nh) long tensors 'l', 't',
        'r', 'b': each tile's source window (r, b exclusive).
        """
        H, W = geo['H'], geo['W']
        device = geo['kr'][0].device
        R = _KERNEL_RADIUS
        inf = float('inf')
        th, tw = _sdk_tile_size(H), _sdk_tile_size(W)
        nv, nh = (H + th - 1) // th, (W + tw - 1) // tw

        def seg(a, length, count, reduce_min):
            """Min/max of the last axis over `count` consecutive segments of `length`."""
            pad = count * length - a.shape[-1]
            a = torch.nn.functional.pad(a, (0, pad), value=inf if reduce_min else -inf)
            a = a.reshape(*a.shape[:-1], count, length)
            return a.amin(-1) if reduce_min else a.amax(-1)

        rows = torch.arange(H, dtype=torch.float64, device=device)
        cols = torch.arange(W, dtype=torch.float64, device=device)
        top = torch.arange(0, H, th, device=device)
        bottom = torch.clamp(top + th, max=H) - 1
        left = torch.arange(0, W, tw, device=device)
        right = torch.clamp(left + tw, max=W) - 1
        # (P, nv, W) -> (P, nv, nh) -> min/max over planes -> (nv, nh)
        y_min = seg(torch.floor(WarpRectilinear._source_positions(geo, rows[top], cols)[1]), tw, nh, True).amin(0)
        y_max = seg(torch.ceil(WarpRectilinear._source_positions(geo, rows[bottom], cols)[1]), tw, nh, False).amax(0)
        # (P, H, nh) -> (P, nh, H) -> (P, nh, nv) -> (nv, nh)
        x_min = seg(torch.floor(WarpRectilinear._source_positions(geo, rows, cols[left])[0]).transpose(1, 2),
                    th, nv, True).amin(0).T
        x_max = seg(torch.ceil(WarpRectilinear._source_positions(geo, rows, cols[right])[0]).transpose(1, 2),
                    th, nv, False).amax(0).T
        # Pad by the filter radius (right/bottom exclusive), then intersect with the image.
        out = {'H': H, 'W': W, 'th': th, 'tw': tw,
               'l': torch.clamp(x_min - R, min=0).long(),
               't': torch.clamp(y_min - R, min=0).long(),
               'r': torch.clamp(x_max + R + 1, max=W).long(),
               'b': torch.clamp(y_max + R + 1, max=H).long()}
        # The SDK throws when a tile's sources leave less than a kernel inside the image
        # (hMax < hMin), i.e. a warp mapping a whole tile outside it.
        if bool((out['r'] - _KERNEL_WIDTH - 1 < out['l']).any() or (out['b'] - _KERNEL_WIDTH - 1 < out['t']).any()):
            raise ValueError("Warp opcode maps a whole reference tile outside the image ('Empty source area'); the DNG reference implementation rejects this file")
        return out


    @staticmethod
    def _opcode_params(op) -> Optional[Dict[str, Any]]:
        """One warp opcode as SDK warp parameters, or None when it is a no-op.

        WarpRectilinear (1) fills radial terms 0, 2, 4, 6 with kr0..kr3 and a [0, 1] valid range
        (SetWarpRectilinear_1_3); WarpRectilinear2 (14) has 15 radial terms, a valid radius range
        per plane and an optional reciprocal model; WarpFisheye (2) has 4 coefficients of the angle
        and no tangential terms. One set per plane (lateral chromatic aberration) or one for all.
        IsNOP (identity radial and zero tangential terms in every set) skips a rectilinear warp; a
        fisheye warp is never a no-op, nor is one with learnable coefficients. The SDK rejects an optical center outside [0, 1].
        """
        oid = int(getattr(op, 'id', 1))
        data = op.data if hasattr(op, 'data') else op
        if not isinstance(data, dict):
            return None
        sets = data.get('coefficient_sets') or []
        if not sets:
            return None
        planes = []
        for cs in sets:
            if oid == 2:
                kr = [float(cs.get(f'kr{j}', 0.0)) for j in range(4)] + [0.0] * 11
                kt, valid = (0.0, 0.0), (0.0, 1.0)
            elif oid == 14:
                kr = [float(cs.get(f'kr{j}', 0.0)) for j in range(15)]
                kt = (float(cs.get('kt0', 0.0)), float(cs.get('kt1', 0.0)))
                valid = (float(cs.get('min_valid_radius', data.get('min_valid_radius', 0.0))),
                         float(cs.get('max_valid_radius', data.get('max_valid_radius', 1.0))))
            else:
                kr = [0.0] * 15
                kr[0], kr[2], kr[4], kr[6] = (float(cs.get(k, d)) for k, d in
                                              (('kr0', 1.0), ('kr1', 0.0), ('kr2', 0.0), ('kr3', 0.0)))
                kt = (float(cs.get('kt0', 0.0)), float(cs.get('kt1', 0.0)))
                valid = (0.0, 1.0)
            planes.append({'kr': kr, 'kt': kt, 'valid': valid})
        fisheye = oid == 2
        rad_nop = not fisheye and all(p['kr'][0] == 1.0 and not any(p['kr'][1:]) for p in planes)
        tan_nop = all(p['kt'] == (0.0, 0.0) for p in planes)
        live = any(isinstance(v, torch.Tensor) and v.requires_grad
                   for cs in sets for v in cs.values()) or any(
                   isinstance(v, torch.Tensor) and v.requires_grad for v in data.values())
        if live:
            rad_nop = tan_nop = False
        if rad_nop and tan_nop:
            return None
        center = (float(data.get('cx_hat', 0.5)), float(data.get('cy_hat', 0.5)))
        if not all(0.0 <= c <= 1.0 for c in center):
            raise ValueError(f"Warp opcode optical centre {center} is outside [0, 1]; "
                             "the DNG reference implementation rejects this file")
        if oid == 14 and not all(0.0 <= p['valid'][0] < p['valid'][1] <= 1.0 for p in planes):
            raise ValueError("WarpRectilinear2 valid radius range must satisfy 0 <= min < max <= 1; "
                             "the DNG reference implementation rejects this file")
        return {'planes': planes, 'center': center, 'fisheye': fisheye,
                'reciprocal': oid == 14 and bool(data.get('reciprocal_radial', 0)),
                'rad_nop': rad_nop, 'tan_nop': tan_nop}


    def _extract_warp_params_batch(
        self,
        metadata: Metadata,
        batch_size: int,
        H_padded: int,
        W_padded: int,
        device: torch.device,
        pass_index: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Parameters of each image's ``pass_index``-th warp opcode, batched.

        Returns float64 tensors center_h/v, pixel_aspect_ratio, orig_heights/widths (N, 1, 1);
        kr (N, 3, 15); kt0, kt1, vmin, vmax (N, 3); and bool has_warp, fisheye, reciprocal,
        rad_nop, tan_nop (N,). One coefficient set is replicated to all three planes
        (PropagateToAllPlanes); the SDK rejects any count other than 1 or the number of planes.
        """
        warps = self._warp_opcodes(metadata, batch_size)
        tag = self.list_tag if self.list_tag is not None else self.DEFAULT_LIST_TAG
        # OpcodeList1/2 run before demosaic sets RawToFullScale.
        par_key = 'pixel_aspect_ratio' if tag == self.DEFAULT_LIST_TAG else '_pixel_aspect_ratio_stage2'
        try:
            par_batch = metadata.per_image(par_key)
        except (KeyError, AttributeError):
            par_batch = [1.0] * batch_size
        extents = list_extents(metadata, batch_size, tag, (H_padded, W_padded))

        P = 3
        cols = {k: [] for k in ('has_warp', 'center_h', 'center_v', 'kr', 'kt0', 'kt1', 'vmin', 'vmax',
                                'fisheye', 'reciprocal', 'rad_nop', 'tan_nop', 'pixel_aspect_ratio',
                                'orig_heights', 'orig_widths')}
        identity = {'kr': [1.0] + [0.0] * 14, 'kt': (0.0, 0.0), 'valid': (0.0, 1.0)}
        for i in range(batch_size):
            op = warps[i][pass_index] if pass_index < len(warps[i]) else None
            params = self._opcode_params(op) if op is not None else None
            if params is not None:
                sets = params['planes']
                if len(sets) not in (1, P):
                    raise ValueError(f"Warp opcode with {len(sets)} coefficient sets on a {P}-plane "
                                     "image; the DNG reference implementation rejects this file")
                per_plane = sets if len(sets) == P else sets * P
                par = par_batch[i] if i < len(par_batch) and par_batch[i] is not None else 1.0
                center = params['center']
            else:
                per_plane, par, center = [identity] * P, 1.0, (0.5, 0.5)
                params = {'fisheye': False, 'reciprocal': False, 'rad_nop': True, 'tan_nop': True}
            cols['has_warp'].append(op is not None and params is not None and
                                    not (params['rad_nop'] and params['tan_nop']))
            cols['center_h'].append(center[0])
            cols['center_v'].append(center[1])
            cols['kr'].append([p['kr'] for p in per_plane])
            cols['kt0'].append([p['kt'][0] for p in per_plane])
            cols['kt1'].append([p['kt'][1] for p in per_plane])
            cols['vmin'].append([p['valid'][0] for p in per_plane])
            cols['vmax'].append([p['valid'][1] for p in per_plane])
            for k in ('fisheye', 'reciprocal', 'rad_nop', 'tan_nop'):
                cols[k].append(bool(params[k]))
            cols['pixel_aspect_ratio'].append(float(par))
            cols['orig_heights'].append(float(extents[i][0]))
            cols['orig_widths'].append(float(extents[i][1]))

        # float64 as in the SDK (real64); on MPS they live on the CPU, where _forward runs the opcode.
        device = _f64_device(device)
        f64 = torch.float64
        out = {k: torch.tensor(cols[k], device=device, dtype=torch.bool)
               for k in ('has_warp', 'fisheye', 'reciprocal', 'rad_nop', 'tan_nop')}
        for k in ('center_h', 'center_v', 'pixel_aspect_ratio', 'orig_heights', 'orig_widths'):
            out[k] = torch.tensor(cols[k], device=device, dtype=f64).view(-1, 1, 1)
        out['kr'] = torch.tensor(cols['kr'], device=device, dtype=f64)  # (N, 3, 15)
        for k in ('kt0', 'kt1', 'vmin', 'vmax'):
            out[k] = torch.tensor(cols[k], device=device, dtype=f64)  # (N, 3)
        # Learnable coefficients (metadata field warp_rectilinear): the opcode holds float64
        # tensors; write them back so the positions carry a gradient.
        learn = [self._opcode_tensors(warps[i][pass_index] if pass_index < len(warps[i]) else None, P)
                 for i in range(batch_size)]
        if any(t is not None for t in learn):
            kr, kt0, kt1 = list(out['kr'].unbind(0)), list(out['kt0'].unbind(0)), list(out['kt1'].unbind(0))
            for i, t in enumerate(learn):
                if t is None:
                    continue
                t = t.to(device)
                row = torch.zeros_like(kr[i])
                row = row.index_put((torch.arange(P, device=device).view(-1, 1),
                                     torch.tensor([0, 2, 4, 6], device=device).view(1, -1)), t[:, :4])
                keep = torch.ones_like(kr[i])
                keep[:, [0, 2, 4, 6]] = 0.0
                kr[i] = kr[i] * keep + row
                kt0[i], kt1[i] = t[:, 4], t[:, 5]
            out['kr'], out['kt0'], out['kt1'] = torch.stack(kr), torch.stack(kt0), torch.stack(kt1)
        return out

    @staticmethod
    def _opcode_tensors(op, planes: int) -> Optional[torch.Tensor]:
        """(planes, 6) kr0..kr3, kt0, kt1 of a WarpRectilinear holding tensors that require grad, else None."""
        if op is None or int(getattr(op, 'id', 1)) != 1:
            return None
        sets = (op.data or {}).get('coefficient_sets') or []
        keys = (('kr0', 1.0), ('kr1', 0.0), ('kr2', 0.0), ('kr3', 0.0), ('kt0', 0.0), ('kt1', 0.0))
        if not any(isinstance(cs.get(k), torch.Tensor) and cs.get(k).requires_grad for cs in sets for k, _ in keys):
            return None
        def f64(v):     # float64 on the CPU (MPS has none); .to keeps the graph
            return v.to('cpu').to(torch.float64) if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float64)
        t = torch.stack([torch.stack([f64(cs.get(k, d)) for k, d in keys]) for cs in sets])
        return t if t.shape[0] == planes else t.expand(planes, -1)

    def _position_surrogate(self, x_f: torch.Tensor, wp: Dict[str, torch.Tensor], plans, rects,
                            H_out: int, W_out: int) -> torch.Tensor:
        """Bicubic samples (C1, no kinks at whole pixels) of the detached input at each output pixel's source position.

        The SDK's resampler snaps positions to 1/32 bins, so the exact output is piecewise constant
        in the warp coefficients. This smooth stand-in, added as ``s - s.detach()``, gives the
        coefficients a gradient and leaves the output unchanged.
        """
        N, C, H_in, W_in = x_f.shape
        planes = self._plane_coefficients(wp, C)
        out = x_f.new_zeros((N, C, H_out, W_out))
        src = x_f.detach()
        for n in range(N):
            if not wp['has_warp'][n]:
                continue
            # General radial + tangential form, so every coefficient gets a gradient even where
            # the SDK takes a shortcut (zero tangential terms, identity radial function).
            geo = dict(self._image_geometry(planes, n), tan_nop=False, rad_nop=False)
            if plans is not None:
                w, d = self._crop_rects(plans, rects, n)
                rows = torch.arange(d.top, d.bottom, dtype=torch.float64, device=x_f.device)
                cols = torch.arange(d.left, d.right, dtype=torch.float64, device=x_f.device)
                top, left = w.top, w.left
            else:
                rows = torch.arange(geo['H'], dtype=torch.float64, device=x_f.device)
                cols = torch.arange(geo['W'], dtype=torch.float64, device=x_f.device)
                top = left = 0
            sh, sv = self._source_positions(geo, rows, cols)
            sh = torch.minimum(bounded(sh, 0.0), geo['bounds_r'] - 1.0) - left
            sv = torch.minimum(bounded(sv, 0.0), geo['bounds_b'] - 1.0) - top
            grid = torch.stack([sh / max(W_in - 1, 1) * 2.0 - 1.0, sv / max(H_in - 1, 1) * 2.0 - 1.0], dim=-1)
            img = src[n].unsqueeze(1) if grid.shape[0] == C else src[n:n + 1]
            g = grid.float() if grid.shape[0] == C else grid[:1].float()
            sample = torch.nn.functional.grid_sample(img, g, mode='bicubic', padding_mode='border', align_corners=True)
            sample = sample[:, 0] if grid.shape[0] == C else sample[0]
            out[n, :, :sample.shape[-2], :sample.shape[-1]] = sample
        return out

    def extra_repr(self) -> str:
        return f'trainable={self.trainable}'
