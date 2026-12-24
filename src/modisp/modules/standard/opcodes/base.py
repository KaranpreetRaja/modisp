"""Opcode-list parent modules and shared helpers.

A DNG negative carries up to three opcode lists that the reference implementation applies at
distinct points in the pipeline:

    * OpcodeList1 (tag 51008) - before linearization, on the raw image;
    * OpcodeList2 (tag 51009) - after linearization, before demosaic;
    * OpcodeList3 (tag 51022) - after demosaic.

The DNG spec does not fix which opcode goes in which list: a writer may place any opcode in any
list, and the list determines when it runs. Each parent module therefore applies whatever opcode
IDs are present in its list, dispatching to the matching sub-module scoped to that list's tag.
A sub-module is a no-op when its opcode is absent. New sub-modules are added to
SUBMODULE_CLASSES of the relevant parent(s).
"""

import copy
import warnings
from ....warnings import OpcodeWarning, warn as _warn
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ....core.base import Stage
from ....crops.geometry import Geometry
from ....crops.planner import Rect, after_warp, crop_plans, stage_rects, trim_to_stage3
from ....metadata.batch import Metadata
from ....metadata.fields import field_kind


def scope_opcode_lists(opcode_lists: Optional[Dict], list_tag: Optional[int]) -> Optional[Dict]:
    """Restrict a per-image opcode_lists dict to one opcode-list tag.

    ``list_tag`` None (a sub-module used stand-alone) returns the dict unchanged, i.e. an unscoped
    search over all opcode lists. Otherwise only that tag's opcodes are kept (or the result is empty).
    """
    if opcode_lists is None or list_tag is None:
        return opcode_lists
    if isinstance(opcode_lists, dict) and list_tag in opcode_lists:
        return {list_tag: opcode_lists[list_tag]}
    return {}


def opcode_list_origins(metadata: Metadata, batch_size: int,
                        list_tag: Optional[int]) -> List[Tuple[int, int]]:
    """Per-image (top, left) of the input tensor in the opcode list's coordinates.

    OpcodeList1 runs on the full stage-1 raw but the raw input is already cropped to the ActiveArea,
    so position-dependent opcodes there (bad-pixel CFA phase, point lists, areas) must add the
    ActiveArea origin back. Lists 2 and 3 run on the cropped image: origin (0, 0). A crop adds its
    own position on top.
    """
    rects = stage_rects(metadata, list_tag, batch_size)
    crop = [(0, 0)] * batch_size if rects is None else [r[:2] for r in rects]
    if list_tag != 51008:
        return crop
    try:
        areas = metadata.per_image('active_area')
    except (KeyError, AttributeError):
        return crop
    out = []
    for i in range(batch_size):
        a = areas[i] if i < len(areas) else None
        try:
            out.append((int(a[0]) + crop[i][0], int(a[1]) + crop[i][1]))
        except (TypeError, ValueError, IndexError):
            out.append(crop[i])
    return out


def list_opcodes(metadata: Metadata, n: int, list_tag: Optional[int], ids) -> List[List]:
    """Per image, the opcodes with an id in ``ids`` in one opcode list, in file order."""
    try:
        lists = metadata.per_image('opcode_lists')
    except (KeyError, AttributeError):
        return [[] for _ in range(n)]
    out = []
    for i in range(n):
        scoped = scope_opcode_lists(lists[i] if i < len(lists) else None, list_tag)
        ops = []
        if isinstance(scoped, dict):
            for tag_ops in scoped.values():
                if isinstance(tag_ops, dict):
                    for oid in ids:
                        ops.extend(o for o in tag_ops.get(oid, ()) if isinstance(getattr(o, 'data', None), dict))
        ops.sort(key=lambda o: o.index if getattr(o, 'index', None) is not None else 0)
        out.append(ops)
    return out


def area_span(start: int, stop: int, pitch: int, origin: int, extent: int) -> Optional[Tuple[slice, int]]:
    """The tensor rows (or columns) an opcode area touches, as the DNG specification does.

    The area covers image coordinates [start, stop), every ``pitch``-th one from ``start``. The
    tensor holds [origin, origin + extent). Returns (slice of tensor indices, index of the first one
    in the area's per-row / per-column table), or None when nothing is touched. The DNG SDK limits
    the pitch to the area's extent.
    """
    pitch = max(1, min(int(pitch), max(1, stop - start)))
    lo = max(start, origin)
    hi = min(stop, origin + extent)
    first = start + -(-(lo - start) // pitch) * pitch
    if first >= hi:
        return None
    return slice(first - origin, hi - origin, pitch), (first - start) // pitch


def float_stages(metadata: Metadata, n: int) -> List[bool]:
    """Per image, whether the DNG SDK's stage images are floating point (float or enhanced raws).

    Integer raws give uint16 stage images: every opcode result is stored back as uint16 (clipped
    to [0, 1] and rounded). Float stage images keep the value (pinned to [-1, 1] by the opcodes that pin).
    """
    out = [False] * n
    for key in ('raw_is_float', 'raw_is_enhanced'):
        try:
            vals = metadata.per_image(key)
        except (KeyError, AttributeError):
            continue
        for i in range(n):
            v = vals[i] if i < len(vals) else (vals[0] if len(vals) == 1 else None)
            if isinstance(v, torch.Tensor):
                v = bool(v.reshape(-1)[0]) if v.numel() else False
            out[i] = out[i] or bool(v)
    return out


def stage3_black_levels(metadata: Metadata, n: int) -> List[int]:
    """Per image, the negative's Stage3BlackLevel (uint16 scale), 0 when absent.

    The DNG SDK only sets it for enhanced images (SupportsPreservedBlackLevels is false otherwise),
    so it is 0 for practically every DNG.
    """
    try:
        vals = metadata.per_image('stage3_black_level')
    except (KeyError, AttributeError):
        return [0] * n
    out = []
    for i in range(n):
        v = vals[i] if i < len(vals) and vals[i] is not None else 0
        try:
            if isinstance(v, torch.Tensor):
                v = v.reshape(-1)[0].item() if v.numel() else 0
            out.append(int(v))
        except (TypeError, ValueError):
            out.append(0)
    return out


def store_uint16(y: torch.Tensor, snap: bool = True, softness: float = 0.0, clip_grad: bool = True,
                 leaky: bool = False, tail=None) -> torch.Tensor:
    """``y`` as the DNG SDK stores a float result into a uint16 stage image.

    ``(uint16) (Pin_Overrange (y) * 65535 + 0.5f)`` in float32, held as code / 65535. With ``snap``
    False only the clip to [0, 1] is applied. Rounding has an identity backward; the clip has its true
    gradient, or (``clip_grad=False``) passes it through. In soft mode (``leaky``) the soft-clipped value
    ``u`` is split into ``clip(u)``, snapped as above, plus the tail ``u - clip(u)`` added unrounded.
    """
    if softness > 0.0 and leaky:
        from ...kernels.differentiable_ops import leaky_split
        y, leak = leaky_split(y, 0.0, 1.0, softness, clip_grad, tail=tail)
    else:
        leak = None
        from ...kernels.differentiable_ops import bounded
        c = bounded(y, 0.0, 1.0)
        if clip_grad:
            y = c
        else:
            from ...kernels.differentiable_ops import keep_gradient
            y = keep_gradient(y, c)
    if not snap:
        return y if leak is None else y + leak
    q = torch.floor(y.float() * 65535.0 + 0.5).to(y.dtype) / 65535.0
    y = y + (q - y).detach() if y.requires_grad else q
    return y if leak is None else y + leak


def load_uint16(x: torch.Tensor) -> torch.Tensor:
    """A uint16 stage image's value as the DNG SDK reads it into a float buffer.

    ``scale * (real32) v`` with ``scale = 1.0f / 65535``, from the code v held as v / 65535.
    Identity for the gradient.
    """
    v = torch.round(x.detach().float() * 65535.0)
    exact = (v * torch.tensor(1.0 / 65535.0, dtype=torch.float32)).to(x.dtype)
    return x + (exact - x).detach() if x.requires_grad else exact


TRIM_BOUNDS_ID = 6

# Metadata keys the opcode sub-modules cache their per-list parameters under.
_OPCODE_CACHES = ('_warp', '_gm_', '_rvc_')

# Derived from the crop plans' windows (per-crop linearization maps, OpcodeList3 warp taps);
# modules rebuild them when absent.
_WINDOW_CACHES = ('_lin_black_mask', '_lin_dynamic_range_mask', '_lin_sdk', '_warp_taps')

# Lists that run before each list and whose TrimBounds change the size.
_PRIOR_LISTS = {51008: (), 51009: (), 51022: (51009,)}


def prior_lists(list_tag: Optional[int]) -> Tuple[int, ...]:
    """Opcode lists whose TrimBounds have already changed the image when ``list_tag`` runs.

    OpcodeList1 trims never change the size (the DNG SDK linearizes the ActiveArea whatever the
    stage-1 bounds), so only list 2 counts.
    """
    return _PRIOR_LISTS.get(list_tag, (51009,))


def stage3_scales(metadata: Metadata, n: int) -> List[Tuple[int, int]]:
    """Per image, the (rows, cols) factor from the stage-2 to the stage-3 grid.

    Demosaic doubles one axis of a staggered CFA (CFALayout 2/3: rows, 4/5: columns); (1, 1) otherwise.
    """
    try:
        layouts = metadata.per_image('cfa_layout')
    except (KeyError, AttributeError):
        return [(1, 1)] * n
    out = []
    for i in range(n):
        v = layouts[i] if i < len(layouts) else (layouts[0] if len(layouts) == 1 else None)
        try:
            v = int(v.reshape(-1)[0]) if isinstance(v, torch.Tensor) else int(v[0] if isinstance(v, (list, tuple)) else v)
        except (TypeError, ValueError, IndexError):
            v = 1
        out.append((2, 1) if v in (2, 3) else (1, 2) if v in (4, 5) else (1, 1))
    return out


def list_extents(metadata: Metadata, n: int, list_tag: Optional[int],
                 fallback_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Per image (h, w) of the image an opcode list runs on.

    Inside an opcode-list parent: its running sizes (the geometry record's ``running``). Otherwise
    the stage-2 size after OpcodeList2's TrimBounds, on the stage-3 grid for OpcodeList3.
    """
    geom = Geometry.of(metadata, n)
    if geom.running is not None:
        return list(geom.running)
    ext = geom.trimmed(prior_lists(list_tag), fallback_hw) or geom.original(fallback_hw)
    if list_tag == 51022:
        ext = [(h * sv, w * sh) for (h, w), (sv, sh) in zip(ext, stage3_scales(metadata, n))]
    return ext


def trim_geometry(metadata: Metadata, n: int, full_hw, scale: Tuple[int, int]) -> Optional[List[Dict]]:
    """Per image, how the TrimBounds of the three lists move the image (crop planning).

    None when no image has a TrimBounds (the common case). Otherwise per image
    {'off1', 'off2', 'off3': (top, left) moved by each list's trims (list 1 on the raw page,
    list 3 on the stage-3 grid), 'stage2_hw': size after list 2, 'stage3_hw': size after list 3 on
    the stage-3 grid}. ``full_hw``: each image's ActiveArea size.
    """
    try:
        all_lists = metadata.per_image('opcode_lists')
    except (KeyError, AttributeError):
        return None

    def trims(i, tag):
        ol = all_lists[i] if i < len(all_lists) else (all_lists[0] if len(all_lists) == 1 else None)
        scoped = (ol.get(tag) or {}) if isinstance(ol, dict) else {}
        return sorted((o for o in scoped.get(TRIM_BOUNDS_ID, ()) if isinstance(getattr(o, 'data', None), dict)),
                      key=lambda o: o.index or 0)

    per = [{tag: trims(i, tag) for tag in (51008, 51009, 51022)} for i in range(n)]
    if not any(any(p.values()) for p in per):
        return None

    def apply(ops, h, w):
        top = left = 0
        for o in ops:
            t, l, h, w = trim_rect(o.data, h, w)
            top, left = top + t, left + l
        return (top, left), (h, w)

    pages = _stage1_sizes(metadata, n)
    out = []
    for i in range(n):
        H, W = full_hw[i]
        page = pages[i] or (H, W)
        off1 = apply(per[i][51008], *page)[0]
        off2, hw2 = apply(per[i][51009], H, W)
        off3, hw3 = apply(per[i][51022], hw2[0] * scale[0], hw2[1] * scale[1])
        out.append({'off1': off1, 'off2': off2, 'off3': off3, 'stage2_hw': hw2, 'stage3_hw': hw3})
    return out


def _stage1_sizes(metadata: Metadata, n: int) -> List[Optional[Tuple[int, int]]]:
    """Per image (h, w) of the whole raw page (_stage1_height / _stage1_width), None when unknown."""
    try:
        hs, ws = metadata.per_image('_stage1_height'), metadata.per_image('_stage1_width')
    except (KeyError, AttributeError):
        return [None] * n
    out = []
    for i in range(n):
        try:
            h, w = int(hs[i] if i < len(hs) else hs[0]), int(ws[i] if i < len(ws) else ws[0])
            out.append((h, w) if h > 0 and w > 0 else None)
        except (TypeError, ValueError, IndexError):
            out.append(None)
    return out


def trimmed_extents(metadata: Metadata, n: int, lists: Tuple[int, ...],
                    fallback_hw: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    """Per image (h, w) after the TrimBounds of opcode lists ``lists``; None when there are none.

    TrimBounds crops the stage image and moves its origin to the new top-left, so everything after
    it sees a smaller image: demosaic, later opcodes (optical centres and gain-map spacing are
    relative to the image) and the default crop (DefaultCropArea slides inside the trimmed stage-3
    image). Starts from original_height / original_width (the stage-2 size); when ``lists`` holds
    OpcodeList3 the result is on the stage-3 grid (a staggered CFA's doubled axis). Inside an
    opcode-list parent, returns the parent's running sizes (the geometry record's ``running``).
    """
    return Geometry.of(metadata, n).trimmed(lists, fallback_hw)


def original_extents(metadata: Metadata, n: int,
                     fallback_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Per image (h, w) from original_height / original_width, else ``fallback_hw``."""
    return Geometry.of(metadata, n).original(fallback_hw)


def trim_rect(data: Dict, h: int, w: int) -> Tuple[int, int, int, int]:
    """(top, left, new h, new w) of a TrimBounds on an h x w image.

    The DNG SDK rejects the file (ThrowBadFormat) when the rectangle is empty or outside the image;
    so does this.
    """
    t, l, b, r = (int(data[k]) for k in ('top', 'left', 'bottom', 'right'))
    if not (0 <= t < b <= h and 0 <= l < r <= w):
        raise ValueError(f"TrimBounds rectangle (t={t}, l={l}, b={b}, r={r}) is empty or outside the "
                         f"{h} x {w} image; the DNG reference implementation rejects this file")
    return t, l, b - t, r - l


def covers_image(data: Dict, plan) -> bool:
    """True when an opcode's area spans the whole image, or there is nothing to tell apart.

    A crop with no known position cannot be matched against an opcode's area, so such an opcode
    only runs when its area is the whole image.
    """
    if plan is None or plan.placed:
        return True
    return (int(data.get('bottom', plan.full_height)) - int(data.get('top', 0)) >= plan.full_height
            and int(data.get('right', plan.full_width)) - int(data.get('left', 0)) >= plan.full_width)


def pad_stage1(v: torch.Tensor, metadata: Metadata, list_tag: Optional[int],
               pad: int = 2, extents: Optional[List[Tuple[int, int]]] = None) -> torch.Tensor:
    """Pad a (N, 1, H, W) mosaic by ``pad`` pixels as the reference implementation sees it.

    The DNG SDK's bad-pixel opcodes read beyond the processed area with a period-2 repeat
    (``SrcRepeat () == (2, 2)``). For OpcodeList1 the image is the full stage-1 raw, so around an
    ActiveArea crop the neighbours are the real masked pixels, taken from the ``_stage1_halo``
    metadata (constants, not part of the input tensor). The halo is uint16, so ``v`` must be on the
    uint16 scale.

    ``extents``: per image, the (h, w) of its real pixels when ``v`` is a padded batch (a crop's
    window comes from its plan). Each image repeats at its own edge, not at the padding's.
    """
    N, _, H, W = v.shape

    def repeat_index(n: int, total: int) -> torch.Tensor:
        i = torch.arange(-pad, total + pad, device=v.device)
        i = torch.where(i < 0, i % 2, i)
        i = torch.where(i >= n, n - 2 + (i - n) % 2, i)
        return i.clamp(0, total - 1)

    plans = crop_plans(metadata)
    if plans is not None:
        extents = [(p.window.height, p.window.width) for p in plans]
    if extents is None or all(h >= H and w >= W for h, w in extents):
        extents = [(H, W)] * N
        vp = v[:, :, repeat_index(H, H)][:, :, :, repeat_index(W, W)]
    else:
        extents = [(min(h, H), min(w, W)) for h, w in extents]
        vp = torch.cat([v[k:k + 1][:, :, repeat_index(h, H)][:, :, :, repeat_index(w, W)]
                        for k, (h, w) in enumerate(extents)])
    if list_tag != 51008:
        return vp
    try:
        halos = metadata.per_image('_stage1_halo')
    except (KeyError, AttributeError):
        return vp
    if plans is not None:
        return _crop_halo(vp, plans, halos, pad, v.device, v.dtype)
    for i in range(N):
        h = halos[i] if i < len(halos) else None
        eh, ew = extents[i]
        P = h['left'].shape[1] if isinstance(h, dict) else 0
        if not isinstance(h, dict) or P < pad or tuple(h['left'].shape) != (eh, P) \
                or tuple(h['top'].shape) != (P, ew + 2 * P):
            continue   # absent, too narrow, or not this image's ring: keep the repeat
        d = P - pad    # a wider ring than needed: its inner part
        cut = {'top': h['top'][d:, d:d + ew + 2 * pad], 'bottom': h['bottom'][:pad, d:d + ew + 2 * pad],
               'left': h['left'][:, d:], 'right': h['right'][:, :pad]}
        ring = {k: torch.as_tensor(cut[k].astype('float32'), device=v.device, dtype=v.dtype)
                for k in ('top', 'bottom', 'left', 'right')}
        vp[i, 0, :pad, :ew + 2 * pad] = ring['top']
        vp[i, 0, eh + pad:eh + 2 * pad, :ew + 2 * pad] = ring['bottom']
        vp[i, 0, pad:eh + pad, :pad] = ring['left']
        vp[i, 0, pad:eh + pad, ew + pad:ew + 2 * pad] = ring['right']
    return vp


def _crop_halo(vp: torch.Tensor, plans, halos, pad: int, device, dtype) -> torch.Tensor:
    """Write the stage-1 ring on the sides where a crop's window touches the ActiveArea edge.

    On every other side the window continues into real pixels.
    """
    for i, p in enumerate(plans):
        h = halos[i] if i < len(halos) else None
        if not isinstance(h, dict) or not p.placed:
            continue
        r = p.window
        P = h['left'].shape[1]
        if P < pad:
            continue
        d = P - pad   # a wider ring than needed: its inner part
        inner = {'top': h['top'][d:, d:h['top'].shape[1] - d], 'bottom': h['bottom'][:pad, d:h['bottom'].shape[1] - d],
                 'left': h['left'][:, d:], 'right': h['right'][:, :pad]}

        def ring(key, rows, cols):
            return torch.as_tensor(inner[key][rows, cols].astype('float32'), device=device, dtype=dtype)

        across = slice(r.left, r.right + 2 * pad)
        down = slice(r.top, r.bottom)
        if r.top == 0:
            vp[i, 0, :pad, :r.width + 2 * pad] = ring('top', slice(None), across)
        if r.bottom == p.full_height:
            vp[i, 0, r.height + pad:r.height + 2 * pad, :r.width + 2 * pad] = ring('bottom', slice(None), across)
        if r.left == 0:
            vp[i, 0, pad:r.height + pad, :pad] = ring('left', down, slice(None))
        if r.right == p.full_width:
            vp[i, 0, pad:r.height + pad, r.width + pad:r.width + 2 * pad] = ring('right', down, slice(None))
    return vp


class OpcodeListOperations(Stage):
    """Applies the DNG opcodes in one opcode list.

    Subclasses set ``LIST_TAG`` (51008 / 51009 / 51022) and ``SUBMODULE_CLASSES`` (the opcode
    sub-modules that may appear in that list, in application order). Each sub-module is scoped to
    ``LIST_TAG``, reads its opcodes from the scoped metadata in its own ``_forward`` and is a no-op
    when its opcode is absent.
    """

    LIST_TAG: Optional[int] = None
    SUBMODULE_CLASSES: List = []
    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists']

    def __init__(self, trainable: bool = False,
                 mode: Optional[str] = None, softness: float = 1.0,
                 output_space: str = "srgb", soft_tail: Optional[float] = None, **kwargs):
        super().__init__(trainable=trainable, mode=mode, softness=softness,
                         output_space=output_space, soft_tail=soft_tail)
        self.list_tag = self.LIST_TAG
        self.ops = nn.ModuleList([
            cls(trainable=trainable, mode=mode, softness=softness,
                output_space=output_space, soft_tail=soft_tail,
                list_tag=self.LIST_TAG)
            for cls in self.SUBMODULE_CLASSES
        ])

    # FixBadPixelsConstant, FixBadPixelsList: read a 5x5 neighbourhood.
    _NEIGHBOURHOOD_OPCODES = (4, 5)

    # dngVersion_Current of the DNG SDK being matched.
    _SDK_VERSION = (1, 7, 1, 0)

    # The 14 opcodes of the spec (chapter 7).
    _SPEC_OPCODES = frozenset(range(1, 15))

    def is_identity(self, metadata: Metadata) -> bool:
        """True when no image has an opcode in this list (practically every DNG).

        Never for OpcodeList3 with crops: it drops the crop margin (trim_to_stage3).
        """
        if self.LIST_TAG == 51022 and crop_plans(metadata) is not None:
            return False
        try:
            lists = metadata.per_image('opcode_lists')
        except (KeyError, AttributeError):
            return True
        return not any(isinstance(ol, dict) and ol.get(self.LIST_TAG) for ol in lists)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        if self.is_identity(metadata):
            return x
        plans = crop_plans(metadata)
        steps = self._steps(metadata, x.shape[0])
        if plans is not None and self._tracks_rects(steps):
            # Crops through TrimBounds or warps: one opcode at a time, following the planned rectangles.
            return self._forward_tracked(x, metadata, steps, plans)
        if self._plain(metadata, steps):
            # Sub-module run order equals file order here.
            for op in self._ordered_ops(metadata):
                y = op._forward(x, metadata)
                if plans is not None and y is not x and 1 in getattr(op, 'OPCODE_IDS', ()):
                    metadata = after_warp(metadata)
                x = y
        else:
            x, metadata = self._forward_steps(x, metadata, steps)
        if plans is not None and self.LIST_TAG == 51022:
            x = trim_to_stage3(x, metadata, plans, stage_rects(metadata, 51022, len(plans)))
        return x

    _WARP_IDS = (1, 2, 14)

    def _tracks_rects(self, steps: List[List[Tuple[int, object]]]) -> bool:
        """True when crops must follow the image's rectangle opcode by opcode.

        That is when, in any image, a TrimBounds moves the image, a warp runs in OpcodeList1 or 2,
        more than one warp runs, or (OpcodeList3) the images of a batch apply a warp in different
        orders. Otherwise at most one warp, OpcodeList3's, shrinks every crop to its stage-3
        rectangle at once.
        """
        warps = [sum(int(o.id) in self._WARP_IDS for _, o in seq) for seq in steps]
        if any(int(o.id) == TRIM_BOUNDS_ID for seq in steps for _, o in seq) or max(warps, default=0) > 1:
            return True
        if not any(warps):
            return False
        return self.LIST_TAG != 51022 or len({tuple(k for k, _ in self._runs(seq)) for seq in steps}) > 1

    def applied_view(self, metadata: Metadata, hw: Tuple[int, int]) -> Metadata:
        """``metadata`` with this list holding only the opcodes the DNG SDK applies (crop planning)."""
        n = metadata.batch_size
        steps = self._steps(metadata, n)
        if self._plain(metadata, steps):
            return metadata
        return self._scoped(metadata, [[o for _, o in seq] for seq in steps],
                            original_extents(metadata, n, hw))

    def _steps(self, metadata: Metadata, n: int) -> List[List[Tuple[int, object]]]:
        """Per image, the opcodes the DNG SDK applies, in order, as (sub-module index, opcode).

        Rules:
          * an opcode newer than the reader (MinVersion > 1.7.1.0) is skipped when optional; else
            the DNG SDK rejects the file (here: a warning);
          * a no-op (IsNOP: an identity warp, an all-zero vignette) is skipped;
          * an unknown opcode does nothing when optional; else the file is rejected (here: a warning);
          * a spec opcode with no sub-module in this list (e.g. a bad-pixel opcode in list 3, which
            the DNG SDK rejects on the RGB image) is skipped with a warning;
          * WarpRectilinear / WarpFisheye directly after an applied optional WarpRectilinear2 is
            skipped (spec p121; the flag only changes when an opcode is applied).
        Preview-only opcodes (flag bit 1) are applied.
        """
        try:
            lists = metadata.per_image('opcode_lists')
        except (KeyError, AttributeError):
            return [[] for _ in range(n)]
        owner = {oid: k for k, op in enumerate(self.ops) for oid in getattr(op, 'OPCODE_IDS', ())}
        out = []
        for i in range(n):
            ol = lists[i] if i < len(lists) else (lists[0] if len(lists) == 1 else None)
            scoped = (ol or {}).get(self.LIST_TAG) or {} if isinstance(ol, dict) else {}
            ops = sorted((o for v in scoped.values() if isinstance(v, list) for o in v),
                         key=lambda o: getattr(o, 'index', None) or 0)
            seq, after_optional_wr2 = [], False
            for o in ops:
                oid = int(o.id)
                if after_optional_wr2 and oid in (1, 2):
                    continue
                if tuple(getattr(o, 'min_version', (0,))) > self._SDK_VERSION:
                    if not getattr(o, 'optional', False):
                        _warn(type(self).__name__,
                              f"opcode {oid} requires DNG {o.min_version} and is not optional (the DNG reference implementation rejects "
                              "this file); skipped", "re-save the DNG with a newer version tag.", OpcodeWarning)
                    continue
                data = getattr(o, 'data', None)
                if oid in self._SPEC_OPCODES and (not isinstance(data, dict) or
                                                  'parse_error' in data or 'error' in data):
                    _warn(type(self).__name__, f"opcode {oid} in list {self.LIST_TAG} could not be parsed; skipped "
                          "(the DNG reference implementation rejects files with malformed opcodes)",
                          "repair the opcode list in the DNG.", OpcodeWarning)
                    continue
                if self._is_nop(oid, data):
                    continue
                k = owner.get(oid)
                if k is None:
                    if oid in self._SPEC_OPCODES:
                        _warn(type(self).__name__, f"opcode {oid} in opcode list {self.LIST_TAG} is not supported by "
                              "MOD-ISP; skipped", "the output differs from DNG reference implementation where it matters.",
                              OpcodeWarning)
                    elif not getattr(o, 'optional', False):
                        _warn(type(self).__name__, f"unknown opcode {oid} is not optional (the DNG reference implementation rejects this file); "
                              "skipped", "check that the DNG is not corrupt.", OpcodeWarning)
                    after_optional_wr2 = False    # the DNG SDK still runs it, as a no-op
                    continue
                seq.append((k, o))
                after_optional_wr2 = oid == 14 and getattr(o, 'optional', False)
            out.append(seq)
        return out

    @staticmethod
    def _is_nop(oid: int, data: Dict) -> bool:
        """Identity WarpRectilinear(2) planes, all-zero FixVignetteRadial (never for learnable values)."""
        def live(v):
            return isinstance(v, torch.Tensor) and v.requires_grad
        if any(live(v) for v in data.values()) or any(
                live(v) for cs in (data.get('coefficient_sets') or []) for v in cs.values()):
            return False
        if oid in (1, 14):
            sets = data.get('coefficient_sets') or []
            return bool(sets) and all(
                float(cs.get('kr0', 1.0)) == 1.0 and
                all(float(v) == 0.0 for k, v in cs.items()
                    if (k.startswith('kr') and k != 'kr0') or k in ('kt0', 'kt1'))
                for cs in sets)
        if oid == 3:
            return all(float(data.get(f'k{j}', 0.0)) == 0.0 for j in range(5))
        return False

    def _plain(self, metadata: Metadata, steps: List[List[Tuple[int, object]]]) -> bool:
        """True when running sub-modules in run order equals running the opcodes in file order.

        Needs, in every image: no TrimBounds, no warp in OpcodeList1 or 2 (list 1 then runs on the
        whole raw page, list 2 needs the image size), every opcode applied, each sub-module's
        opcodes in one contiguous run, and the same run order in every image.
        """
        try:
            lists = metadata.per_image('opcode_lists')
        except (KeyError, AttributeError):
            return True
        moving = (TRIM_BOUNDS_ID,) if self.LIST_TAG == 51022 else (TRIM_BOUNDS_ID,) + self._WARP_IDS
        orders = set()
        for i, seq in enumerate(steps):
            ol = lists[i] if i < len(lists) else (lists[0] if len(lists) == 1 else None)
            scoped = (ol or {}).get(self.LIST_TAG) or {} if isinstance(ol, dict) else {}
            total = sum(len(v) for v in scoped.values() if isinstance(v, list))
            if len(seq) != total or any(int(o.id) in moving for _, o in seq):
                return False
            runs = [k for j, (k, _) in enumerate(seq) if j == 0 or seq[j - 1][0] != k]
            if len(runs) != len(set(runs)):
                return False
            orders.add(tuple(runs))
        return len({o for o in orders if o}) <= 1

    def _forward_steps(self, x: torch.Tensor, metadata: Metadata,
                       steps: List[List[Tuple[int, object]]],
                       on_frame: bool = False) -> Tuple[torch.Tensor, Metadata]:
        """Apply the opcodes one run at a time, in each image's own file order.

        ``on_frame``: x is already the whole stage-1 raw page (see _forward_stage1_frames). Returns
        the result and ``metadata``; for crops after a warp that is the after_warp view (the tensor
        is then at the requested rectangle).
        """
        n = x.shape[0]
        if self.LIST_TAG == 51008 and not on_frame and any(self._on_page(seq) for seq in steps):
            return self._forward_stage1_frames(x, metadata, steps), metadata
        runs = [self._runs(seq) for seq in steps]
        signatures = {tuple(k for k, _ in r) for r in runs}
        if len(signatures) == 1:
            # Same run order everywhere: one call per run, each image's own opcodes.
            schedule = [(k, [r[j][1] for r in runs]) for j, (k, _) in enumerate(runs[0])]
        else:
            # Each image's runs in turn; the other images have nothing to do in them.
            schedule = [(k, [ops if m == i else [] for m in range(n)])
                        for i, r in enumerate(runs) for k, ops in r]
        extents = list_extents(metadata, n, self.LIST_TAG, tuple(x.shape[-2:]))
        plans = crop_plans(metadata)
        for k, ops in schedule:
            if not any(ops):
                continue
            y = self.ops[k]._forward(x, self._scoped(metadata, ops, extents, page=on_frame))
            if plans is not None and y is not x and 1 in getattr(self.ops[k], 'OPCODE_IDS', ()):
                metadata = after_warp(metadata)
            x = y
            if any(int(o.id) == TRIM_BOUNDS_ID for image_ops in ops for o in image_ops):
                for i, image_ops in enumerate(ops):
                    for o in image_ops:
                        h, w = extents[i]
                        extents[i] = trim_rect(o.data, h, w)[2:]
        return x, metadata

    @staticmethod
    def _runs(seq: List[Tuple[int, object]]) -> List[Tuple[int, List]]:
        """Consecutive opcodes of the same sub-module, as (sub-module index, opcodes)."""
        runs: List[Tuple[int, List]] = []
        for k, o in seq:
            if runs and runs[-1][0] == k:
                runs[-1][1].append(o)
            else:
                runs.append((k, [o]))
        return runs

    def _scoped(self, metadata: Metadata, ops: List[List], extents, page: bool = False) -> Metadata:
        """A view of ``metadata`` in which this list holds only ``ops`` (per image).

        The view also carries the images' current sizes (the geometry record's ``running``) and
        drops the sub-modules' cached parameters, which describe the whole list. ``page``: the
        images are whole stage-1 raw pages (OpcodeList1 with a TrimBounds or warp), whose size the
        opcodes read as _stage1_height / _stage1_width.
        """
        lists = metadata.per_image('opcode_lists')
        n = len(ops)
        scoped_lists = []
        for i in range(n):
            ol = lists[i] if i < len(lists) else (lists[0] if len(lists) == 1 else None)
            ol = dict(ol) if isinstance(ol, dict) else {}
            grouped: Dict[int, List] = {}
            for o in ops[i]:
                grouped.setdefault(int(o.id), []).append(o)
            ol[self.LIST_TAG] = grouped
            scoped_lists.append(ol)
        view = copy.copy(metadata)
        view.tensors = {k: v for k, v in metadata.tensors.items() if not k.startswith(_OPCODE_CACHES)}
        view.tensors['opcode_lists'] = scoped_lists
        view._uniform = dict(getattr(metadata, '_uniform', {}))
        view._uniform['opcode_lists'] = False
        view._list_cache = {}
        view.tensors['_geometry'] = Geometry.of(metadata, n).with_running(extents)
        if page:
            view.tensors['_stage1_height'] = [int(e[0]) for e in extents]
            view.tensors['_stage1_width'] = [int(e[1]) for e in extents]
        return view

    # OpcodeList1 with a TrimBounds or a warp: run the list on the whole raw page.
    def _on_page(self, seq: List[Tuple[int, object]]) -> bool:
        """True when this OpcodeList1 sequence has to run on the whole stage-1 raw page.

        A TrimBounds moves the page's origin; a warp reads (and centres on) the whole page, masked
        pixels included.
        """
        return self.LIST_TAG == 51008 and any(
            int(o.id) == TRIM_BOUNDS_ID or int(o.id) in self._WARP_IDS for _, o in seq)

    def _page_view(self, metadata: Metadata, i: int, n: int, hw: Tuple[int, int],
                   frame=None) -> Metadata:
        """Image i as a 1-image view whose stage-1 image is the whole raw page of size ``hw``.

        ``stage1_8bit``: the page holds 8-bit samples, which the DNG SDK's stage-1 image keeps (an
        opcode's result is pinned to code 255).
        """
        view = _image_view(metadata, i, n)
        view.tensors['stage1_8bit'] = [str(getattr(frame, 'dtype', '')) == 'uint8']
        fh, fw = hw
        view.tensors['active_area'] = [[0, 0, fh, fw]]
        view.tensors['_stage1_height'] = [fh]
        view.tensors['_stage1_width'] = [fw]
        view.tensors['original_height'] = [fh]
        view.tensors['original_width'] = [fw]
        view.tensors['_stage1_halo'] = [None]
        view._list_cache = {}
        return view

    @staticmethod
    def _page_tensor(frame, channels: int, like: torch.Tensor) -> torch.Tensor:
        """The raw page (metadata ``_stage1_frame``) as a (1, C, H, W) tensor on ``like``'s scale.

        Integer pages are uint16 codes (held as code / 65535); a float raw's page is used as is.
        """
        page = frame.astype('float32')
        if frame.dtype.kind in 'ui':
            page = page / 65535.0
        t = torch.as_tensor(page, device=like.device, dtype=like.dtype)
        t = t[None, None] if t.dim() == 2 else t.permute(2, 0, 1)[None]
        return t.expand(1, channels, -1, -1).clone() if t.shape[1] == 1 else t.clone()

    def _page_info(self, metadata: Metadata, i: int, n: int, hw: Tuple[int, int]):
        """(frame or None, (top, left) of the ActiveArea in the page, page (h, w)) of image i.

        The page comes from ``_stage1_frame``; without a masked border (ActiveArea == raw page) the
        input itself is the page.
        """
        frames = metadata.per_image('_stage1_frame') if '_stage1_frame' in metadata else []
        areas = metadata.per_image('active_area') if 'active_area' in metadata else []
        frame = frames[i] if i < len(frames) else None
        a = areas[i] if i < len(areas) else None
        at, al = (int(a[0]), int(a[1])) if a is not None else (0, 0)
        if frame is not None:
            return frame, (at, al), tuple(frame.shape[:2])
        page = _stage1_sizes(metadata, n)[i]
        if (at, al) == (0, 0) and (page is None or tuple(page) == tuple(hw)):
            return None, (0, 0), tuple(hw)
        raise ValueError("A TrimBounds or warp in OpcodeList1 needs the whole raw page, which could "
                         "not be decoded (metadata '_stage1_frame')")

    def _forward_stage1_frames(self, x: torch.Tensor, metadata: Metadata,
                               steps: List[List[Tuple[int, object]]]) -> torch.Tensor:
        """OpcodeList1 on the full stage-1 raw, for images whose list trims or warps it.

        The input is the ActiveArea crop but OpcodeList1 runs on the whole raw page. A warp there
        reads the masked pixels and centres on the page. A TrimBounds moves the page's origin; the
        DNG SDK then linearizes ActiveArea & (trimmed page) at the ActiveArea's old coordinates, so
        the content shifts by the trim offset and stage-2 pixels past the trimmed page are never
        written (zero here). Such an image runs on the raw page (metadata ``_stage1_frame``, input
        pasted over its ActiveArea) and the ActiveArea is read back from the result. Other images
        take the normal path.
        """
        n = x.shape[0]
        outs = []
        extents = original_extents(metadata, n, tuple(x.shape[-2:]))
        for i in range(n):
            xi = x[i:i + 1]
            seq = [steps[i]]
            if not self._on_page(steps[i]):
                outs.append(self._forward_steps(xi, _image_view(metadata, i, n), seq)[0])
                continue
            h, w = extents[i]
            frame, (at, al), page = self._page_info(metadata, i, n, (h, w))
            if frame is None:
                full = xi[:, :, :h, :w]
            else:
                full = self._page_tensor(frame, xi.shape[1], xi)
                full[:, :, at:at + h, al:al + w] = xi[:, :, :h, :w]
            view = self._page_view(metadata, i, n, page, frame)
            full = self._forward_steps(full, view, seq, on_frame=True)[0]
            out = xi.new_zeros(xi.shape)
            oh = max(0, min(at + h, full.shape[-2]) - at)
            ow = max(0, min(al + w, full.shape[-1]) - al)
            out[:, :, :oh, :ow] = full[:, :, at:at + oh, al:al + ow]
            outs.append(out)
        return torch.cat(outs)

    # Crops of a list whose TrimBounds or warps move the image (_tracks_rects)
    def _crop_info(self, metadata: Metadata, ctx) -> Dict:
        """This batch's applied opcodes and whether crops track them (planning; cached per batch)."""
        shared = ctx.shared.setdefault(('opcode_steps', self.LIST_TAG), {})
        if 'steps' not in shared:
            steps = self._steps(metadata, metadata.batch_size)
            shared.update(steps=steps, tracked=self._tracks_rects(steps), cache={})
        return shared

    def _plan_steps(self, rect: Rect, metadata: Metadata, i: int, ctx, info: Dict) -> Rect:
        """Walk image i's opcodes backwards from ``rect`` (the list's output) and record each step.

        Records ctx.steps[LIST_TAG] = {'page', 'in', 'outs', 'final'}: whether the list runs on the
        raw page (OpcodeList1; 'in' and 'outs' are then in page coordinates), the rectangle needed
        at the list's input, the one each warp or TrimBounds outputs (in that step's coordinates),
        and ``rect``. A warp needs the bounding box of its kernels (per warp, so margins of several
        warps add up), a TrimBounds moves the rectangle by its offset, a bad-pixel opcode adds its
        repair window. Returns the rectangle needed from the previous module.
        """
        from ....crops.planner import CropContext
        n = metadata.batch_size
        seq = info['steps'][i]
        page = self._on_page(seq)
        hw = (ctx.full_height, ctx.full_width)
        if page:
            frame, (at, al), size = self._page_info(metadata, i, n, hw)
            view = self._page_view(metadata, i, n, size, frame)
            extent = size
        else:
            at = al = 0
            view = _image_view(metadata, i, n)
            stage = (hw[0] * ctx.scale[0], hw[1] * ctx.scale[1]) if self.LIST_TAG == 51022 else hw
            extent = list_extents(view, 1, self.LIST_TAG, stage)[0]
        extents = [tuple(extent)]
        for _, o in seq:
            extents.append(trim_rect(o.data, *extents[-1])[2:] if int(o.id) == TRIM_BOUNDS_ID else extents[-1])
        need = rect.shifted(at, al).clipped(*extents[-1])
        record = {'page': page, 'in': None, 'outs': None, 'final': rect}
        ctx.steps[self.LIST_TAG] = record
        if need.height <= 0 or need.width <= 0:
            # Only pixels the DNG SDK never writes (past an OpcodeList1 trim): zeros.
            return rect.clipped(*hw) if page else rect
        channels = 3 if self.LIST_TAG == 51022 else ctx.planes
        outs: List[Optional[Rect]] = [None] * len(seq)
        for j in range(len(seq) - 1, -1, -1):
            k, o = seq[j]
            oid = int(o.id)
            outs[j] = need
            if oid == TRIM_BOUNDS_ID:
                t, l = trim_rect(o.data, *extents[j])[:2]
                need = need.shifted(t, l)
            elif oid in self._WARP_IDS:
                scoped = self._scoped(view, [[o]], [extents[j]], page=page)
                need = self.ops[k].source_rect(need, scoped, 0, channels, info['cache'])
            elif oid in self._NEIGHBOURHOOD_OPCODES:
                scoped = self._scoped(view, [[o]], [extents[j]], page=page)
                grown = need.expanded(2).clipped(*extents[j])
                if 5 in getattr(self.ops[k], 'OPCODE_IDS', ()):
                    sub = CropContext(extents[j][0], extents[j][1], planes=ctx.planes, scale=ctx.scale)
                    grown = grown.union(self.ops[k].input_rect(need, scoped, 0, sub))
                need = grown
        record.update({'in': need, 'outs': outs})
        if not page:
            return need
        # The raw window: the ActiveArea part of the page rectangle (the rest is masked pixels).
        window = need.shifted(-at, -al).clipped(*hw)
        return window if window.height > 0 and window.width > 0 else rect.clipped(*hw)

    def _forward_tracked(self, x: torch.Tensor, metadata: Metadata,
                         steps: List[List[Tuple[int, object]]], plans) -> torch.Tensor:
        """Crops through a list whose TrimBounds or warps move the image, one image at a time.

        Each crop follows its plan's step rectangles (_plan_steps). The result is each image's
        output rectangle, top-left in a zero-padded batch: the stage-3 rectangle for OpcodeList3; for
        OpcodeList1 and 2 the plans' windows become the list's output rectangles (TrimBounds
        offsets are in their coordinates).
        """
        n = x.shape[0]
        held = stage_rects(metadata, self.LIST_TAG, n)
        outs, finals, sizes = [], [], []
        for i in range(n):
            rec = (plans[i].steps or {}).get(self.LIST_TAG)
            r = held[i]
            xi = x[i:i + 1, :, :r.height, :r.width]
            if rec is None:
                # No position (input_origin='unknown'): spatial opcodes are skipped.
                seq = steps[i] if plans[i].placed else \
                    [(k, o) for k, o in steps[i] if int(o.id) != TRIM_BOUNDS_ID and int(o.id) not in self._WARP_IDS]
                view = _image_view(metadata, i, n)
                view.tensors['_crop_plans'] = [plans[i]]
                outs.append(self._forward_steps(xi, view, [seq], on_frame=self._on_page(seq))[0] if seq else xi)
                finals.append(r)
                sizes.append((plans[i].full_height, plans[i].full_width))
                continue
            y, final, size = self._run_tracked(xi, metadata, i, n, steps[i], rec, r, plans[i])
            outs.append(y)
            finals.append(final)
            sizes.append(size)
        H, W = max(f.height for f in finals), max(f.width for f in finals)
        if all(o.shape[-2:] == (H, W) for o in outs):
            out = torch.cat(outs)
        else:
            out = x.new_zeros((n, x.shape[1], H, W))
            for i, o in enumerate(outs):
                out[i, :, :o.shape[-2], :o.shape[-1]] = o[0]
        if self.LIST_TAG == 51022:
            return trim_to_stage3(out, metadata, plans, finals)
        if any(f != p.window for f, p in zip(finals, plans)):
            # OpcodeList2's TrimBounds also shrink the image the later modules see.
            metadata.add('_crop_plans', [replace(p, window=f, full_height=int(hw[0]), full_width=int(hw[1]))
                                         for p, f, hw in zip(plans, finals, sizes)])
            for key in _WINDOW_CACHES:
                metadata.tensors.pop(key, None)
        return out

    def _run_tracked(self, x: torch.Tensor, metadata: Metadata, i: int, n: int,
                     seq: List[Tuple[int, object]], rec: Dict, held: Rect, plan):
        """Image i's opcodes on its crop, rectangle by rectangle.

        Returns (tensor, its rectangle, stage image size after the list; for OpcodeList1, whose
        output is stage 2, the ActiveArea size).
        """
        final = rec['final']
        if rec['page']:
            frame, (at, al), size = self._page_info(metadata, i, n, (plan.full_height, plan.full_width))
            view = self._page_view(metadata, i, n, size, frame)
        else:
            at = al = 0
            view = _image_view(metadata, i, n)
            size = None
        cur_rect = rec['in']
        out_size = (plan.full_height, plan.full_width)
        if cur_rect is None:
            return x.new_zeros((1, x.shape[1], final.height, final.width)), final, out_size
        if rec['page'] and frame is not None:
            # The page around the crop, with the crop's own (differentiable) pixels pasted in.
            page = self._page_tensor(frame, x.shape[1], x)
            cur = page[:, :, cur_rect.top:cur_rect.bottom, cur_rect.left:cur_rect.right].clone()
            src = held.shifted(at, al)
            t, l = max(src.top, cur_rect.top), max(src.left, cur_rect.left)
            b, r = min(src.bottom, cur_rect.bottom), min(src.right, cur_rect.right)
            if b > t and r > l:
                cur[:, :, t - cur_rect.top:b - cur_rect.top, l - cur_rect.left:r - cur_rect.left] = \
                    x[:, :, t - src.top:b - src.top, l - src.left:r - src.left]
        else:
            # cur_rect (window plus margin) can reach past the held tensor: pad, never slice negative.
            cur = x.new_zeros((1, x.shape[1], cur_rect.height, cur_rect.width))
            t, l = max(held.top, cur_rect.top), max(held.left, cur_rect.left)
            b, r = min(held.bottom, cur_rect.bottom), min(held.right, cur_rect.right)
            if b > t and r > l:
                cur[:, :, t - cur_rect.top:b - cur_rect.top, l - cur_rect.left:r - cur_rect.left] = \
                    x[:, :, t - held.top:b - held.top, l - held.left:r - held.left]
        extent = tuple(size) if rec['page'] else \
            tuple(list_extents(view, 1, self.LIST_TAG, (plan.full_height, plan.full_width))[0])
        view.tensors['_crop_plans'] = [plan]
        for j, (k, o) in enumerate(seq):
            oid = int(o.id)
            if oid == TRIM_BOUNDS_ID:
                t, l, h, w = trim_rect(o.data, *extent)
                kept = Rect(max(cur_rect.top, t), max(cur_rect.left, l), 0, 0)
                kept = Rect(kept.top, kept.left, max(0, min(cur_rect.bottom, t + h) - kept.top),
                            max(0, min(cur_rect.right, l + w) - kept.left))
                cur = cur[:, :, kept.top - cur_rect.top:kept.bottom - cur_rect.top,
                          kept.left - cur_rect.left:kept.right - cur_rect.left]
                cur_rect, extent = kept.shifted(-t, -l), (h, w)
                continue
            step = self._held_at(self._scoped(view, [[o]], [extent], page=rec['page']), plan, cur_rect, extent)
            if oid in self._WARP_IDS:
                step.crop_warp_rects = ([cur_rect], [rec['outs'][j]])
                cur, cur_rect = self.ops[k]._forward(cur, step), rec['outs'][j]
            else:
                cur = self.ops[k]._forward(cur, step)
        if not rec['page']:
            out_size = extent
        want = final.shifted(at, al)
        if cur_rect.contains(want):
            return cur[:, :, want.top - cur_rect.top:want.bottom - cur_rect.top,
                       want.left - cur_rect.left:want.right - cur_rect.left], final, out_size
        # Past an OpcodeList1 trim: the DNG SDK never writes these pixels (zero).
        out = cur.new_zeros((1, cur.shape[1], want.height, want.width))
        t, l = max(want.top, cur_rect.top), max(want.left, cur_rect.left)
        b, r = min(want.bottom, cur_rect.bottom), min(want.right, cur_rect.right)
        if b > t and r > l:
            out[:, :, t - want.top:b - want.top, l - want.left:r - want.left] = \
                cur[:, :, t - cur_rect.top:b - cur_rect.top, l - cur_rect.left:r - cur_rect.left]
        return out, final, out_size

    @staticmethod
    def _held_at(view: Metadata, plan, rect: Rect, extent: Tuple[int, int]) -> Metadata:
        """``view`` (one image) with its tensor at ``rect`` of an image of size ``extent``.

        Opcodes read their crop position from the plan's window and ``crop_rects``, and the image
        size from the plan.
        """
        view.tensors['_crop_plans'] = [replace(plan, window=rect, stage3=rect, scale=(1, 1),
                                               full_height=int(extent[0]), full_width=int(extent[1]))]
        view.crop_rects = [rect]
        view.crop_after_warp = False
        return view

    def input_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        info = self._crop_info(metadata, ctx)
        if info['tracked']:
            return self._plan_steps(rect, metadata, i, ctx, info)
        lists = metadata.per_image('opcode_lists') if 'opcode_lists' in metadata else []
        ol = lists[i] if i < len(lists) else None
        scoped = (ol or {}).get(self.LIST_TAG, {}) if isinstance(ol, dict) else {}
        if any(k in scoped for k in self._NEIGHBOURHOOD_OPCODES):
            wanted = rect
            rect = rect.expanded(2).clipped(ctx.full_height, ctx.full_width)
            for op in self.ops:
                if 5 in getattr(op, 'OPCODE_IDS', ()):
                    rect = rect.union(op.input_rect(wanted, metadata, i, ctx))
        return rect

    def _ordered_ops(self, metadata: Metadata) -> List[nn.Module]:
        """Sub-modules in the order their opcodes appear in this list.

        The DNG SDK applies a list's opcodes in file order, and order matters (e.g. FixVignetteRadial
        > WarpRectilinear > GainMap vs GainMap > WarpRectilinear in OpcodeList3). Sub-modules run in
        order of the first appearance of any of their OPCODE_IDS. All images of a batch must agree on
        the order; otherwise, or when the opcodes carry no index, the class order is used.
        """
        try:
            lists = metadata.per_image('opcode_lists')
        except (KeyError, AttributeError):
            return list(self.ops)
        orders = set()
        for ol in lists:
            scoped = (ol or {}).get(self.LIST_TAG, {}) if isinstance(ol, dict) else {}
            if not scoped:
                continue    # an empty list must not force the class order on the others
            first = {}
            for oid, ops in scoped.items():
                for o in ops if isinstance(ops, list) else []:
                    idx = getattr(o, 'index', None)
                    if idx is None:
                        return list(self.ops)
                    first[int(oid)] = min(idx, first.get(int(oid), idx))
            ranked = []
            for k, op in enumerate(self.ops):
                ids = [first[i] for i in getattr(op, 'OPCODE_IDS', ()) if i in first]
                ranked.append((min(ids) if ids else 10 ** 9 + k, k))
            orders.add(tuple(k for _, k in sorted(ranked)))
        if len(orders) > 1:
            return list(self.ops)
        return [self.ops[k] for k in orders.pop()] if orders else list(self.ops)


def _image_view(metadata: Metadata, i: int, n: int) -> Metadata:
    """Image ``i`` of an ``n``-image Metadata as a 1-image Metadata (values shared)."""
    def one(v):
        if isinstance(v, torch.Tensor):
            return v[i:i + 1] if v.dim() > 0 and v.shape[0] == n else v
        if isinstance(v, list):
            return [v[i]] if len(v) == n else v
        if isinstance(v, dict):
            return {k: one(t) for k, t in v.items()}
        return v

    view = copy.copy(metadata)
    # stage caches are left out; private fields (registered, '_'-prefixed) are kept
    view.tensors = {k: one(v) for k, v in metadata.tensors.items() if field_kind(k) != 'cache'}
    view._uniform = dict(getattr(metadata, '_uniform', {}))
    view._list_cache = {}
    view._batch_size = 1
    return view
