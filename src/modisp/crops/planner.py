"""Rendering part of an image, with every spatial operation still in place.

A crop renders what the full image would have rendered at those pixels, without
touching the rest of the image. Pass ``crop=`` to any pipeline::

    pipe = StandardPipeline()

    # A DNG and where to look. Only the raw tiles the crop needs are decoded.
    # Same pixels as full_render[:, :, 1000:1512, 2000:2512]
    pipe("a.dng", crop=Crop(top=1000, left=2000, height=512, width=512))

    # Many crops of one image, or one crop per image: one batch either way
    pipe("a.dng", crop=[Crop(0, 0, 512, 512), Crop(800, 3000, 512, 512)])
    pipe(["a.dng", "b.dng"], crop=[Crop(0, 0, 512, 512), Crop(40, 90, 512, 512)])

    # A full raw tensor plus crop locations
    pipe(full_raw, metadata, crop=Crop(1000, 2000, 512, 512))

    # A rectangle of the raw plane instead of the output
    pipe("a.dng", crop=Crop.raw(1000, 2000, 512, 512))

    # A raw crop you already cut out, and where it came from
    pipe(raw_crop, metadata, input_origin=(1000, 2000))

    # A raw crop with no known position: spatial operations are skipped
    pipe(raw_crop, metadata, input_origin="unknown", cfa_phase=(0, 0))

Frames
    ``Crop(t, l, h, w)`` is a rectangle of the rendered image the pipeline
    returns, after DefaultCrop and orientation, so
    ``pipe(path, crop=Crop(t, l, h, w))`` equals
    ``pipe(path)[:, :, t:t + h, l:l + w]``. ``Crop.raw(t, l, h, w)`` is a
    rectangle of the ActiveArea raw plane, the same pixels ``read_raw_visible``
    returns.

How it stays exact
    Going backwards through the pipeline, each module says which rectangle of
    its input it needs for a rectangle of its output (``input_rect``): the warp
    the source pixels of its bicubic kernels, demosaic its neighbours, bad-pixel
    repair its 5x5 window, and so on. The raw window that comes out of that walk
    is what gets decoded. Going forwards, position-dependent modules read their
    absolute coordinates from the ``CropPlan`` instead of assuming they start at
    (0, 0), and the extra margin is dropped as soon as it has been used.

A raw crop that was cut out by hand has no margin. It still renders at the right
position, but pixels whose neighbours fall outside the crop use the nearest
available ones. ``tile_dng`` (modisp.crops.tiles) saves tiles with the margin
included, so those render exactly.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import os
import warnings
import weakref
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch import Tensor

from ..runtime import optimize_runtime
from ..warnings import CropPlanningWarning, warn as _warn
from .geometry import Geometry


class Rect(NamedTuple):
    """A pixel rectangle. Coordinates may be negative during planning."""

    top: int
    left: int
    height: int
    width: int

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def right(self) -> int:
        return self.left + self.width

    def shifted(self, top: int, left: int) -> 'Rect':
        return Rect(self.top + top, self.left + left, self.height, self.width)

    def expanded(self, top: int, left: Optional[int] = None) -> 'Rect':
        left = top if left is None else left
        return Rect(self.top - top, self.left - left, self.height + 2 * top, self.width + 2 * left)

    def clipped(self, height: int, width: int) -> 'Rect':
        t, l = max(self.top, 0), max(self.left, 0)
        return Rect(t, l, max(0, min(self.bottom, height) - t), max(0, min(self.right, width) - l))

    def contains(self, other: 'Rect') -> bool:
        return (self.top <= other.top and self.left <= other.left
                and other.bottom <= self.bottom and other.right <= self.right)

    def union(self, other: 'Rect') -> 'Rect':
        t, l = min(self.top, other.top), min(self.left, other.left)
        return Rect(t, l, max(self.bottom, other.bottom) - t, max(self.right, other.right) - l)


@dataclass(frozen=True)
class Crop:
    """A rectangle of the rendered image: ``Crop(top, left, height, width)``.

    ``pipe(x, meta, crop=Crop(t, l, h, w))`` equals ``pipe(x, meta)[..., t:t + h, l:l + w]``.
    ``Crop.raw(t, l, h, w)`` is a rectangle of the ActiveArea raw plane instead.

    Where a raw input tensor comes from is a call argument, not a crop:
    ``pipe(raw_window, meta, input_origin=(top, left))``, or
    ``input_origin="unknown", cfa_phase=(row, col)`` when the position is not known.
    """

    top: Optional[int]
    left: Optional[int]
    height: Optional[int]
    width: Optional[int]
    # Set by Crop.raw and by the call arguments, never by the constructor.
    frame: str = field(default='output', init=False)
    input_origin: Optional[Tuple[int, int]] = field(default=None, init=False, repr=False)
    placed: bool = field(default=True, init=False, repr=False)
    cfa_phase: Tuple[int, int] = field(default=(0, 0), init=False, repr=False)

    @classmethod
    def raw(cls, top: int, left: int, height: int, width: int) -> 'Crop':
        """A rectangle of the ActiveArea raw plane (the pixels ``read_raw_visible`` returns)."""
        return cls(top, left, height, width)._with(frame='raw')

    def __repr__(self) -> str:
        name = 'Crop.raw' if self.frame == 'raw' else 'Crop'
        return f"{name}({self.top}, {self.left}, {self.height}, {self.width})"

    def _with(self, **fields) -> 'Crop':
        """A copy with internal fields changed (the dataclass is frozen and these are not init fields)."""
        c = Crop(self.top, self.left, self.height, self.width)
        for k in ('frame', 'input_origin', 'placed', 'cfa_phase'):
            object.__setattr__(c, k, fields.get(k, getattr(self, k)))
        return c

    @classmethod
    def _whole_input(cls, origin, cfa_phase=None) -> 'Crop':
        """The crop a raw window input stands for: all of it, at ``origin`` or (``"unknown"``) unplaced."""
        if origin == 'unknown':
            return cls(None, None, None, None)._with(frame='raw', placed=False,
                                                     cfa_phase=tuple(cfa_phase or (0, 0)))
        t, l = origin
        return cls(int(t), int(l), None, None)._with(frame='raw', input_origin=(int(t), int(l)))


def _is_origin(o) -> bool:
    return o == 'unknown' or (isinstance(o, (tuple, list)) and len(o) == 2
                              and all(isinstance(v, int) or hasattr(v, '__index__') for v in o))


def input_origins(input_origin, cfa_phase, n: Optional[int] = None) -> Optional[list]:
    """The call's ``input_origin`` as one entry per image (``n`` images), checked; None when not given.

    ``input_origin`` is ``(top, left)``, ``"unknown"`` or a list of those, one per image.
    """
    if input_origin is None:
        if cfa_phase is not None:
            raise ValueError("cfa_phase goes with input_origin='unknown'")
        return None
    origins = [input_origin] if _is_origin(input_origin) else list(input_origin) \
        if isinstance(input_origin, (list, tuple)) else [input_origin]
    for o in origins:
        if not _is_origin(o):
            raise ValueError(f"input_origin must be (top, left), 'unknown' or a list of those, got {o!r}")
    if cfa_phase is not None and not any(o == 'unknown' for o in origins):
        raise ValueError("cfa_phase goes with input_origin='unknown'; a placed input takes its CFA phase "
                         "from input_origin")
    if n is not None and len(origins) != n:
        if len(origins) != 1:
            raise ValueError(f"Got {len(origins)} input origins for {n} images: pass one, or one per image")
        origins = origins * n
    return origins


@dataclass(frozen=True)
class CropPlan:
    """Where one crop's tensors sit in the image, stage by stage.

    window: raw-plane rectangle held by the input tensor.
    stage3: stage-3 rectangle (demosaiced image) after OpcodeList3, the input
        of DefaultCrop. Equal to the window when nothing needs a margin.
    scale: (rows, cols) demosaic scale; staggered CFAs double one axis.
    render_top, render_left: position of the output in the render frame
        (after DefaultCrop, before orientation).
    out_height, out_width: output size before orientation.
    full_height, full_width: size of the whole raw plane.
    resample: DefaultCrop's resample parameters when the reference implementation would resample.
    steps: None, or the rectangles an opcode list's TrimBounds or warps move the tensor through.
    signature: digest of the pipeline's planning structure (stage classes and
        their caps) the plan was made for; a tile rendered by a pipeline with a
        different signature may lack margin (``pipeline_signature``).
    """

    placed: bool
    window: Rect
    stage3: Rect
    scale: Tuple[int, int] = (1, 1)
    render_top: int = 0
    render_left: int = 0
    out_height: int = 0
    out_width: int = 0
    full_height: int = 0
    full_width: int = 0
    resample: Optional[Dict[str, Any]] = None
    steps: Optional[Dict[int, Dict[str, Any]]] = None
    signature: Optional[str] = None

    @property
    def stage3_input(self) -> Rect:
        """The demosaiced tensor's rectangle: the window on the stage-3 grid."""
        sv, sh = self.scale
        w = self.window
        return Rect(w.top * sv, w.left * sh, w.height * sv, w.width * sh)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'CropPlan':
        d = dict(d)
        d['window'], d['stage3'] = Rect(*d['window']), Rect(*d['stage3'])
        d['scale'] = tuple(d['scale'])
        if d.get('steps'):
            d['steps'] = {int(tag): {k: (Rect(*v) if k in ('in', 'final') else
                                         [None if r is None else Rect(*r) for r in v] if k == 'outs' else v)
                                     for k, v in rec.items()}
                          for tag, rec in d['steps'].items()}
        return cls(**d)


@dataclass
class CropContext:
    """Per-image scratch space for the backward walk over the modules."""

    full_height: int
    full_width: int
    planes: int = 1
    scale: Tuple[int, int] = (1, 1)
    render_hw: Optional[Tuple[int, int]] = None
    resample: Optional[Dict[str, Any]] = None
    warp_taps: Any = None
    shared: Dict[str, Any] = field(default_factory=dict)
    # Only with TrimBounds: (h, w) after OpcodeList2 (stage 2) and after
    # OpcodeList3 (stage-3 grid), and the opcode lists' step rectangles.
    stage2_hw: Optional[Tuple[int, int]] = None
    stage3_hw: Optional[Tuple[int, int]] = None
    steps: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def crop_plans(metadata) -> Optional[List[CropPlan]]:
    """The batch's crop plans, or None for an ordinary full-image batch."""
    tensors = getattr(metadata, 'tensors', None)
    return tensors.get('_crop_plans') if tensors is not None else None


def after_warp(metadata):
    """A view of ``metadata`` for the opcodes that run after the warp.

    The warp shrinks the tensor to the requested rectangle, so the opcodes
    behind it in OpcodeList3 see a different origin than the ones in front of
    it. A shallow copy keeps forward passes free of state.
    """
    view = copy.copy(metadata)
    view.crop_after_warp = True
    return view


def stage_rects(metadata, list_tag: Optional[int], n: int) -> Optional[List[Rect]]:
    """Per-image rectangle of the current tensor, for an opcode list (None = no crops).

    OpcodeList1 and 2 run on the raw window, OpcodeList3 on the demosaiced one.
    """
    plans = crop_plans(metadata)
    if plans is None:
        return None
    held = getattr(metadata, 'crop_rects', None)
    if held is not None:
        return list(held)   # an opcode-list parent tracking the rectangles step by step
    if list_tag != 51022:
        return [p.window for p in plans]
    if getattr(metadata, 'crop_after_warp', False):
        return [p.stage3 for p in plans]
    return [p.stage3_input for p in plans]


def _trim_index(modules) -> int:
    """Position of the stage that drops the crop margin (OpcodeList3): later stages see no margin."""
    from ..modules.standard.post_demosaic_operations import PostDemosaicOperations
    return next((k for k, m in enumerate(modules) if isinstance(m, PostDemosaicOperations)), len(modules))


def _unknown_reach_reason(name: str, module, caps) -> str:
    """Why a stage with no known reach cannot be cropped, and how to tell modisp. A stage that takes metadata
    (``forward(x, meta)``, ``forward(x, meta, state)``, a Stage subclass) is never probed."""
    from ..core.stages import call_kind
    kind = call_kind(module)
    how = (f"to fix it, declare the class attributes `receptive_field = <radius in pixels>` and "
           f"`padding_safe = True/False` (a stage whose output pixel depends only on the same input pixel: "
           f"`receptive_field = 0` and `pointwise = True`), or call pipe.set_caps('{name}', "
           f"receptive_field=<pixels>, padding_safe=<bool>)")
    if kind == 1:
        return f"its receptive field could not be measured (see pipe.caps('{name}').notes); {how}"
    shape = {0: "is a Stage", 2: "takes metadata (forward(x, meta))",
             3: "takes metadata and state (forward(x, meta, state))"}[kind]
    return (f"it {shape}, so its receptive field could not be measured and crops render the full image; "
            f"padded batches also run it one image at a time; {how}")


def crop_unsafe_stages(pipeline) -> List[Tuple[str, str]]:
    """(stage name, reason) for every stage a crop cannot be planned around: global, reach unknown, or a
    neighbourhood read after OpcodeList3 has dropped the crop margin. Library stages plan themselves."""
    from ..core.caps import stage_caps
    modules = list(pipeline._module_list)
    trim = _trim_index(modules)
    out = []
    for k, (name, m) in enumerate(zip(pipeline._module_names, modules)):
        caps = stage_caps(m)
        if caps.has_input_rect and (caps.reach or 0) > 0 and k > trim:
            out.append((name, "it reads neighbouring pixels after post_demosaic_operations dropped the crop margin"))
            continue
        if caps.library or caps.has_input_rect:
            continue
        if caps.scale is not None and abs(caps.scale - 1.0) > 1e-6:
            out.append((name, "it changes the image size, which a crop rectangle cannot follow"))
        elif caps.global_stage:
            out.append((name, "its output depends on the whole image"))
        elif caps.reach is None:
            out.append((name, _unknown_reach_reason(name, m, caps)))
        elif caps.reach > 0 and k > trim:
            out.append((name, "it reads neighbouring pixels after post_demosaic_operations dropped the crop margin"))
    return out


class _Named:
    """names + modules in the shape crop_unsafe_stages reads."""

    def __init__(self, names, modules):
        self._module_names, self._module_list = names, modules


class _Whole:
    """The pipeline a slice was cut from, in the shape the planner reads (names + modules)."""

    def __init__(self, names, modules, key):
        self._module_names, self._module_list, self._key = names, modules, key


_WHOLE: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()   # slice -> its _Whole


def whole_pipeline(pipeline) -> Tuple[Any, int]:
    """(what crops on ``pipeline`` are planned on, position of its first stage there).

    A slice (``pipe[a:b]``, ``pipe.split``) is planned on the stages of the pipeline it was cut from, so a
    crop means the same rectangle of the final image for every slice. Any other pipeline is its own whole.
    """
    before, after = getattr(pipeline, '_outer', ((), ()))
    if not before and not after:
        return pipeline, 0
    names = [n for n, _ in before] + list(pipeline._module_names) + [n for n, _ in after]
    mods = [m for _, m in before] + list(pipeline._module_list) + [m for _, m in after]
    key = tuple(map(id, mods))
    whole = _WHOLE.get(pipeline)
    if whole is None or whole._key != key:
        whole = _WHOLE[pipeline] = _Whole(names, mods, key)
    return whole, len(before)


_PROBED_WARNED = set()

# MODISP_PLAN_EXACT=1 (or the global switch off) plans without descriptors or the plan cache.
def _plan_exact() -> bool:
    return os.environ.get('MODISP_PLAN_EXACT') == '1' or not optimize_runtime()


def _warp_exact() -> bool:
    """Plan warps with the exact source box: MODISP_WARP_EXACT=1 or the global switch off (see WarpRectilinear)."""
    return os.environ.get('MODISP_WARP_EXACT') == '1' or not optimize_runtime()


PLANNER_VERSION = 'c10-1'
_CACHE_SIZE = 256

POINTWISE, STENCIL, GEOMETRIC, OPCODES = 'pointwise', 'stencil', 'geometric', 'opcodes'


class StageGeom(NamedTuple):
    """What the backward walk does at one stage (computed once per pipeline structure from its StageCaps).

    kind: POINTWISE (identity: skipped), STENCIL (expand by ``radius``, a pure integer rule), GEOMETRIC (the
        stage's own ``input_rect``: DefaultCrop, orientation, demosaic, a user stage that plans itself) or
        OPCODES (an opcode-list parent: its ``input_rect`` is an identity for an image with no opcodes, so the
        walk skips it then). A global stage or one with an unknown reach has kind GEOMETRIC with a ``fn`` that
        refuses (crops render the full image instead, see crop_unsafe_stages).
    """

    name: str
    kind: str
    radius: int
    fn: Any


class PlanDescriptor:
    """The planner's per-pipeline view: one StageGeom per stage plus the stage lists of the two walks.

    Valid while ``validity`` (identity, caps reach, scale of every stage, in order) is unchanged; ``Pipeline``
    edits, ``set_caps`` and ``_recheck`` also call ``invalidate_plans``, which drops the descriptor and the
    plan cache with it.
    """

    def __init__(self, pipeline, modules, names, validity):
        from ..core.caps import stage_caps
        from ..modules.standard.default_crop import DefaultCrop
        from ..modules.standard.demosaic import Demosaic
        from ..modules.standard.opcodes.base import OpcodeListOperations
        self.validity = validity
        trim = _trim_index(modules)
        self.dc = next((k for k, m in enumerate(modules) if isinstance(m, DefaultCrop)), None)
        demosaic = next((k for k, m in enumerate(modules) if isinstance(m, Demosaic)), len(modules))
        self.scale_modules = [m for m in modules if hasattr(m, 'crop_scale')]
        unsafe = dict(crop_unsafe_stages(_Named(names, modules)))
        stages = []
        for k, m in enumerate(modules):
            caps = stage_caps(m)
            if caps.has_input_rect and (caps.reach or 0) > 0 and k > trim:    # its margin would never be dropped
                stages.append(StageGeom(names[k], GEOMETRIC, 0, _refuse(names[k], unsafe.get(names[k], 'not crop safe'))))
                continue
            if caps.library or caps.has_input_rect:
                if not caps.has_input_rect:
                    stages.append(StageGeom(names[k], POINTWISE, 0, m.input_rect))   # the base identity
                else:
                    kind = OPCODES if isinstance(m, OpcodeListOperations) else GEOMETRIC
                    stages.append(StageGeom(names[k], kind, 0, m.input_rect))
                continue
            reach = caps.reach
            resizes = caps.scale is not None and abs(caps.scale - 1.0) > 1e-6
            if reach is None or resizes or (reach > 0 and k > trim):
                stages.append(StageGeom(names[k], GEOMETRIC, 0, _refuse(names[k], unsafe.get(names[k], 'not crop safe'))))
                continue
            if reach == 0:
                stages.append(StageGeom(names[k], POINTWISE, 0, _identity_rect))
                continue
            if caps.provenance.get('receptive_field') == 'probed' and id(m) not in _PROBED_WARNED:
                _PROBED_WARNED.add(id(m))
                _warn(names[k], f"crops use its measured receptive field of {reach} px (probed on random inputs); "
                      "a data-dependent stage can reach further",
                      "declare receptive_field on the class or with pipeline.set_caps.", CropPlanningWarning,
                      stacklevel=6)
            before = k < demosaic
            r = reach + reach % 2 if before else reach      # raw grid: keep the window on the CFA period
            stages.append(StageGeom(names[k], STENCIL, r, _stencil_fn(r, before)))
        self.stages = stages
        n = len(modules)
        first_post = (self.dc + 1) if self.dc is not None else 0
        last_pre = (self.dc if self.dc is not None else n) - 1
        walk = lambda lo, hi, skip: tuple(s.fn for s in reversed(stages[lo:hi + 1])
                                          if s.kind != POINTWISE and s.kind not in skip)
        # [post-DefaultCrop walk (output frame -> render frame), pre-DefaultCrop walk (-> raw window)]
        self.walks = {False: (walk(first_post, n - 1, ()), walk(0, last_pre, ())),
                      True: (walk(first_post, n - 1, (OPCODES,)), walk(0, last_pre, (OPCODES,)))}   # no opcodes
        self.exact_walk = (tuple(s.fn for s in reversed(stages[first_post:])),
                           tuple(s.fn for s in reversed(stages[:last_pre + 1])))
        self.signature = _signature(names, modules)


def _refuse(name, why):
    def refuse(rect, metadata, i, ctx):
        raise ValueError(f"Cannot plan a crop through stage '{name}': {why}. Render the full image instead.")
    return refuse


def _identity_rect(rect, metadata, i, ctx):
    return rect


def _stencil_fn(r, before_demosaic):
    def fn(rect, metadata, i, ctx):
        if before_demosaic:
            H, W = ctx.stage2_hw or (ctx.full_height, ctx.full_width)
        else:
            sv, sh = ctx.scale
            H, W = ctx.stage3_hw or (ctx.full_height * sv, ctx.full_width * sh)
        return rect.expanded(r).clipped(H, W)
    return fn


def _signature(names, modules) -> str:
    from ..core.caps import stage_caps
    parts = [PLANNER_VERSION, '1' if _warp_exact() else '']
    for n, m in zip(names, modules):
        c = stage_caps(m)
        parts.append(f"{n}:{type(m).__module__}.{type(m).__qualname__}:{c.receptive_field}:{c.global_stage}:"
                     f"{c.scale}:{c.has_input_rect}")
    return hashlib.sha1('|'.join(parts).encode()).hexdigest()[:16]


def _validity(modules):
    from ..core.caps import stage_caps
    out = []
    for m in modules:
        c = stage_caps(m)
        out.append((id(m), c.receptive_field, c.global_stage, c.scale, c.has_input_rect))
    return tuple(out)


_STATE: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()   # pipeline -> [descriptor, plan cache]


def plan_descriptor(pipeline) -> PlanDescriptor:
    """The pipeline's PlanDescriptor, built once and kept until a stage, a cap or the stage order changes.

    Kept in a weak map, so pickling or copying a pipeline does not carry it.
    """
    modules = list(pipeline._module_list)
    validity = (_validity(modules), _warp_exact())
    entry = _STATE.get(pipeline)
    if entry is not None and entry[0].validity == validity:
        return entry[0]
    desc = PlanDescriptor(pipeline, modules, list(pipeline._module_names), validity)
    _STATE[pipeline] = [desc, collections.OrderedDict()]
    return desc


def _plan_cache(pipeline):
    entry = _STATE.get(pipeline)
    return entry[1] if entry is not None else None


def pipeline_signature(pipeline) -> str:
    """Digest of what crop planning depends on in the pipeline (stage classes, reach, scale, own input_rect)."""
    return plan_descriptor(pipeline).signature


def invalidate_plans(pipeline) -> None:
    """Drop a pipeline's descriptor and plan cache. Pipeline edits, ``set_caps`` and ``_recheck`` call this; call it
    yourself after changing a stage's geometry attributes in place."""
    _STATE.pop(pipeline, None)


GEOMETRY_KEYS = ('active_area', 'default_crop_origin', 'default_crop_size', 'default_scale', 'orientation',
                 'cfa_pattern', 'cfa_plane_color', 'cfa_layout', 'cfa_repeat_pattern_dim', 'cfa_samples_per_pixel', 'color_channels',
                 'black_level', 'original_height', 'original_width', 'stage1_8bit', '_stage1_frame', '_stage1_halo',
                 '_stage1_height', '_stage1_width', 'stage3_black_level', 'pixel_aspect_ratio',
                 '_pixel_aspect_ratio_stage2', 'opcode_lists')

_DIGESTS: 'collections.OrderedDict[int, Tuple[Any, bytes]]' = collections.OrderedDict()


def _feed(h, o, depth=0) -> None:
    """Feed a metadata value (tensor, array, dict, list, Opcode, scalar) into a hash, deterministically."""
    import numpy as np
    if isinstance(o, torch.Tensor):
        o = o.detach().cpu().numpy()
    if isinstance(o, np.ndarray):
        h.update(f"A{o.dtype}{o.shape}".encode())
        h.update(np.ascontiguousarray(o).tobytes())
    elif isinstance(o, dict):
        h.update(b'D')
        for k in sorted(o, key=repr):
            h.update(repr(k).encode())
            _feed(h, o[k], depth + 1)
    elif isinstance(o, (list, tuple)):
        h.update(b'L%d' % len(o))
        for v in o:
            _feed(h, v, depth + 1)
    elif hasattr(o, '__dict__') and depth < 8:
        h.update(type(o).__name__.encode())
        _feed(h, vars(o), depth + 1)
    else:
        h.update(repr(o).encode())


def _value_digest(value) -> bytes:
    """Content digest of one image's value of a list-typed field, memoised on the object (kept alive by the memo)."""
    hit = _DIGESTS.get(id(value))
    if hit is not None and hit[0] is value:
        return hit[1]
    h = hashlib.blake2b(digest_size=16)
    _feed(h, value)
    d = h.digest()
    _DIGESTS[id(value)] = (value, d)
    if len(_DIGESTS) > 64:
        _DIGESTS.popitem(last=False)
    return d


def _has_opcodes(ol) -> bool:
    if not ol:
        return False
    if isinstance(ol, dict):
        return any(len(ops) for scoped in ol.values() if isinstance(scoped, dict) for ops in scoped.values())
    return True


def geometry_key(metadata, n: int):
    """(key, no_opcodes) for a batch: a hashable summary of every metadata field planning reads, per image.

    ``no_opcodes`` is True when no image has an opcode in any list: the walk then skips the opcode-list stages
    and TrimBounds geometry (pure integer arithmetic). Returns (None, False) when the batch cannot be summarised.
    """
    try:
        tensors = metadata.tensors
        shared, per = [], [[] for _ in range(n)]
        no_opcodes = True
        for key in GEOMETRY_KEYS:
            v = tensors.get(key)
            if v is None:
                continue
            uniform = metadata.is_uniform(key)
            if isinstance(v, torch.Tensor):
                a = v.detach().cpu().contiguous().numpy()
                if uniform or a.shape[0] == 1:
                    shared.append((key, a.dtype.str, a.shape[1:], a[0].tobytes()))
                else:
                    for i in range(n):
                        per[i].append((key, a.dtype.str, a[i].tobytes()))
                continue
            values = metadata.per_image(key)
            if key == 'opcode_lists':
                no_opcodes = not any(_has_opcodes(ol) for ol in (values[:1] if uniform else values))
            if uniform:
                shared.append((key, _value_digest(values[0])))
            else:
                for i in range(n):
                    per[i].append((key, _value_digest(values[i])))
        return (tuple(shared), tuple(tuple(p) for p in per)), no_opcodes
    except Exception:
        return None, False


def plan_crops(pipeline, metadata, crops: Sequence[Crop], full_hw: Sequence[Tuple[int, int]],
               input_hw: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
               planes: int = 1, contexts: bool = True) -> Tuple[List[CropPlan], List[CropContext]]:
    """Walk the pipeline backwards, once per crop, into CropPlans.

    Args:
        pipeline: the Pipeline that will render the crops.
        metadata: encoded Metadata with one entry per crop.
        crops: one Crop per batch entry.
        full_hw: (height, width) of each entry's whole raw plane.
        input_hw: extent of a tensor input that already is a window, per entry
            (None where the window is free to be chosen here).
        planes: raw plane count.
        contexts: also return the per-image CropContexts (the walk's scratch space). Pass False when only the plans
            are used: such a call is answered from the pipeline's plan cache when this batch (images' geometry,
            crops, pipeline structure) was planned before.
    """
    exact = _plan_exact()
    desc = None if exact else plan_descriptor(pipeline)
    n = len(crops)
    key, no_opcodes = (None, False)
    cache = None
    if desc is not None:
        key, no_opcodes = geometry_key(metadata, n)
        if (not contexts and key is not None and all(c.placed and c.input_origin is None for c in crops)
                and all(g is None for g in (input_hw or ()))):
            cache = _plan_cache(pipeline)
            ckey = (key, tuple(crops), tuple(map(tuple, full_hw)), planes)
            hit = cache.get(ckey) if cache is not None else None
            if hit is not None:
                cache.move_to_end(ckey)
                return list(hit), []
    plans, ctxs = _plan_walk(pipeline, desc, metadata, crops, full_hw, input_hw, planes, no_opcodes)
    if cache is not None:
        cache[ckey] = tuple(plans)
        if len(cache) > _CACHE_SIZE:
            cache.popitem(last=False)
    return plans, ctxs


def _plan_walk(pipeline, desc, metadata, crops, full_hw, input_hw, planes, no_opcodes):
    from ..modules.standard.opcodes.base import trim_geometry

    modules = list(pipeline._module_list)
    if desc is None:      # the exact per-call walk: a function per stage, built here
        post_walk, pre_walk = PlanDescriptor(pipeline, modules, list(pipeline._module_names), None).exact_walk
        dc, scale_modules, signature = _dc_index(modules), [m for m in modules if hasattr(m, 'crop_scale')], None
    else:
        post_walk, pre_walk = desc.walks[no_opcodes]
        dc, scale_modules, signature = desc.dc, desc.scale_modules, desc.signature
    shared: Dict[str, Any] = {}
    scale = (1, 1)
    for m in scale_modules:
        scale = m.crop_scale(metadata)
    # None unless an opcode list has a TrimBounds (it moves and shrinks the image).
    trims = None if no_opcodes else trim_geometry(metadata, len(crops), full_hw, scale)
    plans, contexts = [], []
    for i, crop in enumerate(crops):
        H, W = full_hw[i]
        given = input_hw[i] if input_hw is not None else None
        ctx = CropContext(H, W, planes=planes, scale=scale, shared=shared)
        if trims is not None:
            ctx.stage2_hw, ctx.stage3_hw = trims[i]['stage2_hw'], trims[i]['stage3_hw']
        contexts.append(ctx)

        if not crop.placed:
            h, w = given
            phase = Rect(crop.cfa_phase[0], crop.cfa_phase[1], h, w)
            plans.append(CropPlan(False, phase, phase, out_height=h, out_width=w,
                                  full_height=H, full_width=W, signature=signature))
            continue

        rect = _requested_rect(crop, given)
        sv, sh = scale
        if crop.frame == 'raw':
            if not Rect(0, 0, H, W).contains(rect):
                raise ValueError(f"Crop {tuple(rect)} is outside the raw image ({H}, {W})")
            if trims is not None:
                rect = _raw_to_stage3(rect, trims[i], scale)
            else:
                rect = Rect(rect.top * sv, rect.left * sh, rect.height * sv, rect.width * sh)
            if dc is not None:
                rect = modules[dc].render_rect(rect, metadata, i, ctx)
        else:
            ctx.render_hw = (modules[dc].render_hw(metadata, i, ctx) if dc is not None
                             else ctx.stage3_hw or (H * sv, W * sh))
            for fn in post_walk:
                rect = fn(rect, metadata, i, ctx)
            if not Rect(0, 0, *ctx.render_hw).contains(rect):
                out_hw = _oriented_hw(modules, metadata, i, ctx.render_hw)
                raise ValueError(f"Crop (top, left, height, width) = "
                                 f"{(crop.top, crop.left, crop.height, crop.width)} is outside the "
                                 f"{out_hw[0]}×{out_hw[1]} rendered output")

        render = rect
        if dc is not None:
            rect = modules[dc].input_rect(rect, metadata, i, ctx)
        stage3 = rect
        for fn in pre_walk:
            rect = fn(rect, metadata, i, ctx)

        if crop.input_origin is not None:
            # The window is what the caller handed in, margin or not.
            window = Rect(crop.input_origin[0], crop.input_origin[1], given[0], given[1])
            if not window.contains(rect):
                _warn("crop planner", "a raw crop was passed without a margin, so pixels whose neighbours fall outside it "
                      "use the nearest available ones", "tile_dng() saves tiles with the margin included.",
                      CropPlanningWarning, stacklevel=4)
        else:
            window = rect
        plans.append(CropPlan(True, window, stage3, ctx.scale, render.top, render.left,
                              render.height, render.width, H, W, ctx.resample, dict(ctx.steps) or None,
                              signature))
    return plans, contexts


def _oriented_hw(modules, metadata, i: int, render_hw: Tuple[int, int]) -> Tuple[int, int]:
    """Size of the output of image ``i`` (the render frame, with height and width swapped for orientations 5-8).
    For error messages only."""
    from ..modules.standard.orientation_flip import Orientation
    flip = next((m for m in modules if isinstance(m, Orientation)), None)
    if flip is not None and flip._extract_orientations(metadata, i + 1)[i] in (5, 6, 7, 8):
        return render_hw[1], render_hw[0]
    return render_hw


def _dc_index(modules):
    from ..modules.standard.default_crop import DefaultCrop
    return next((k for k, m in enumerate(modules) if isinstance(m, DefaultCrop)), None)


def render_to_output_rect(rect: Tuple[int, int, int, int], orientation: int,
                          render_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """A rectangle of the render frame (before the EXIF orientation) in the oriented output: the inverse
    of ``Orientation.input_rect``."""
    rt, rl, rh, rw = rect
    H, W = render_hw
    return {
        2: (rt, W - rl - rw, rh, rw),
        3: (H - rt - rh, W - rl - rw, rh, rw),
        4: (H - rt - rh, rl, rh, rw),
        5: (rl, rt, rw, rh),
        6: (rl, H - rt - rh, rw, rh),
        7: (W - rl - rw, H - rt - rh, rw, rh),
        8: (W - rl - rw, rt, rw, rh),
    }.get(orientation, (rt, rl, rh, rw))


def _raw_to_stage3(rect: Rect, trim: Dict[str, Any], scale: Tuple[int, int]) -> Rect:
    """A raw-plane rectangle on the stage-3 grid when TrimBounds moved the image.

    The pixels a TrimBounds keeps move up and left by its offset (OpcodeList1:
    the content shifts under the ActiveArea; lists 2 and 3: the image origin
    moves), so raw (r, c) renders at stage 3 ((r - off1 - off2) * scale -
    off3). Pixels the trims remove are not rendered.
    """
    sv, sh = scale
    (t1, l1), (t2, l2), (t3, l3) = trim['off1'], trim['off2'], trim['off3']
    r = rect.shifted(-t1 - t2, -l1 - l2).clipped(*trim['stage2_hw'])
    r = Rect(r.top * sv - t3, r.left * sh - l3, r.height * sv, r.width * sh).clipped(*trim['stage3_hw'])
    if r.height <= 0 or r.width <= 0:
        raise ValueError(f"Crop {tuple(rect)} only holds raw pixels that a TrimBounds opcode removes")
    return r


def _requested_rect(crop: Crop, given: Optional[Tuple[int, int]]) -> Rect:
    if crop.height is None or crop.width is None:
        if given is None:
            raise ValueError("Crop needs a height and width unless the input tensor is the crop")
        return Rect(crop.top, crop.left, given[0], given[1])
    if crop.height <= 0 or crop.width <= 0:
        raise ValueError(f"Crop height and width must be positive, got {crop.height}, {crop.width}")
    return Rect(crop.top, crop.left, crop.height, crop.width)


def extend_edges(x: Tensor, extents: Sequence[Tuple[int, int]]) -> Tensor:
    """Replicate each image's own edge, keeping CFA phase, into the batch padding.

    Reads past a padded image's extent then see what they would see alone. Two
    lines are enough: every neighbourhood before demosaic reaches at most 2.
    """
    H, W = x.shape[-2:]
    if all(h == H and w == W for h, w in extents):
        return x
    x = x.clone()
    for i, (h, w) in enumerate(extents):
        for k in range(2):
            if w + k < W:
                x[i, :, :, w + k] = x[i, :, :, w - 2 + (k % 2)]
        for k in range(2):
            if h + k < H:
                x[i, :, h + k, :] = x[i, :, h - 2 + (k % 2), :]
    return x


def trim_to_stage3(x: Tensor, metadata, plans: List[CropPlan], rects: List[Rect]) -> Tensor:
    """Drop the margin: cut each image of ``x`` (held at ``rects``) to its plan's stage-3 rect."""
    offsets = [(p.stage3.top - r.top, p.stage3.left - r.left) for p, r in zip(plans, rects)]
    sizes = [(p.stage3.height, p.stage3.width) for p in plans]
    H, W = max(h for h, _ in sizes), max(w for _, w in sizes)
    Geometry.ensure(metadata, len(sizes)).set_output_sizes(sizes)
    if len(set(sizes)) == 1:
        if len(set(offsets)) == 1:
            t, l = offsets[0]
            return x[:, :, t:t + H, l:l + W]
        return torch.stack([x[i, :, t:t + H, l:l + W] for i, (t, l) in enumerate(offsets)])
    out = x.new_zeros((x.shape[0], x.shape[1], H, W))
    for i, ((t, l), (h, w)) in enumerate(zip(offsets, sizes)):
        out[i, :, :h, :w] = x[i, :, t:t + h, l:l + w]
    return out
