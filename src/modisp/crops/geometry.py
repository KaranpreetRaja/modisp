"""The geometry record: where each image of one pipeline call sits, and how much of its tensor is real.

One ``Geometry`` is made at the start of a call (``Pipeline._forward_loaded``) and stored in the call's
metadata under ``'_geometry'``. Every stage reads it with ``Geometry.of(metadata, n)``. It holds, per image:

* the valid extent of the tensor the call starts with (``input_extents``: the crop window, the size after
  TrimBounds, or ``original_height`` / ``original_width``) and after DefaultCrop and Orientation
  (``out_hw``, what ``Pipeline`` cuts the padded output to),
* the offsets: ``sensor_origin`` (the ActiveArea corner in the sensor frame), ``crop_origin`` (the corner of
  the user crop's raw window), ``default_crop_origin`` (the origin DefaultCrop applied, once it ran).

Without a stored record (a stage called on its own) ``Geometry.of`` builds one from the metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, List, Optional, Sequence, Tuple

import torch

KEY = '_geometry'
_TRANSPOSING = (5, 6, 7, 8)

HW = Tuple[int, int]


@dataclass
class ImageGeometry:
    """One image of the call. ``None`` means not known / not set yet."""

    raw_hw: Tuple[Optional[int], Optional[int]] = (None, None)   # original_height, original_width
    trims: Tuple[Tuple[int, dict], ...] = ()      # (opcode list tag, TrimBounds data) of lists 2 and 3, in order
    scale: HW = (1, 1)                            # stage-2 to stage-3 factor (staggered CFAs)
    window: Optional[Tuple[int, int, int, int]] = None   # user crop: raw-plane (top, left, height, width)
    sensor_origin: HW = (0, 0)                    # ActiveArea (top, left) in the sensor frame
    crop_origin: HW = (0, 0)                      # (top, left) of the user crop's window in the raw plane
    default_crop_origin: Optional[HW] = None      # (top, left) DefaultCrop applied
    out_hw: Optional[HW] = None                   # valid output size after DefaultCrop / Orientation


@dataclass
class Geometry:
    """The per-call record: one ``ImageGeometry`` per image of the batch."""

    images: List[ImageGeometry] = field(default_factory=list)
    running: Optional[List[HW]] = None   # inside an opcode list: the sizes its opcodes see (TrimBounds update them)
    plans_ref: Any = field(default=None, repr=False, compare=False)   # the '_crop_plans' list the windows came from

    def __len__(self) -> int:
        return len(self.images)

    @classmethod
    def build(cls, metadata, n: int) -> 'Geometry':
        """The record for ``n`` images described by ``metadata``."""
        from ..modules.standard.opcodes.base import TRIM_BOUNDS_ID, stage3_scales
        from .planner import crop_plans

        def listed(key):
            try:
                return metadata.per_image(key)
            except (KeyError, AttributeError):
                return []

        def number(v):
            if isinstance(v, torch.Tensor):
                v = v.reshape(-1)[0].item() if v.numel() else None
            try:
                v = int(v) if v else None
            except (TypeError, ValueError):
                v = None
            return v if v is not None and v > 0 else None

        heights, widths = listed('original_height'), listed('original_width')
        opcode_lists, areas = listed('opcode_lists'), listed('active_area')
        plans = crop_plans(metadata)
        scales = stage3_scales(metadata, n)

        def at(vals, i):
            return vals[i] if i < len(vals) else (vals[0] if len(vals) == 1 else None)

        images = []
        for i in range(n):
            trims = []
            ol = opcode_lists[i] if i < len(opcode_lists) else None
            if isinstance(ol, dict):
                for tag in (51009, 51022):
                    scoped = ol.get(tag) or {}
                    trims.extend((tag, o.data) for o in sorted(
                        (o for o in scoped.get(TRIM_BOUNDS_ID, ()) if isinstance(getattr(o, 'data', None), dict)),
                        key=lambda o: o.index or 0))
            try:
                a = areas[i] if i < len(areas) else None
                sensor = (int(a[0]), int(a[1]))
            except (TypeError, ValueError, IndexError):
                sensor = (0, 0)
            window = crop = None
            if plans is not None and i < len(plans):
                w = plans[i].window
                window, crop = (w.top, w.left, w.height, w.width), (w.top, w.left)
            images.append(ImageGeometry(
                raw_hw=(number(at(heights, i)), number(at(widths, i))), trims=tuple(trims), scale=scales[i],
                window=window, sensor_origin=sensor, crop_origin=crop or (0, 0)))
        return cls(images, plans_ref=plans)

    @classmethod
    def of(cls, metadata, n: int) -> 'Geometry':
        """The call's record, or (stage called on its own) one built from ``metadata`` for this read."""
        tensors = getattr(metadata, 'tensors', None)
        stored = tensors.get(KEY) if tensors is not None else None
        if stored is None or len(stored) != n:
            return cls.build(metadata, n)
        plans = tensors.get('_crop_plans')
        if plans is not stored.plans_ref:    # the opcode lists replace the plans' windows as they move the image
            fresh = cls.build(metadata, n)
            images = [replace(g, window=f.window, crop_origin=f.crop_origin) for g, f in zip(stored.images, fresh.images)]
            return Geometry(images, stored.running, plans)
        return stored

    @classmethod
    def ensure(cls, metadata, n: int) -> 'Geometry':
        """Like ``of``, but stores a built record in ``metadata`` so that writes to it are kept."""
        geom = cls.of(metadata, n)
        if metadata.tensors.get(KEY) is not geom:
            metadata.add(KEY, geom, uniform=False)
        return geom

    def select(self, i: int) -> 'Geometry':
        """The record of image ``i`` alone (a copy: a stage run on that image alone cannot write back)."""
        return Geometry([replace(self.images[i])], None if self.running is None else [self.running[i]],
                        self.plans_ref)

    def with_running(self, extents: Sequence[HW]) -> 'Geometry':
        """A view for an opcode list whose images are currently ``extents`` big."""
        return Geometry(self.images, [tuple(e) for e in extents], self.plans_ref)

    def original(self, fallback: HW) -> List[HW]:
        """Per image (h, w) from original_height / original_width, else ``fallback``."""
        return [(g.raw_hw[0] or fallback[0], g.raw_hw[1] or fallback[1]) for g in self.images]

    def trimmed(self, lists: Tuple[int, ...], fallback: HW) -> Optional[List[HW]]:
        """Per image (h, w) after the TrimBounds of opcode lists ``lists``; None when there are none.

        Starts from the original size; with OpcodeList3 in
        ``lists`` the result is on the stage-3 grid (a staggered CFA's doubled axis). Inside an opcode list the
        running sizes are returned.
        """
        from ..modules.standard.opcodes.base import trim_rect
        if self.running is not None:
            return list(self.running)
        if not lists:
            return None
        per = [[(t, d) for t, d in g.trims if t in lists] for g in self.images]
        if not any(per):
            return None
        stage3 = 51022 in lists
        out = []
        for g, ops, (h, w) in zip(self.images, per, self.original(fallback)):
            scaled = False
            for tag, data in ops:
                if tag == 51022 and not scaled:
                    h, w, scaled = h * g.scale[0], w * g.scale[1], True
                h, w = trim_rect(data, h, w)[2:]
            if stage3 and not scaled:
                h, w = h * g.scale[0], w * g.scale[1]
            out.append((h, w))
        return out

    def input_extents(self, H: int, W: int) -> List[HW]:
        """Per image (h, w) of the real pixels in the input tensor, padded to (H, W)."""
        if self.images and all(g.window is not None for g in self.images):
            return [(g.window[2], g.window[3]) for g in self.images]
        trimmed = self.trimmed((51009,), (H, W))
        if trimmed is not None:
            return [(min(h, H), min(w, W)) for h, w in trimmed]
        return [(min(g.raw_hw[0], H) if g.raw_hw[0] else H, min(g.raw_hw[1], W) if g.raw_hw[1] else W)
                for g in self.images]

    def output_sizes(self, n: Optional[int] = None) -> Optional[List[HW]]:
        """Per image (h, w) the output is cut to once DefaultCrop / Orientation ran; None before."""
        if not self.images or any(g.out_hw is None for g in self.images):
            return None
        sizes = [g.out_hw for g in self.images]
        return sizes * n if n and len(sizes) == 1 and n > 1 else sizes

    def set_output_sizes(self, sizes: Sequence[HW]) -> None:
        for g, (h, w) in zip(self.images, sizes):
            g.out_hw = (int(h), int(w))

    def transpose_output_sizes(self, orientations: Sequence[int]) -> None:
        """Orientation: orientations 5-8 swap an image's output height and width."""
        for g, o in zip(self.images, orientations):
            if g.out_hw is not None and o in _TRANSPOSING:
                g.out_hw = (g.out_hw[1], g.out_hw[0])


def begin_call(metadata, n: int) -> Geometry:
    """Make the call's record and store it in ``metadata`` (and in its per-stage views)."""
    geom = Geometry.build(metadata, n)
    entry = metadata.tensors.get('_crop_entry_sizes')
    if entry is not None:       # a slice that starts after post_demosaic_operations: the sizes recorded before it
        geom.set_output_sizes(entry)
    _store(metadata, geom)
    return geom


def end_call(metadata) -> None:
    """Drop the call's record: it describes this call only."""
    _store(metadata, None)


def _store(metadata, geom: Optional[Geometry]) -> None:
    for m in (metadata, *getattr(metadata, '__dict__', {}).get('_stage_views', {}).values()):
        if geom is None:
            m.tensors.pop(KEY, None)
            m._uniform.pop(KEY, None)
        else:
            m.add(KEY, geom, uniform=False)
