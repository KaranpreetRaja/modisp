"""Turning ``pipeline(images, crop=...)`` into an ordinary forward pass on raw windows."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import warnings

import torch
from torch import Tensor

from .planner import (Crop, CropPlan, Rect, input_origins, crop_unsafe_stages, plan_crops, render_to_output_rect,
                      whole_pipeline)


def render_crops(pipeline, images, metadata, crop, input_origin=None, cfa_phase=None, **run_kwargs):
    """Render ``crop`` of ``images``; see modisp.crops.planner for the accepted forms.

    ``input_origin`` says where raw window inputs sit in the raw plane (``"unknown"``: nowhere known).
    Without a crop the whole window is rendered.
    """
    from ..core.base import _coerce_images, _is_tile_input
    if _is_tile_input(images):
        return _render_tiles(pipeline, images, run_kwargs)

    sources = _as_sources(_coerce_images(images))
    whole, start = whole_pipeline(pipeline)
    if start > 0 and any(isinstance(s, str) for s in sources):
        raise ValueError(f"This pipeline starts at stage '{pipeline._module_names[0]}' of the pipeline it was cut "
                         "from: with a crop its input is the output of the stages before it, not a DNG file")
    origins = input_origins(input_origin, cfa_phase, len(sources))
    if origins is not None and any(isinstance(s, str) for s in sources):
        raise ValueError("input_origin describes a raw tensor cut from an image; a DNG path is the whole image")
    if crop is None:
        requests = [(s, Crop._whole_input(origins[s], cfa_phase)) for s in range(len(sources))]
    else:
        requests = _pair_requests(len(sources), crop)
        if origins is not None:
            if any(o == 'unknown' for o in origins):
                raise ValueError("A crop needs to know where the input sits: with input_origin='unknown' the "
                                 "whole input is rendered, so leave crop out")
            requests = [(s, c._with(input_origin=(int(origins[s][0]), int(origins[s][1]))))
                        for s, c in requests]
    meta_obj = None
    if hasattr(metadata, '_resolve'):
        # Plan from the per-image source values, render with the resolved view so gradients reach its fields.
        meta_obj = metadata._resolve()
        if meta_obj._sources is None:
            raise TypeError("Crops take a Metadata only when it was read from files "
                            "(modisp.read_metadata / load_raw / Metadata.from_dict)")
        if meta_obj.batch_size == 1 and len(sources) > 1:
            meta_obj = meta_obj.select([0] * len(sources))
        if meta_obj.batch_size != len(sources):
            raise ValueError(f"Metadata of {meta_obj.batch_size} images for {len(sources)} images")
        metadata = list(meta_obj._sources)
    metas = _source_metadata(pipeline, sources, metadata, run_kwargs.get('num_workers'))
    planes = [_plane_count(s) for s in sources]

    # Raws with different plane counts or CFA layouts cannot share a demosaic.
    groups: Dict[int, List[int]] = {}
    for k, (s, _) in enumerate(requests):
        groups.setdefault(planes[s], []).append(k)
    if len(groups) == 1:
        return _render_group(pipeline, sources, metas, requests, planes, run_kwargs, meta_obj)

    _require_tensors_only(run_kwargs)
    results: List[Optional[Tensor]] = [None] * len(requests)
    for idx in groups.values():
        out = _render_group(pipeline, sources, metas, [requests[k] for k in idx], planes, run_kwargs, meta_obj)
        for k, y in zip(idx, _per_image(out)):
            results[k] = y
    return results


def _render_group(pipeline, sources, metas, requests, planes, run_kwargs, meta_obj=None):
    from ..modules.standard.demosaic import Demosaic

    device = pipeline._device()
    if meta_obj is not None:
        mb = pipeline._with_overrides(meta_obj.select([s for s, _ in requests])).to(device)
    else:
        mb = pipeline._get_metadata_batch([metas[s] for s, _ in requests], device=device)
    n = len(requests)
    cfa = Demosaic.cfa_group_ids(mb, n)
    if len(set(cfa)) > 1:
        _require_tensors_only(run_kwargs)
        results: List[Optional[Tensor]] = [None] * n
        for g in sorted(set(cfa)):
            idx = [k for k in range(n) if cfa[k] == g]
            out = _render_group(pipeline, sources, metas, [requests[k] for k in idx], planes, run_kwargs,
                                meta_obj)
            for k, y in zip(idx, _per_image(out)):
                results[k] = y
        return results

    whole, start = whole_pipeline(pipeline)
    if whole is not pipeline:
        return _render_slice(pipeline, whole, start, sources, metas, requests, planes, run_kwargs, meta_obj, mb,
                             device)

    full_hw, given = _raw_sizes(sources, metas, requests)
    crops = [c for _, c in requests]
    unsafe = crop_unsafe_stages(pipeline)
    # The planner places windows through OpcodeList3 and cuts the margin off in DefaultCrop; a pipeline
    # without either renders in full and the crop is cut from that.
    if not _has_opcode_list3(pipeline):
        unsafe = unsafe + [("post_demosaic_operations", _MISSING)]
    if not _has_default_crop(pipeline):
        unsafe = unsafe + [("default_crop", _MISSING)]
    if unsafe and all(g is None for g in given):
        return _render_full_then_crop(pipeline, sources, metas, requests, planes, run_kwargs, meta_obj, mb,
                                      full_hw, unsafe)
    _require_opcode_list3(pipeline, mb)
    plans, _ = plan_crops(pipeline, mb, crops, full_hw, given, planes[requests[0][0]], contexts=False)
    x = _load_windows(sources, requests, plans, device)
    mb.add('_crop_plans', plans)
    return pipeline._render(x, mb, **run_kwargs)


def _raw_sizes(sources, metas, requests):
    """Per crop: (height, width) of the whole raw plane, and the extent of an input that already is a window."""
    full_hw, given = [], []
    for s, c in requests:
        src = sources[s]
        if isinstance(src, str):
            full_hw.append(_peek_shape(src)[1:])
            given.append(None)
        elif c.input_origin is not None or not c.placed:
            full_hw.append(_metadata_hw(metas[s], src))
            given.append((src.shape[-2], src.shape[-1]))
        else:
            full_hw.append((src.shape[-2], src.shape[-1]))
            given.append(None)
    return full_hw, given


def _render_full_then_crop(pipeline, sources, metas, requests, planes, run_kwargs, meta_obj, mb, full_hw, unsafe,
                           why=None):
    """Crops of a pipeline with a stage that is not crop safe: render each image in full, cut the crops out.

    Exact by construction (the crop is a slice of the full render); it costs the full render. One warning per call.
    ``why`` replaces the reason built from ``unsafe``.
    """
    from ..core.base import _as_output
    from ..modules.standard.default_crop import DefaultCrop
    from ..modules.standard.orientation_flip import Orientation

    want_inter = run_kwargs.get('record')
    from ..warnings import CropFallbackWarning, warn as _warn
    _warn("crop planner", why or _unsafe_reason(unsafe), "rendering the full image and cutting the crop from it",
          CropFallbackWarning)

    uniq = list(dict.fromkeys(s for s, _ in requests))
    imgs = [sources[s] for s in uniq]
    if meta_obj is not None:
        md = meta_obj.select(uniq)
    elif all(isinstance(i, str) for i in imgs) and isinstance(metas, _Extracted):
        md = None           # no metadata came with the call: the pipeline reads each file itself
    else:
        md = [metas[s] for s in uniq]
    full = pipeline._render(imgs, md, **run_kwargs)
    full_out, full_inter = full if want_inter else (full, None)
    fulls = dict(zip(uniq, _per_image(full_out)))

    # Each crop's place in the rendered image: planner first, then orientation.
    keep = [(n, m) for n, m in zip(pipeline._module_names, pipeline._module_list)
            if n not in {u for u, _ in unsafe}]
    ghost = type('Ghost', (), {'_module_names': [n for n, _ in keep], '_module_list': [m for _, m in keep]})()
    dc = next((m for _, m in keep if isinstance(m, DefaultCrop)), None)
    flip = next((m for _, m in keep if isinstance(m, Orientation)), None)
    crops = [c for _, c in requests]
    raw_idx = [k for k, c in enumerate(crops) if c.frame == 'raw']
    rects = {}
    if raw_idx:
        plans, ctxs = plan_crops(ghost, mb, [crops[k] for k in raw_idx], [full_hw[k] for k in raw_idx], None,
                                 planes[requests[0][0]])
        orient = flip._extract_orientations(mb, len(requests)) if flip is not None else None
        for k, plan, ctx in zip(raw_idx, plans, ctxs):
            hw = (dc.render_hw(mb, k, ctx) if dc is not None
                  else ctx.stage3_hw or (ctx.full_height * ctx.scale[0], ctx.full_width * ctx.scale[1]))
            rect = (plan.render_top, plan.render_left, plan.out_height, plan.out_width)
            rects[k] = render_to_output_rect(rect, orient[k] if orient is not None else 1, hw)
    outs, out_rects = [], []
    for k, (s, c) in enumerate(requests):
        t, l, h, w = rects[k] if k in rects else (c.top, c.left, c.height, c.width)
        full = fulls[s]
        if h is None or w is None or t < 0 or l < 0 or t + h > full.shape[-2] or l + w > full.shape[-1]:
            raise ValueError(f"Crop {(c.top, c.left, c.height, c.width)} is outside the rendered image"
                             + (" (a raw crop that reaches past the default crop has no pixels in a full render)"
                                if c.frame == 'raw' else ""))
        outs.append(full[:, t:t + h, l:l + w])
        out_rects.append((t, l, h, w))
    result = _as_output(outs)
    if not want_inter:
        return result
    orient = flip._extract_orientations(mb, len(requests)) if flip is not None else [1] * len(requests)
    # The plans of the stages that can be planned give the raw windows of the raw-plane stages.
    plans, ctxs = plan_crops(ghost, mb, crops, full_hw, None, planes[requests[0][0]])
    return result, _cut_intermediates(pipeline, full_inter, fulls, result, requests, uniq, out_rects, orient,
                                      dc, mb, ctxs, plans)


def _unsafe_reason(unsafe, outside=()) -> str:
    """The warning text for stages a crop cannot be planned around (``outside``: names not in the slice run)."""
    names = list(dict.fromkeys(n for n, why in unsafe if why is not _MISSING))
    missing = list(dict.fromkeys(n for n, why in unsafe if why is _MISSING))
    parts = []
    if names:
        out = [n for n in names if n in outside]
        parts.append(f"stage{'s' if len(names) > 1 else ''} {', '.join(names)} "
                     f"{'do' if len(names) > 1 else 'does'} not support crop rendering"
                     + (f" ({', '.join(out)}: in the pipeline this slice was cut from)" if out else ""))
        whys = dict((n, why) for n, why in unsafe if why is not _MISSING)
        parts.extend(f"{n}: {whys[n]}" for n in names)
    if missing:
        whose = "the pipeline this slice was cut from" if outside else "the pipeline"
        parts.append(f"{whose} has no {' or '.join(missing)} stage, which crop rendering needs")
    return "; ".join(parts)


ENTRY_SIZES = '_crop_entry_sizes'      # read by modisp.crops.geometry.begin_call
INPUT_SHAPE = '_crop_input_shape'      # read by Pipeline before preprocess_metadata


class _Marks:
    """Positions in the whole pipeline where the crop tensor changes frame."""

    def __init__(self, whole):
        from ..modules.standard.default_crop import DefaultCrop
        from ..modules.standard.opcodes.base import OpcodeListOperations
        from ..modules.standard.orientation_flip import Orientation
        from .planner import _trim_index
        mods = list(whole._module_list)
        self.names = list(whole._module_names)
        self.n = len(mods)
        self.trim = _trim_index(mods)                       # post_demosaic_operations drops the margin
        self.demosaic = next((k for k, m in enumerate(mods) if hasattr(m, 'crop_scale')), self.trim)
        self.crop = next((k for k, m in enumerate(mods) if isinstance(m, DefaultCrop)), None)
        self.flip = next((k for k, m in enumerate(mods) if isinstance(m, Orientation)), None)
        self.dc = mods[self.crop] if self.crop is not None else None
        self.flip_module = mods[self.flip] if self.flip is not None else None
        self.lists = {m.LIST_TAG: k for k, m in enumerate(mods) if isinstance(m, OpcodeListOperations)}


def _held(marks, k, plan, ctx, mb, i, orient):
    """(rectangle, (H, W) of the whole image it lies in) of the crop tensor that enters stage ``k`` of the whole
    pipeline: the raw window up to the demosaic, the window on the stage-3 grid up to post_demosaic_operations,
    the default crop's input rectangle up to default_crop, the render frame up to the orientation, then the crop."""
    H, W = plan.full_height, plan.full_width
    sv, sh = plan.scale
    if k <= marks.demosaic:
        return plan.window, (H, W)
    if k <= marks.trim:
        return plan.stage3_input, (H * sv, W * sh)
    if k <= marks.crop:
        return plan.stage3, tuple(ctx.stage3_hw or (H * sv, W * sh))
    render_hw = tuple(marks.dc.render_hw(mb, i, ctx))
    rect = Rect(plan.render_top, plan.render_left, plan.out_height, plan.out_width)
    if marks.flip is None or k <= marks.flip:
        return rect, render_hw
    o = orient[i]
    full = (render_hw[1], render_hw[0]) if o in (5, 6, 7, 8) else render_hw
    return Rect(*render_to_output_rect(tuple(rect), o, render_hw)), full


def _window_moves(marks, plans, ends) -> Optional[str]:
    """Why the crop tensor at a slice end has no fixed rectangle, or None: an opcode list before it moves the
    image under the crop (a TrimBounds or a warp in OpcodeList1 or 2)."""
    for k in ends:
        for tag, at in marks.lists.items():
            if tag != 51022 and at < k and any(p.steps and tag in p.steps for p in plans):
                return (f"{marks.names[at]} moves the image under the crop (a TrimBounds or a warp), so the "
                        f"tensor that enters {marks.names[k]} has no fixed window")
    return None


def _raw_planes(meta) -> int:
    """Raw plane count from metadata: the CFA's samples per pixel, or the color channels of a LinearRaw."""
    if meta.get('cfa_pattern') is not None:
        return int(meta.get('cfa_samples_per_pixel') or 1)
    return int(meta.get('color_channels') or 3)


def _render_slice(pipeline, whole, start, sources, metas, requests, planes, run_kwargs, meta_obj, mb, device):
    """Crops of a slice (``pipe[a:b]``, ``pipe.split``), planned on the pipeline it was cut from.

    The crop is a rectangle of that pipeline's output, as for the whole pipeline. A slice that starts at the first
    stage reads the raw image as usual. A later slice takes what the stages before it returned for the same crop
    (their window), or their output for the whole image (the window is cut from it). A slice that stops before the
    last stage returns its crop tensor at that point: the window the stages after it need.
    """
    from ..errors import CropError
    marks = _Marks(whole)
    stop = start + len(pipeline)
    n = len(requests)
    if start > 0:
        if any(c.input_origin is not None or not c.placed for _, c in requests):
            raise ValueError(f"input_origin places a raw window; this pipeline starts at stage "
                             f"'{marks.names[start]}', so pass the output of the stages before it and the crop")
        full_hw = [_metadata_hw(metas[s], sources[s]) for s, _ in requests]
        given = [None] * n
        first = requests[0][0]
        raw_planes = int(sources[first].shape[-3]) if start <= marks.demosaic else _raw_planes(metas[first])
    else:
        full_hw, given = _raw_sizes(sources, metas, requests)
        raw_planes = planes[requests[0][0]]
    crops = [c for _, c in requests]

    unsafe = crop_unsafe_stages(whole)
    if not _has_opcode_list3(whole):
        unsafe = unsafe + [("post_demosaic_operations", _MISSING)]
    if not _has_default_crop(whole):
        unsafe = unsafe + [("default_crop", _MISSING)]
    reason = _unsafe_reason(unsafe, set(whole._module_names) - set(pipeline._module_names)) if unsafe else None
    if reason is None:
        plans, ctxs = plan_crops(whole, mb, crops, full_hw, given, raw_planes)
        reason = _window_moves(marks, plans, [k for k in (start, stop) if 0 < k < marks.n])
    if reason is not None:
        if any(g is not None for g in given):
            raise CropError(f"{reason}; pass the whole raw image instead of a window")
        return _render_slice_in_full(pipeline, stop == marks.n, start, sources, metas, requests, planes,
                                     run_kwargs, meta_obj, mb, full_hw, reason)

    orient = None
    if marks.flip is not None and max(start, stop) > marks.flip:
        orient = marks.flip_module._extract_orientations(mb, n)
    if start == 0:
        x = _load_windows(sources, requests, plans, device)
    else:
        windows = []
        for k, (s, c) in enumerate(requests):
            src = sources[s]
            if src.dim() == 4 and src.shape[0] == 1:
                src = src[0]
            rect, full = _held(marks, start, plans[k], ctxs[k], mb, k, orient)
            hw = tuple(src.shape[-2:])
            if hw == (rect.height, rect.width):
                windows.append(src)
            elif hw == tuple(full):
                windows.append(src[..., rect.top:rect.bottom, rect.left:rect.right])
            else:
                raise CropError(f"input is {hw[0]}x{hw[1]}, but for {c} the stages before '{marks.names[start]}' "
                                f"return {rect.height}x{rect.width} (their window) or {full[0]}x{full[1]} (the "
                                "whole image); pass their output with the same crop")
        x = _stack(windows, device)
        if start > marks.trim:      # the sizes post_demosaic_operations and later stages record
            mb.add(ENTRY_SIZES, [tuple(_held(marks, start, p, ctx, mb, k, orient)[0][2:])
                                 for k, (p, ctx) in enumerate(zip(plans, ctxs))])
        # Stages prepare their metadata for the raw window, as in a render of the whole pipeline.
        mb.add(INPUT_SHAPE, (n, raw_planes, max(p.window.height for p in plans), max(p.window.width for p in plans)))
    mb.add('_crop_plans', plans)
    out = pipeline._render(x, mb, **run_kwargs)
    if stop == marks.n:
        return out
    sizes = [tuple(_held(marks, stop, p, ctx, mb, k, orient)[0][2:]) for k, (p, ctx) in enumerate(zip(plans, ctxs))]
    if run_kwargs.get('record'):
        out, inter = out
        return _cut_to(out, sizes), inter
    return _cut_to(out, sizes)


def _cut_to(out, sizes):
    """Each crop's tensor cut to its own (h, w): one tensor when all match, else a list."""
    pieces = [o[..., :h, :w] for o, (h, w) in zip(_per_image(out), sizes)]
    if len({tuple(p.shape) for p in pieces}) == 1:
        return torch.stack(pieces)
    return pieces


def _render_slice_in_full(pipeline, to_the_end, start, sources, metas, requests, planes, run_kwargs, meta_obj, mb,
                          full_hw, reason):
    """A slice whose crop cannot be rendered as a crop. The last slice renders its input in full and cuts the
    crop; an earlier one returns its output for the whole image, which the next slice takes with the same crop."""
    from ..warnings import CropFallbackWarning, warn as _warn
    if to_the_end:
        if start > 0 and any(c.frame == 'raw' for _, c in requests):
            raise ValueError(f"{reason}; a slice that renders in full takes Crop(...) in the output frame, "
                             "not Crop.raw")
        return _render_full_then_crop(pipeline, sources, metas, requests, planes, run_kwargs, meta_obj, mb,
                                      full_hw, [], why=reason)
    _warn("crop planner", reason, "this slice returns its output for the whole image; the stages after it, "
          "called with the same crop, cut the crop from their full render", CropFallbackWarning)
    uniq = list(dict.fromkeys(s for s, _ in requests))
    imgs = [sources[s] for s in uniq]
    if meta_obj is not None:
        md = meta_obj.select(uniq)
    elif all(isinstance(i, str) for i in imgs) and isinstance(metas, _Extracted):
        md = None
    else:
        md = [metas[s] for s in uniq]
    return pipeline._render(imgs if len(imgs) > 1 else imgs[0], md, **run_kwargs)


_INVERSE_ORIENTATION = {6: 8, 8: 6}


def _cut_intermediates(pipeline, full_inter, fulls, result, requests, uniq, out_rects, orient, dc, mb, ctxs, plans):
    """The stage outputs of a full render, cut to each crop (one entry per crop, like the final output).

    The rectangle is known in the output frame. Stages from Orientation on are in that frame. Stages from
    DefaultCrop up to it are in the render frame (before the EXIF orientation): the rectangle is mapped back
    through the orientation. Stages from post_demosaic_operations up to DefaultCrop are on the stage-3 grid: the
    rectangle goes through DefaultCrop.input_rect (the window its pixels were computed from). Stages before that
    are on the raw planes: they are cut to the plan's raw window (``plans[k].window``, on the stage-3 grid from
    the demosaic on).
    """
    from .planner import Rect
    from ..core.base import _as_output
    from ..core.stages import StageOutputs, canonical
    from ..modules.standard.default_crop import DefaultCrop
    from ..modules.standard.orientation_flip import Orientation

    names = [canonical(n) for n in pipeline._module_names]
    mods = list(pipeline._module_list)
    flip_at = next((i for i, m in enumerate(mods) if isinstance(m, Orientation)), None)
    crop_at = next((i for i, m in enumerate(mods) if isinstance(m, DefaultCrop)), None)
    grid_at = names.index('post_demosaic_operations') if 'post_demosaic_operations' in names else crop_at
    scale_at = next((i for i, m in enumerate(mods) if hasattr(m, 'crop_scale')), None)
    last = names[-1] if names else None     # the last stage's entry is the final output
    cut = StageOutputs()
    dropped = []
    for key, value in full_inter.items():
        if key == last:
            cut[key] = result
            continue
        pos = names.index(key) if key in names else None
        if pos is None:
            raise ValueError(f"Stage output '{key}' of a nested stage cannot be cut to a crop; "
                             "name the top-level stages")
        raw_plane = grid_at is not None and pos < grid_at
        if raw_plane and any(p.steps for p in plans):
            dropped.append(key)     # an opcode list moves the image under the crop: no fixed window to cut
            continue
        in_output = flip_at is not None and pos >= flip_at
        pieces = []
        for k, (s, _) in enumerate(requests):
            if raw_plane:
                t, l, h, w = plans[k].stage3_input if scale_at is not None and pos >= scale_at else plans[k].window
            else:
                t, l, h, w = out_rects[k]
                if not in_output:
                    # output frame -> render frame: the inverse orientation, on the output's height and width
                    back = _INVERSE_ORIENTATION.get(orient[k], orient[k])
                    t, l, h, w = render_to_output_rect((t, l, h, w), back, tuple(fulls[s].shape[-2:]))
                if crop_at is not None and pos < crop_at:
                    r = dc.input_rect(Rect(t, l, h, w), mb, k, ctxs[k])
                    t, l, h, w = r.top, r.left, r.height, r.width
            img = value[uniq.index(s)]
            if t < 0 or l < 0 or t + h > img.shape[-2] or l + w > img.shape[-1]:
                raise ValueError(f"The output of '{key}' is smaller than the crop rectangle {(t, l, h, w)}")
            pieces.append(img[:, t:t + h, l:l + w])
        cut[key] = _as_output(pieces)
    if dropped:
        from ..warnings import CropPlanningWarning, warn as _warn
        _warn("crop planner", f"the outputs of {', '.join(dropped)} are on raw planes that an opcode list trims or "
              "moves, so they have no fixed window and are not returned for this crop",
              f"trace stages from {names[grid_at]} on, or trace the full image", CropPlanningWarning)
    return cut


def _require_tensors_only(run_kwargs) -> None:
    if run_kwargs.get('record'):
        raise ValueError("trace / return_intermediates is not supported for a crop batch that mixes raw "
                         "plane counts or CFA layouts: trace each kind separately.")


def _render_tiles(pipeline, images, run_kwargs):
    """Tiles carry their own window and plan, so no planning or decoding is left to do."""
    from ..core.base import normalize_raw_batch
    from .tiles import Tile

    tiles = [images] if isinstance(images, Tile) else list(images)
    device = pipeline._device()
    mb = pipeline._get_metadata_batch([t.metadata for t in tiles], device=device)
    _require_opcode_list3(pipeline, mb)
    _check_plan_signatures(pipeline, [t.plan for t in tiles])
    mb.add('_crop_plans', [t.plan for t in tiles])
    x = _stack([t.raw for t in tiles], device)
    return pipeline._render(normalize_raw_batch(x), mb, **run_kwargs)


def _check_plan_signatures(pipeline, plans) -> None:
    """Warn when tiles were planned for a pipeline whose planning structure differs from this one's: their
    windows may lack the margin a changed stage needs. Plans without a signature pass."""
    from ..warnings import CropPlanningWarning, warn as _warn
    from .planner import pipeline_signature
    stale = {p.signature for p in plans if p.signature is not None}
    if stale and stale != {pipeline_signature(pipeline)}:
        _warn("crop planner", "these tiles were planned for a different pipeline (stages, receptive fields or "
              "scales changed since tile_dng), so their windows may be too small for this one",
              "re-run tile_dng with this pipeline.", CropPlanningWarning)


def plan_one(metadata: Dict[str, Any], crop: Crop, full_hw: Tuple[int, int], planes: int = 1,
             input_hw: Optional[Tuple[int, int]] = None, pipeline=None) -> CropPlan:
    """The CropPlan for one crop of one image, outside of a forward pass."""
    pipeline = pipeline if pipeline is not None else _default_pipeline()
    mb = pipeline._get_metadata_batch(metadata, device=torch.device('cpu'))
    plans, _ = plan_crops(pipeline, mb, [crop], [full_hw], [input_hw], planes, contexts=False)
    return plans[0]


_DEFAULT_PIPELINE = None


def _default_pipeline():
    """A StandardPipeline for planning crops where no pipeline is at hand (data loading)."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        from ..pipelines.standard import StandardPipeline
        _DEFAULT_PIPELINE = StandardPipeline()
    return _DEFAULT_PIPELINE


def output_size(metadata: Dict[str, Any], full_hw: Tuple[int, int], planes: int = 1,
                pipeline=None) -> Tuple[int, int]:
    """(height, width) a full render of this image comes out at."""
    from .planner import CropContext
    from ..modules.standard.default_crop import DefaultCrop
    from ..modules.standard.orientation_flip import Orientation, _TRANSPOSING_ORIENTATIONS

    pipeline = pipeline if pipeline is not None else _default_pipeline()
    mb = pipeline._get_metadata_batch(metadata, device=torch.device('cpu'))
    scale = (1, 1)
    for m in pipeline._module_list:
        if hasattr(m, 'crop_scale'):
            scale = m.crop_scale(mb)
    ctx = CropContext(full_hw[0], full_hw[1], planes=planes, scale=scale)
    from ..modules.standard.opcodes.base import trim_geometry
    trims = trim_geometry(mb, 1, [tuple(full_hw)], scale)
    if trims is not None:   # TrimBounds shrink the image
        ctx.stage2_hw, ctx.stage3_hw = trims[0]['stage2_hw'], trims[0]['stage3_hw']
    hw = ctx.stage3_hw or (full_hw[0] * scale[0], full_hw[1] * scale[1])
    for m in pipeline._module_list:
        if isinstance(m, DefaultCrop):
            hw = m.render_hw(mb, 0, ctx)
        if isinstance(m, Orientation) and m._extract_orientations(mb, 1)[0] in _TRANSPOSING_ORIENTATIONS:
            hw = (hw[1], hw[0])
    return hw


_MISSING = "missing from the pipeline"


def _has_default_crop(pipeline) -> bool:
    from ..modules.standard.default_crop import DefaultCrop
    return any(isinstance(m, DefaultCrop) for m in pipeline._module_list)


def _has_opcode_list3(pipeline) -> bool:
    from ..modules.standard.post_demosaic_operations import PostDemosaicOperations
    return any(isinstance(m, PostDemosaicOperations) for m in pipeline._module_list)


def _opcode_list3_missing(pipeline, metadata=None) -> bool:
    """The pipeline cannot place windows: it lacks ``post_demosaic_operations``, and either the images have
    opcodes (``metadata``; None: unknown) or a ``default_crop`` follows that needs its geometry. A custom pipeline
    of pointwise and neighbourhood stages, on images without opcodes, has nothing to place."""
    if _has_opcode_list3(pipeline):
        return False
    if metadata is None or _has_default_crop(pipeline):
        return True
    from .planner import geometry_key
    return not geometry_key(metadata, max(1, getattr(metadata, 'batch_size', 1)))[1]


def _require_opcode_list3(pipeline, metadata=None) -> None:
    if _opcode_list3_missing(pipeline, metadata):
        raise NotImplementedError(
            "Crops need the opcode-list modules of StandardPipeline or XYZPipeline: "
            f"{type(pipeline).__name__} has no post_demosaic_operations.")


def _peek_shape(path: str) -> Tuple[int, int, int]:
    from ..data.scan import peek_raw_shape
    return peek_raw_shape(path)


def _plane_count(source) -> int:
    return _peek_shape(source)[0] if isinstance(source, str) else int(source.shape[0])


def _metadata_hw(metadata: Dict[str, Any], tensor: Tensor) -> Tuple[int, int]:
    """Size of the whole raw image a crop was cut from."""
    h, w = metadata.get('original_height'), metadata.get('original_width')
    return (int(h), int(w)) if h and w else (tensor.shape[-2], tensor.shape[-1])


def _as_sources(images) -> List[Union[str, Tensor]]:
    """One str or (C, H, W) tensor per source image."""
    if isinstance(images, str):
        return [images]
    if isinstance(images, np.ndarray):
        images = _from_numpy(images)
    if isinstance(images, Tensor):
        if images.dim() == 2:
            return [images.unsqueeze(0)]
        if images.dim() == 3:
            return [images]
        if images.dim() == 4:
            return [images[i] for i in range(images.shape[0])]
        raise ValueError(f"Tensor must have 2-4 dimensions, got {images.dim()}")
    out: List[Union[str, Tensor]] = []
    for img in images:
        if isinstance(img, str):
            out.append(img)
        else:
            t = _from_numpy(img) if isinstance(img, np.ndarray) else img
            out.append(t.unsqueeze(0) if t.dim() == 2 else t)
    return out


def _from_numpy(array: np.ndarray) -> Tensor:
    """As preprocess_inputs reads arrays: float, (H, W, C) to (C, H, W)."""
    t = torch.from_numpy(array).float()
    return t.permute(2, 0, 1) if t.dim() == 3 and t.shape[2] in (1, 3, 4) else t


def _pair_requests(n: int, crop) -> List[Tuple[int, Crop]]:
    """(source index, Crop) for every image of the batch."""
    if isinstance(crop, Crop):
        return [(s, crop) for s in range(n)]
    crop = list(crop)
    if n == 1 and all(isinstance(c, Crop) for c in crop):
        return [(0, c) for c in crop]
    if len(crop) != n:
        raise ValueError(f"Got {len(crop)} crops for {n} images: pass one crop, one per image, "
                         "or a list of crops per image.")
    pairs: List[Tuple[int, Crop]] = []
    for s, c in enumerate(crop):
        pairs.extend((s, one) for one in ([c] if isinstance(c, Crop) else c))
    return pairs


class _Extracted(list):
    """The metadata dicts of ``_source_metadata`` when the caller gave none and they were read from the files."""


def _source_metadata(pipeline, sources, metadata, num_workers) -> List[Dict[str, Any]]:
    """One metadata dict per source (an ``_Extracted`` list when the caller gave none and they come from the files)."""
    if isinstance(metadata, dict):
        return [metadata] * len(sources)
    if isinstance(metadata, list):
        if len(metadata) != len(sources):
            raise ValueError(f"{len(metadata)} metadata dicts for {len(sources)} images")
        return metadata
    if isinstance(metadata, str):
        return [_extract(pipeline, metadata)] * len(sources)
    if metadata is not None:
        raise TypeError(f"Crops take metadata as a DNG path, a dict or a list of dicts, "
                        f"got {type(metadata).__name__}")
    if not all(isinstance(s, str) for s in sources):
        raise ValueError("Metadata is required for tensor inputs.")
    unique = list(dict.fromkeys(sources))
    from concurrent.futures import ThreadPoolExecutor
    from ..metadata.workers import resolve_num_workers
    from ..runtime import bind_context
    workers = resolve_num_workers(num_workers, len(unique))
    if workers == 1:
        found = [_extract(pipeline, p) for p in unique]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            found = list(ex.map(bind_context(lambda p: _extract(pipeline, p)), unique))
    by_path = dict(zip(unique, found))
    return _Extracted(by_path[s] for s in sources)


def _extract(pipeline, path: str) -> Dict[str, Any]:
    from ..metadata.extractor import MetadataExtractor
    if pipeline._extractor is None:
        pipeline._extractor = MetadataExtractor(cache_dir=pipeline.metadata_cache_dir, memory_cache=True)
    return pipeline._extractor.extract_from_file(path, desired_keys=pipeline._extraction_keys(),
                                                 known_shape=_peek_shape(path)[1:])


def _load_windows(sources, requests, plans: List[CropPlan], device) -> Tensor:
    """The raw window of every crop, batched and normalised."""
    from ..core.base import _planes_from_array, normalize_raw_batch
    from ..metadata.dng_raw import read_raw_windows

    per_source: Dict[int, List[int]] = {}
    for k, (s, _) in enumerate(requests):
        per_source.setdefault(s, []).append(k)

    windows: List[Optional[Tensor]] = [None] * len(requests)
    from_files = False
    for s, idx in per_source.items():
        src = sources[s]
        if isinstance(src, str):
            from_files = True
            unique = list(dict.fromkeys(tuple(plans[k].window) for k in idx))
            read = dict(zip(unique, read_raw_windows(src, unique)))
            for k in idx:
                windows[k] = _planes_from_array(read[tuple(plans[k].window)])
        else:
            if src.dim() == 4 and src.shape[0] == 1:
                src = src[0]    # a load_raw output (1, C, H, W)
            for k in idx:
                c, w = requests[k][1], plans[k].window
                windows[k] = src if c.input_origin is not None or not c.placed else (
                    src[..., w.top:w.bottom, w.left:w.right])
    x = _stack(windows, device)
    return normalize_raw_batch(x) if from_files else x


def _stack(windows: Sequence[Tensor], device) -> Tensor:
    """Stack (C, H, W) tensors, padding to the largest. Plans say where each one ends."""
    from ..core.base import _to_device, _unify_raw_dtypes

    windows = _unify_raw_dtypes(list(windows))
    H = max(w.shape[-2] for w in windows)
    W = max(w.shape[-1] for w in windows)
    if all(w.shape[-2:] == (H, W) for w in windows):
        return _to_device(torch.stack(windows), device)
    x = windows[0].new_zeros((len(windows), windows[0].shape[0], H, W))
    for i, w in enumerate(windows):
        x[i, :, :w.shape[-2], :w.shape[-1]] = w
    return _to_device(x, device)


def _per_image(out) -> List[Tensor]:
    return list(out) if isinstance(out, list) else [out[i] for i in range(out.shape[0])]
