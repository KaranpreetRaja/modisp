"""Base classes: Stage (one stage) and Pipeline (an ordered, named sequence of stages)."""

import contextlib
import contextvars
import copy
import difflib
import inspect
import itertools
import os
import re
import threading
import warnings
from abc import ABC, ABCMeta, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, TypeVar, Union, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..runtime import (STRIP_PIXELS, STRIP_WORKERS, bind_context, for_each_strip, graph_needed, optimize_runtime,
                       tune_malloc, use_strips)
from .._lazy_compile import compiler_disable
from ..errors import CropError, MissingMetadataError, ModispDeviceError, ModispError, UnknownStageError
from ..warnings import CropPlanningWarning, FallbackWarning, PerformanceHint, warn as _warn, warn_once as _warn_once
from ..crops.geometry import Geometry, begin_call, end_call
from ..metadata.batch import Metadata, as_metadata, stage_metadata_fields, tracking_cache_deps
from . import caps as _caps
from .modes import MODE_ALIASES as _MODE_ALIASES, resolve_mode as _resolve_mode, resolve_soft_tail as _resolve_soft_tail
from . import robust as _robust
from . import stages as _stages
from .stages import StageDict, StageOutputs


def _invalidate_plans(pipeline) -> None:
    """Drop the crop planner's descriptor and plan cache of ``pipeline`` (it changed)."""
    from ..crops.planner import invalidate_plans
    invalidate_plans(pipeline)

class MixedCFABatchError(ValueError):
    """A batch mixes CFA layouts that cannot be demosaiced in one pass.

    Raised by the demosaic module and caught by Pipeline.forward, which splits the batch
    into CFA-homogeneous groups and retries. defined here so core does not import modules.
    """

# Valid output color spaces of the final CST module; read from the modisp.color registry at
# validation time so newly registered spaces are accepted.
class _DisplaySpaces:
    def __contains__(self, name):
        from ..color.spaces import OUTPUT_SPACES
        return name in OUTPUT_SPACES

    def __iter__(self):
        from ..color.spaces import OUTPUT_SPACES
        return iter(tuple(OUTPUT_SPACES))

    def __repr__(self):
        return repr(tuple(self))


DISPLAY_SPACES = _DisplaySpaces()


def _bad_space(value, name: str) -> str:
    hint = (" For XYZ output use modisp.render(..., output_space='xyz_d50') or XYZPipeline."
            if str(value).lower() in ('xyz', 'xyz_d50') else "")
    return f"{name} must be one of {DISPLAY_SPACES}, got {value!r}.{hint}"


# on_stage(name, output, metadata) -> None, called after every stage by Pipeline.trace
StageHook = Callable[[str, Tensor, Metadata], None]


def _is_tile_input(images) -> bool:
    """True for tiles saved by modisp.core.tiles (a Tile, a list of them, a TileSet)."""
    if isinstance(images, (str, Tensor, np.ndarray)):
        return False
    from ..crops.tiles import Tile, TileSet
    return isinstance(images, (Tile, TileSet)) or (
        isinstance(images, (list, tuple)) and len(images) > 0 and isinstance(images[0], Tile))


def _size_mismatch(images, metadata) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """``((h, w), (h0, w0))`` for a tensor input smaller than the image its metadata describes, else None.

    Inputs whose metadata already carries crop plans (patches from a PatchDataset, tiles, crop windows) are
    placed and pass.
    """
    def hw(x):
        if isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[2] in (1, 3, 4):
            return int(x.shape[0]), int(x.shape[1])         # numpy's (H, W, C)
        return int(x.shape[-2]), int(x.shape[-1])

    if isinstance(images, (Tensor, np.ndarray)):
        inputs = [hw(images)]
    elif isinstance(images, (list, tuple)) and images and all(isinstance(i, (Tensor, np.ndarray)) for i in images):
        inputs = [hw(i) for i in images]
    else:
        return None
    if isinstance(metadata, Metadata):
        if '_crop_plans' in metadata.tensors:
            return None
        try:
            heights, widths = metadata.per_image('original_height'), metadata.per_image('original_width')
        except (KeyError, AttributeError):
            return None
    elif isinstance(metadata, (dict, list, tuple)):
        dicts = [metadata] if isinstance(metadata, dict) else list(metadata)
        if not all(isinstance(d, dict) for d in dicts) or any('_crop_plan' in d for d in dicts):
            return None
        heights = [d.get('original_height') for d in dicts]
        widths = [d.get('original_width') for d in dicts]
    else:
        return None
    if len(inputs) == 1 and len(heights) > 1:
        inputs = inputs * len(heights)      # one padded batch: each image fits in it
    for k, (h, w) in enumerate(inputs):
        h0 = heights[k] if k < len(heights) else (heights[0] if len(heights) == 1 else None)
        w0 = widths[k] if k < len(widths) else (widths[0] if len(widths) == 1 else None)
        try:
            h0, w0 = int(h0), int(w0)
        except (TypeError, ValueError):
            continue
        if h0 > 0 and w0 > 0 and (h < h0 or w < w0):
            return (h, w), (h0, w0)
    return None


def preprocess_inputs(
    images: Union[str, List[str], Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
    metadata: Optional[Union[Dict[str, Any], List[Dict[str, Any]], Metadata]] = None,
    device: Optional[torch.device] = None,
    num_workers: Optional[int] = None,
    desired_keys: Optional[List[str]] = None,
    cache_dir: Optional[str] = None,
    needs_metadata: bool = True,
) -> Tuple[Tensor, Metadata, Optional['PaddingInfo']]:
    """Convert any supported input into a batch: ``(images (N, C, H, W), Metadata, PaddingInfo or None)``.

    Args:
        images: DNG path(s), a (H, W) / (C, H, W) / (N, C, H, W) tensor, an array, or a list of
            tensors or arrays (sizes may differ).
        metadata: a dict, list of dicts or Metadata. None extracts it from DNG paths.
        device: target device.
        num_workers: threads for loading/extracting several DNGs. None = min(n_files, cpu_count, 8);
            1 = sequential.
        desired_keys: metadata fields to extract from DNGs (plus prerequisites). None = full dump.
        cache_dir: on-disk metadata cache directory for DNG inputs.
        needs_metadata: False when no stage reads a metadata field: ``metadata=None`` then runs with a
            warning (as ``{}``) instead of raising.

    Returns:
        Images of different sizes are padded to the largest; PaddingInfo is None when no padding was needed.

    Raises:
        ValueError: the metadata batch size does not match.
    """
    from ..data.collate import PaddingInfo, ISPCollateFunction
    from ..metadata.encoder import MetadataEncoder

    device = device or torch.device('cpu')
    padding_info = None

    if isinstance(images, str):
        images = [images]

    if isinstance(images, list) and len(images) > 0 and isinstance(images[0], str):
        if metadata is None:
            return _load_dngs(images, device, num_workers=num_workers,
                              desired_keys=desired_keys, cache_dir=cache_dir)
        else:
            # Raw from the files, metadata from the caller.
            return _load_dngs_with_metadata(images, metadata, device,
                                            num_workers=num_workers)

    image_list: List[Tensor] = []

    if isinstance(images, Tensor):
        if images.dim() == 2:
            image_list = [images.unsqueeze(0)]  # (1, H, W)
        elif images.dim() == 3:
            image_list = [images]
        elif images.dim() == 4:
            image_list = [images[i] for i in range(images.shape[0])]
        else:
            raise ValueError(f"Tensor must have 2-4 dimensions, got {images.dim()}")

    elif isinstance(images, np.ndarray):
        tensor = torch.from_numpy(images).float()
        if tensor.dim() == 2:
            image_list = [tensor.unsqueeze(0)]
        elif tensor.dim() == 3:
            # (H, W, C) or (C, H, W)
            if tensor.shape[2] in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)  # (H,W,C) -> (C,H,W)
            image_list = [tensor]
        else:
            raise ValueError(f"NumPy array must have 2-3 dimensions, got {tensor.dim()}")

    elif isinstance(images, list):
        for img in images:
            if isinstance(img, Tensor):
                if img.dim() == 4 and img.shape[0] == 1:
                    img = img[0]    # a load_raw output (1, C, H, W)
                if img.dim() == 2:
                    image_list.append(img.unsqueeze(0))
                elif img.dim() == 3:
                    image_list.append(img)
                else:
                    raise ValueError(f"Each tensor must have 2-3 dimensions, got {img.dim()}")
            elif isinstance(img, np.ndarray):
                tensor = torch.from_numpy(img).float()
                if tensor.dim() == 2:
                    image_list.append(tensor.unsqueeze(0))
                elif tensor.dim() == 3:
                    if tensor.shape[2] in (1, 3, 4):
                        tensor = tensor.permute(2, 0, 1)
                    image_list.append(tensor)
                else:
                    raise ValueError(f"Each array must have 2-3 dimensions")
            else:
                raise TypeError(f"Unsupported image type in list: {type(img)}")
    else:
        raise TypeError(f"Unsupported images type: {type(images)}")

    if len(image_list) == 0:
        raise ValueError("No images provided")

    shapes = [(img.shape[-2], img.shape[-1]) for img in image_list]
    all_same_size = all(s == shapes[0] for s in shapes)

    if not all_same_size:
        # Rectangular pad. Orientation stage square-pads its own results for mixed transposing orientations.
        collate_fn = ISPCollateFunction(pad_value=0.0, pad_to_multiple=1)
        batched_images, padding_info = collate_fn._collate_images(image_list)
        batched_images = _to_device(batched_images, device)
    else:
        batched_images = _to_device(torch.stack(image_list, dim=0), device)

    batch_size = batched_images.shape[0]

    if metadata is None:
        if needs_metadata:
            raise ValueError(
                "Metadata is required. Provide metadata as dict, list of dicts, or Metadata. "
                "For DNG files, metadata is extracted automatically."
            )
        _warn("Pipeline", "no metadata given; pass {} if the pipeline needs none")
        metadata = {}

    metadata = as_metadata(metadata)
    if isinstance(metadata, Metadata):
        # Per-call view with learnable fields resolved, so stages never write to the caller's object.
        view = metadata._resolve()
        metadata_batch = view.to(device)
        if view.device == metadata_batch.device:
            metadata_batch._base = view._base       # caches the stages build still reach the caller's object
    elif isinstance(metadata, dict):
        encoder = MetadataEncoder()
        metadata_batch = encoder.encode_batch([metadata], device=device)
    elif isinstance(metadata, list):
        encoder = MetadataEncoder()
        metadata_batch = encoder.encode_batch(metadata, device=device)
    else:
        raise TypeError(f"Unsupported metadata type: {type(metadata)}")

    if isinstance(metadata_batch, Metadata) and not any(not k.startswith('_') for k in metadata_batch.tensors):
        # No fields ({} or None): there is nothing to count, so the batch is the input's.
        if isinstance(metadata, list) and len(metadata) != batch_size:
            raise ValueError(f"Metadata batch size ({len(metadata)}) doesn't match image batch size ({batch_size})")
        metadata_batch._batch_size = batch_size
    metadata_size = metadata_batch._batch_size if hasattr(metadata_batch, '_batch_size') else batch_size
    if metadata_size != batch_size:
        raise ValueError(
            f"Metadata batch size ({metadata_size}) doesn't match "
            f"image batch size ({batch_size})"
        )

    return batched_images, metadata_batch, padding_info


def _load_raw_planes(path: str, decode_workers: Optional[int] = None) -> Tensor:
    """Load a DNG's visible raw image as a (C, H, W) tensor, **unnormalized**.

    C is 1 for single-plane Bayer/CFA raws and >1 for multi-plane DNGs (LinearRaw RGB,
    dual-pixel, pixel-shift). Raws that decode to a floating dtype (rare, some LinearRaw files)
    are normalized here.

    Args:
        path: DNG file path.
        decode_workers: thread budget for the tile decode (see ``dng_raw.decode_workers_for``);
            None keeps tifffile's default.
    """
    from ..metadata.dng_raw import read_raw_visible

    return _planes_from_array(read_raw_visible(path, maxworkers=decode_workers))


def _planes_from_array(raw_image: np.ndarray) -> Tensor:
    """(H, W) or (H, W, C) decoded raw -> (C, H, W) tensor (see _load_raw_planes)."""
    if raw_image.dtype == np.uint16:
        try:
            tensor = torch.from_numpy(raw_image)
        except TypeError:
            # No torch.uint16 on this build: view the same bytes as int16 (no copy);
            # normalize_raw_batch undoes it.
            tensor = torch.from_numpy(raw_image.view(np.int16))
    elif np.issubdtype(raw_image.dtype, np.integer):
        # Rare widths: widen to int32.
        tensor = torch.from_numpy(raw_image.astype(np.int32))
    else:
        # Float32 divide in one pass (the ufunc casts per element, same result as astype then divide).
        # Black/white level correction must not happen here.
        tensor = torch.from_numpy(np.divide(raw_image, 65535.0, dtype=np.float32))

    if tensor.dim() == 2:
        return tensor.unsqueeze(0)
    return tensor.permute(2, 0, 1).contiguous()


def normalize_raw_batch(raw: Tensor) -> Tensor:
    """Convert an unnormalized raw tensor from ``_load_raw_planes`` to [0, 1] float32.

    Equals ``astype(float32) / 65535.0`` on the host bit for bit: the uint16 -> float32 widening
    is exact and the divide is the same float32 divide, run wherever the tensor lives.
    """
    if raw.is_floating_point():
        return raw  # already normalized by _load_raw_planes
    if raw.dtype == torch.int16:
        # Undo the uint16 -> int16 reinterpretation.
        raw = torch.bitwise_and(raw.to(torch.int32), 0xFFFF)
    return raw.to(torch.float32) / 65535.0


def _load_raw_tensor(path: str, decode_workers: Optional[int] = None) -> Tensor:
    """Load a DNG's visible raw image as a (C, H, W) float tensor in [0, 1].

    Equivalent to ``normalize_raw_batch(_load_raw_planes(path))``. The batch loaders defer
    the normalization until after the host-to-device copy.
    """
    return normalize_raw_batch(_load_raw_planes(path, decode_workers))


def _to_device(tensor: Tensor, device: Union[str, torch.device]) -> Tensor:
    """Copy a host tensor to ``device``, through pinned memory when it is CUDA.

    Pageable memory cannot be DMA'd, and ``non_blocking=True`` is silently ignored on it, so
    staging through pinned memory lets the copy overlap the previous batch's work. ``pin_memory()``
    uses PyTorch's caching host allocator, which reuses blocks of the same size.
    """
    # Accept both torch.device and plain strings.
    device = torch.device(device)
    if device.type == 'cuda' and tensor.device.type == 'cpu':
        # torch.compile cannot trace pin_memory(); a compiled call copies without pinning.
        if not torch.compiler.is_compiling() and not tensor.is_pinned():
            tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)
    return tensor.to(device)


def _unify_raw_dtypes(raw_images: List[Tensor]) -> List[Tensor]:
    """Make a batch of unnormalized raws stackable when dtypes differ.

    Integer raws stay 16-bit and the rare float ones are already normalized, so a mix cannot be
    stacked; normalize everything on the host instead. Homogeneous batches are untouched.
    """
    if len(raw_images) < 2:
        return raw_images
    first = raw_images[0].dtype
    if all(img.dtype == first for img in raw_images):
        return raw_images
    return [normalize_raw_batch(img) for img in raw_images]


def _default_metadata_cache_dir() -> Optional[str]:
    """On-disk metadata cache directory (``MODISP_METADATA_CACHE_DIR``), or None when disabled."""
    from ..runtime import env
    return env('METADATA_CACHE_DIR') or None


def _load_dngs(
    dng_paths: List[str],
    device: torch.device,
    num_workers: Optional[int] = None,
    desired_keys: Optional[List[str]] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[Tensor, Metadata, Optional['PaddingInfo']]:
    """Load DNGs and extract their metadata, in parallel across files.

    Args:
        num_workers: worker threads (None = auto, 1 = sequential).
        desired_keys: extract only these metadata fields (plus prerequisites) instead of a full dump.
        cache_dir: on-disk metadata cache. None falls back to ``MODISP_METADATA_CACHE_DIR``
            (caching is off if unset).

    Returns:
        (batched_images, metadata_batch, padding_info)
    """
    from concurrent.futures import ThreadPoolExecutor

    from ..data.collate import PaddingInfo, ISPCollateFunction
    from ..metadata.extractor import MetadataExtractor
    from ..metadata.encoder import MetadataEncoder
    from ..metadata.workers import resolve_num_workers
    from ..metadata.dng_raw import decode_workers_for

    extractor = MetadataExtractor(cache_dir=cache_dir or _default_metadata_cache_dir(), memory_cache=True)
    encoder = MetadataEncoder()

    def load_one(path: str) -> Tuple[Tensor, Dict[str, Any]]:
        raw = _load_raw_planes(path, decode_workers)
        # Pass the decoded shape so 'original_height' / 'original_width' do not decode the file again.
        meta = extractor.extract_from_file(
            path, desired_keys=desired_keys,
            known_shape=(int(raw.shape[-2]), int(raw.shape[-1])))
        return raw, meta

    workers = resolve_num_workers(num_workers, len(dng_paths))
    # The tile decode has its own pool; split the threads between the two levels.
    decode_workers = decode_workers_for(workers)
    if workers == 1:
        loaded = [load_one(p) for p in dng_paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            loaded = list(executor.map(bind_context(load_one), dng_paths))

    raw_images: List[Tensor] = [img for img, _ in loaded]
    metadata_list: List[Dict[str, Any]] = [meta for _, meta in loaded]

    raw_images = _unify_raw_dtypes(raw_images)

    shapes = [(img.shape[-2], img.shape[-1]) for img in raw_images]
    all_same_size = all(s == shapes[0] for s in shapes)

    padding_info = None
    if not all_same_size:
        collate_fn = ISPCollateFunction(pad_value=0.0, pad_to_multiple=1)
        batched_images, padding_info = collate_fn._collate_images(raw_images)
    else:
        batched_images = torch.stack(raw_images, dim=0)

    # Transfer as 16-bit, normalize on the device.
    batched_images = normalize_raw_batch(_to_device(batched_images, device))
    metadata_batch = encoder.encode_batch(metadata_list, device=device)

    return batched_images, metadata_batch, padding_info


def _load_dngs_with_metadata(
    dng_paths: List[str],
    metadata: Union[Dict[str, Any], List[Dict[str, Any]], Metadata],
    device: torch.device,
    num_workers: Optional[int] = None,
) -> Tuple[Tensor, Metadata, Optional['PaddingInfo']]:
    """Load the raw images of DNGs but use caller-supplied metadata (e.g. to override white balance).

    Returns:
        (batched_images, metadata_batch, padding_info)
    """
    from concurrent.futures import ThreadPoolExecutor

    from ..data.collate import PaddingInfo, ISPCollateFunction
    from ..metadata.encoder import MetadataEncoder
    from ..metadata.workers import resolve_num_workers
    from ..metadata.dng_raw import decode_workers_for

    workers = resolve_num_workers(num_workers, len(dng_paths))
    decode_workers = decode_workers_for(workers)

    def load_one(path: str) -> Tensor:
        return _load_raw_planes(path, decode_workers)

    if workers == 1:
        raw_images: List[Tensor] = [load_one(p) for p in dng_paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            raw_images = list(executor.map(bind_context(load_one), dng_paths))

    raw_images = _unify_raw_dtypes(raw_images)

    shapes = [(img.shape[-2], img.shape[-1]) for img in raw_images]
    all_same_size = all(s == shapes[0] for s in shapes)

    padding_info = None
    if not all_same_size:
        collate_fn = ISPCollateFunction(pad_value=0.0, pad_to_multiple=1)
        batched_images, padding_info = collate_fn._collate_images(raw_images)
    else:
        batched_images = torch.stack(raw_images, dim=0)

    # Transfer as 16-bit, normalize on the device.
    batched_images = normalize_raw_batch(_to_device(batched_images, device))

    metadata = as_metadata(metadata)
    if isinstance(metadata, Metadata):
        metadata_batch = metadata._resolve().to(device)
    else:
        encoder = MetadataEncoder()
        if isinstance(metadata, dict):
            metadata = [metadata]
        metadata_batch = encoder.encode_batch(metadata, device=device)

    return batched_images, metadata_batch, padding_info


def _detach_nonleaves(value, memo: dict) -> None:
    """For ``copy.deepcopy``: map every tensor with a graph in ``value`` (a tensor, or dicts, lists and tuples of
    them) to its detached clone in ``memo``."""
    if isinstance(value, torch.Tensor):
        if value.grad_fn is not None:
            memo[id(value)] = value.detach().clone()
    elif isinstance(value, dict):
        for v in value.values():
            _detach_nonleaves(v, memo)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _detach_nonleaves(v, memo)


def _stage_view(module: nn.Module, metadata):
    """The metadata ``module`` reads: ``metadata`` with the stage's ``set_metadata`` overrides merged."""
    return metadata._for_stage(module) if hasattr(metadata, '_for_stage') else metadata


def _custom_required(module: nn.Module) -> tuple:
    """The ``required_metadata`` fields to check before ``module`` runs: those of a stage that is not
    a built-in one. Built-in stages may list optional fields, and read them with their own fallbacks."""
    from .caps import is_library
    if isinstance(module, Pipeline) or is_library(module):
        return ()
    fields = getattr(module, 'required_metadata', None) or ()
    return tuple(f for f in fields if isinstance(f, str))


# The running pipeline sets a per-call context (a context variable). A stage reads mode, softness,
# soft_tail and clip flags from it first and falls back to its stored values. Nothing is written on the
# stage, so two threads can run one stage in different modes. See modisp.core.modes.
#
# The context is a tuple (mode, softness, soft_tail, clips, soft_pass, only). The first three are None in a
# bare ``clips_as`` block. ``clips`` overrides the mode whose clips apply, ``soft_pass`` marks the soft half
# of a surrogate step, and ``only`` (a set of ids or None) limits both to those stages.
_RUN: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar('modisp_run', default=None)

# torch.compile cannot trace a context variable, so compiled code reads this instead.
_COMPILED_RUN: Optional[tuple] = None
_COMPILED_LOCK = threading.RLock()


def _current() -> Optional[tuple]:
    """The run context of the calling thread (inside compiled code: of the call that runs it)."""
    if torch.compiler.is_compiling():
        return _COMPILED_RUN
    return _RUN.get()


def _call_compiled(fn, *args):
    """``fn(*args)`` for a torch.compile'd ``fn``, with the run context where traced code can read it."""
    global _COMPILED_RUN
    with _COMPILED_LOCK:
        outer, _COMPILED_RUN = _COMPILED_RUN, _RUN.get()
        try:
            return fn(*args)
        finally:
            _COMPILED_RUN = outer       # a nested compiled call gives the outer one its context back


class _Settings:
    """``mode``, ``softness`` and ``soft_tail`` of a Stage or Pipeline: the run context's while it runs, else
    the stored ones (``_mode``, ``_softness``, ``_soft_tail``)."""

    @property
    def mode(self) -> str:
        """The mode in force: the running pipeline's while this runs inside it, else the one set on this object."""
        c = _current()
        return self._mode if c is None or c[0] is None else c[0]

    @mode.setter
    def mode(self, value: str) -> None:
        self._mode = value

    @property
    def softness(self) -> float:
        """The softness in force (as ``mode``)."""
        c = _current()
        return self._softness if c is None or c[1] is None else c[1]

    @softness.setter
    def softness(self, value: float) -> None:
        self._softness = value

    @property
    def soft_tail(self) -> float:
        """The soft_tail in force (as ``mode``)."""
        c = _current()
        return self._soft_tail if c is None or c[2] is None else c[2]

    @soft_tail.setter
    def soft_tail(self, value: float) -> None:
        self._soft_tail = value


def _settings_of(m) -> Tuple[str, float, float]:
    """(mode, softness, soft_tail) of a stage or a pipeline, as it runs now."""
    return (m.mode, m.softness, m.soft_tail)


def _built_by_pipeline(module: nn.Module) -> None:
    """Mark the stages of ``module`` as having the mode of the pipeline that built them, not a user's."""
    for m in module.modules():
        if isinstance(m, Stage):
            m._mode_given = False


class _Scope:
    """``with`` block that sets the run context ``value`` (none when ``value`` is None) and resets it."""
    __slots__ = ('value', 'token')

    def __init__(self, value: Optional[tuple]):
        self.value = value
        self.token = None

    def __enter__(self):
        if self.value is not None:
            self.token = _RUN.set(self.value)

    def __exit__(self, *exc):
        if self.token is not None:
            _RUN.reset(self.token)
            self.token = None
        return False


def _runs_as(modules, settings: Tuple[str, float, float]) -> _Scope:
    """Run, inside the block, with ``settings`` = (mode, softness, soft_tail). This is how a pipeline gives
    its mode to the stages it runs, nested pipelines included. Does nothing if the block already runs
    with these settings.
    """
    cur = _RUN.get()
    if cur is None:
        return _Scope((*settings, None, False, None))
    if cur[0] is None:                          # a bare clips_as block: keep its clips
        return _Scope((*settings, *cur[3:]))
    if cur[:3] == settings:
        return _Scope(None)
    return _Scope((*settings, None, False, None))


@contextlib.contextmanager
def clips_as(module: nn.Module, mode: str, only: Optional[List[nn.Module]] = None):
    """Run ``module`` with the clips of ``mode`` for the duration of the block.

    Sets the clip flags (see ``Stage._clips``) of every Stage that runs inside the block, or of those in
    ``only``. Softness and soft_tail stay each stage's own. ``with clips_as(stage, "soft"): y = stage(x, meta)``.
    """
    mode, _ = _resolve_mode(mode)
    cur = _RUN.get()
    base = cur[:3] if cur is not None else (None, None, None)
    token = _RUN.set((*base, mode, True, None if only is None else frozenset(id(m) for m in only)))
    try:
        yield module
    finally:
        _RUN.reset(token)


def _soft_pass(module: nn.Module) -> bool:
    """Whether ``module`` runs inside the soft half of a surrogate step."""
    c = _RUN.get()
    return c is not None and c[4] and (c[5] is None or id(module) in c[5])


def _surrogate_stages(module: nn.Module) -> List[nn.Module]:
    """The Stages in ``module`` (itself included) with mode "surrogate"; none while a soft pass runs."""
    if _soft_pass(module):
        return []
    return [m for m in module.modules() if isinstance(m, Stage) and m.mode == "surrogate"]


def exact_with_soft_gradient(exact: Tensor, soft: Tensor) -> Tensor:
    """``exact``, with the gradient of ``soft`` (zero where ``soft`` is not finite).

    ``soft.detach() - soft`` is +0.0 wherever ``soft`` is finite, and ``exact - (+0.0)`` is ``exact`` exactly,
    signed zeros included (``exact + 0.0`` would turn -0.0 into +0.0). Non-finite entries of ``soft`` are set
    to 0 first, since ``inf - inf`` is NaN.
    """
    soft = torch.where(torch.isfinite(soft), soft, torch.zeros_like(soft))
    return exact - (soft.detach() - soft)


def surrogate_step(module: nn.Module, run: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Mode "surrogate" for one stage: ``run(x)`` as exact_hard without a graph, the value returned, and as
    soft with a graph, which gives the gradient. ``run`` runs the stage with the clips as they are set."""
    subs = _surrogate_stages(module)
    with torch.no_grad():
        exact = run(x)
    if isinstance(exact, Tensor):
        exact = exact.detach()      # a stage that returns its input returns a tensor with a graph
    with clips_as(module, "soft", only=subs):
        soft = run(x)
    if not (isinstance(exact, Tensor) and isinstance(soft, Tensor)) or not soft.requires_grad:
        return exact
    if soft.shape != exact.shape:
        raise RuntimeError(f"{type(module).__name__}: the soft pass of mode 'surrogate' gave shape "
                           f"{tuple(soft.shape)}, the exact pass {tuple(exact.shape)}")
    return exact_with_soft_gradient(exact, soft)


def run_in_mode(module: nn.Module, run: Callable[[Tensor], Tensor], x: Tensor, metadata) -> Tensor:
    """``run(x)``, the stage ``module`` on ``x``, in mode "surrogate" when ``module`` or a stage inside it
    has that mode and a graph is recorded (``Stage.surrogate_forward``); else ``run(x)``."""
    if not torch.is_grad_enabled():
        return run(x)
    subs = _surrogate_stages(module)
    if not subs or not graph_needed(x, metadata, [module]):
        return run(x)
    if isinstance(module, Stage) and module.mode == "surrogate":
        return module.surrogate_forward(run, x, metadata)
    return surrogate_step(module, run, x)


class Stage(_Settings, nn.Module, ABC):
    """Base class of pipeline stages (``modisp.Stage``).

    A subclass implements ``forward(x)``, ``forward(x, meta)`` or ``forward(x, meta, state)`` (or
    ``_forward(x, metadata)``, as the built-in stages do). ``required_metadata`` lists the metadata fields
    it reads (default none; a list or a tuple). Plain ``nn.Module`` stages are accepted too.

    Example:
        class Brightness(modisp.Stage):
            required_metadata = ["exposure"]

            def forward(self, x, meta):
                return x * meta["exposure"].view(-1, 1, 1, 1)
    """

    required_metadata: List[str] = []

    def __init__(self, trainable: bool = False, mode: Optional[str] = None, softness: float = 1.0,
                 output_space: str = "srgb", soft_tail: Optional[float] = None):
        """
        Args:
            trainable: whether the stage's parameters require grad (default False). It does not
                change train()/eval() mode.
            mode: "exact_hard" (default), "soft", "surrogate" or "straight_through" (see modisp.core.modes).
                Used when the stage is called on its own.
            softness: knee width in [0, 1] for "soft" and "surrogate" (default 1.0). Change it during training
                with ``set_softness``.
            output_space: output color space of the final color space transformation ("srgb" or
                "p3"); ignored by every other stage.
            soft_tail: Advanced. The slope past a limit in "soft" and "surrogate", a float in (0, 1] (None:
                the module constant ``DEFAULT_SOFT_TAIL``, 1e-2). Ignored by the other modes and when
                softness is 0. Change it with ``set_soft_tail`` (or ``set_softness(softness, soft_tail=...)``).

        """
        super().__init__()
        self.trainable = trainable

        self._mode_given = mode is not None
        mode, softness = _resolve_mode("exact_hard" if mode is None else mode, softness)
        self._mode = mode
        self._softness = softness
        self._soft_tail = _resolve_soft_tail(soft_tail)

        if output_space not in DISPLAY_SPACES:
            raise ValueError(_bad_space(output_space, "output_space"))
        self.output_space = output_space

        self._validate_subclass()

        if not self.trainable:
            self.set_trainable(False)

    def _clips(self) -> str:
        """The mode whose clips this stage applies now: the context's ``clips`` (the soft half of a surrogate
        step, or ``clips_as``) if it covers this stage, else its mode (exact_hard for "surrogate")."""
        c = _current()
        if c is not None and c[3] is not None and (c[5] is None or id(self) in c[5]):
            return c[3]
        mode = self.mode
        return "exact_hard" if mode == "surrogate" else mode

    @property
    def clip_softness(self) -> float:
        """Knee width of the clips now (0.0 selects the exact code path)."""
        return self.softness if self._clips() == "soft" else 0.0

    @property
    def soft(self) -> bool:
        """``clip_softness > 0``."""
        return self.clip_softness > 0.0

    @property
    def leaky(self) -> bool:
        """Whether the soft code runs now."""
        return self.clip_softness > 0.0

    @property
    def clip_grad(self) -> bool:
        """False when the gradient passes through the clips unchanged (straight_through)."""
        return self._clips() != "straight_through"

    def set_softness(self, softness: float, soft_tail: Optional[float] = None) -> None:
        """Set the softness (and soft_tail, if given) of this stage (see ``Pipeline.set_softness``)."""
        _, softness = _resolve_mode(self.mode, softness)
        if soft_tail is not None:
            self._soft_tail = _resolve_soft_tail(soft_tail)
        self._softness = softness

    def set_soft_tail(self, soft_tail: float) -> None:
        """Set the tail slope of "soft" and "surrogate"."""
        self._soft_tail = _resolve_soft_tail(soft_tail)

    def _clip(self, x: Tensor, lo=0.0, hi=1.0) -> Tensor:
        """The clipping step of this stage, by mode.

        exact_hard: exact clip. soft: soft clip with knee width and tail slope (see ``leaky_clip``).
        straight_through: exact clip that passes the gradient through. surrogate: exact_hard, or soft
        during the soft pass.
        ``lo=None`` clips from above only (a minimum with ``hi``, a float or a tensor).
        """
        from ..modules.kernels.differentiable_ops import clip
        return clip(x, lo, hi, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)

    def _opcode_clip(self, x: Tensor, lo=None, hi=None) -> Tensor:
        """Clip of an opcode result (see ``_clip``): soft in soft mode, else the exact clip with its true gradient."""
        from ..modules.kernels.differentiable_ops import opcode_clip
        return opcode_clip(x, lo, hi, self.clip_softness, self.clip_grad, self.leaky, tail=self.soft_tail)

    def _keep_gradient(self, x: Tensor, exact: Tensor) -> Tensor:
        """``exact``, an exact clip of ``x`` written with torch ops (a clip, a minimum or a maximum):
        as it is, or in straight_through the same value with the gradient of ``x`` passed through."""
        if self.clip_grad:
            return exact
        from ..modules.kernels.differentiable_ops import keep_gradient
        return keep_gradient(x, exact)

    def _wrap_leaky(self, g, x: Tensor, lo=0.0, hi=1.0) -> Tensor:
        """``g(x)`` for a function that needs an in-range input. Soft mode: with ``u = soft_clip(x)``,
        ``g(clip(u)) + (u - clip(u))`` (``leaky_wrap``). Other modes: ``g(self._clip(x))``."""
        if self.leaky:
            from ..modules.kernels.differentiable_ops import leaky_wrap
            return leaky_wrap(g, x, lo, hi, self.clip_softness, self.clip_grad, tail=self.soft_tail)
        return g(self._clip(x, lo, hi))

    def surrogate_forward(self, run: Callable[[Tensor], Tensor], x: Tensor, metadata: Metadata) -> Tensor:
        """Mode "surrogate", while a graph is recorded: this stage's output for input ``x``.

        ``run(t)`` runs the stage on ``t`` with the clips as they are set. The default runs it as exact_hard
        and as soft and returns the exact values with the soft gradient (``surrogate_step``). Override it to
        opt out (``return run(x)`` gives the exact_hard gradient) or to compute both in one fused pass; the
        forward must stay the exact_hard one.
        """
        return surrogate_step(self, run, x)

    # True when output[..., i, j] depends only on input[..., i, j]: no neighborhood, no
    # dependence on position in the frame, no reduction over the image.
    pointwise: bool = False

    # Rest of the stage contract (see modisp.core.stages).
    receptive_field: Optional[int] = None
    needs_position: bool = False
    in_space: Optional[str] = None
    out_space: Optional[str] = None
    batch_independent: bool = True
    padding_safe: Optional[bool] = None     # None = decided by StageCaps (modisp.core.caps)
    global_stage: Optional[bool] = None
    temporal: bool = False          # reserved
    checkpointable: bool = True     # reserved

    def __init_subclass__(cls, **kwargs):
        """A subclass that implements ``forward(x[, meta[, state]])`` instead of ``_forward`` is a stage too.

        Its ``forward`` moves to ``_user_forward`` and ``_forward`` calls it, so the class keeps ``Stage.forward``:
        called on its own, the stage runs in its own mode and checks its ``required_metadata``, as in a pipeline.
        """
        super().__init_subclass__(**kwargs)
        inherited = getattr(cls, '_forward', None)
        if ('forward' in cls.__dict__ and '_forward' not in cls.__dict__
                and inherited in (Stage.__dict__.get('_forward'), Stage.__dict__.get('_forward_via_forward'), None)):
            mod = cls.__module__ or ''
            if not (mod.startswith('modisp.') and mod not in ('modisp.core.base', 'modisp.core.stages')):
                cls._user_forward = cls.__dict__['forward']     # a library stage keeps its own forward as it is
                del cls.forward
            cls._forward = Stage._forward_via_forward
            cls._forward_from_forward = True

    def _forward_via_forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        from .stages import call_kind, call_stage
        return call_stage(self, call_kind(self), x, metadata, None)

    # False for a module whose _forward torch.compile cannot trace.
    compilable: bool = True

    # A shape is compiled only after this many calls, and at most this many shapes (see compiled_forward).
    compile_min_repeats: int = 2
    compile_max_shapes: int = 8

    def is_identity(self, metadata: Metadata) -> bool:
        """True when _forward would return its input for this batch."""
        return False

    def input_rect(self, rect, metadata: Metadata, i: int, ctx):
        """Rectangle of this module's input needed for ``rect`` of its output.

        Used to plan crops. ``i`` is the image of ``metadata`` being planned and ``ctx`` its
        CropContext. The default is right for a module whose output pixel depends only on the
        same input pixel; one that reads neighbors or moves pixels must override it.
        """
        return rect

    def compiled_forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """torch.compile of ``_forward``, once per module. Fusing avoids writing every elementwise intermediate to memory."""
        # Compile only shapes that repeat, and a bounded number of them.
        key = tuple(x.shape)
        seen = self.__dict__.setdefault('_compile_shape_seen', {})
        seen[key] = seen.get(key, 0) + 1
        hot = self.__dict__.setdefault('_compile_shape_hot', set())
        if key not in hot:
            if seen[key] < self.compile_min_repeats or len(hot) >= self.compile_max_shapes:
                return self._forward(x, metadata)
            hot.add(key)

        fn = getattr(self, '_compiled_forward_fn', None)
        if fn is None:
            if not self.compilable:
                return self._forward(x, metadata)
            try:
                import torch._dynamo as _dynamo
                if _dynamo.config.cache_size_limit < 64:
                    _dynamo.config.cache_size_limit = 64
            except Exception:                       # pragma: no cover
                pass
            kwargs = dict(getattr(self, '_compile_kwargs', {}))
            kwargs.setdefault('dynamic', True)
            try:
                fn = torch.compile(self._forward, **kwargs)
            except Exception:                       # pragma: no cover
                fn = self._forward
            self._compiled_forward_fn = fn
        try:
            if x.dim() == 4:
                try:
                    from torch._dynamo import maybe_mark_dynamic
                    maybe_mark_dynamic(x, 2)
                    maybe_mark_dynamic(x, 3)
                except Exception:                   # pragma: no cover
                    pass
            return _call_compiled(fn, x, metadata)
        except Exception:
            # If the compiler fails on a shape or dtype, use eager from then on.
            self._compiled_forward_fn = self._forward
            return self._forward(x, metadata)

    def _extraction_keys(self) -> List[str]:
        """Metadata fields to extract when this module is run on DNG paths: the full dump minus
        the expensive fields it cannot consume (see ``fields.dump_keys_excluding_unused_expensive``)."""
        from ..metadata.fields import dump_keys_excluding_unused_expensive
        return dump_keys_excluding_unused_expensive(
            list(self.required_metadata) + list(getattr(self, 'optional_metadata', []))
        )

    def _validate_subclass(self):
        """Validate that subclass has defined required attributes."""
        base_forward = Stage._forward
        sub_forward = getattr(self.__class__, "_forward", None)
        if sub_forward is None or sub_forward == base_forward:
            raise TypeError(
                f"{self.__class__.__name__} must override the abstract method '_forward'."
            )

        name = type(self).__name__
        for attr in ('required_metadata', 'optional_metadata'):
            fields = getattr(self, attr, None)
            if fields is None:
                fields = ()
            if not isinstance(fields, (list, tuple)) or not all(isinstance(f, str) for f in fields):
                raise ValueError(f"{name}.{attr} must be a list or tuple of metadata field names (strings), "
                                 f"got {fields!r} (see modisp.Stage)")
            if not isinstance(fields, list):
                setattr(self, attr, list(fields))

    def forward(
        self,
        images: Union[str, List[str], Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
        metadata: Optional[Union[Dict[str, Any], List[Dict[str, Any]], Metadata]] = None,
        num_workers: Optional[int] = None,
    ) -> Union[Tensor, List[Tensor]]:
        """Run this stage on DNG path(s), a tensor or array, or a list of them.

        Args:
            images: DNG path(s) (metadata is extracted), (C, H, W) / (N, C, H, W) tensor, array,
                or list of tensors or arrays.
            metadata: dict, list of dicts or Metadata; required unless ``images`` are DNG paths.
            num_workers: threads for DNG loading/extraction. None = auto; 1 = sequential.

        Returns:
            A tensor for one input; a list of (C, h, w) tensors for a list input.
        """
        device = next(itertools.chain(self.parameters(), self.buffers()), torch.tensor(0)).device

        if (metadata is None and isinstance(images, Tensor)
                and hasattr(self, '_user_forward') and _stages.call_kind(self) == 1):
            n = images.shape[0] if images.dim() == 4 else 1           # forward(x) reads no metadata
            metadata = Metadata.from_dict([{'original_height': images.shape[-2], 'original_width': images.shape[-1]}] * n)
        batched_images, metadata_batch, padding_info = preprocess_inputs(
            images, metadata, device=device,
            num_workers=num_workers, desired_keys=self._extraction_keys(),
        )
        metadata_batch = _stage_view(self, metadata_batch)     # this stage's set_metadata, as in a pipeline

        self.validate_metadata(metadata_batch)

        x = self._prepare_input_tensor(batched_images)

        # Called on its own, a stage runs in its own mode, and so do the stages inside it.
        with _runs_as((self,), _settings_of(self)):
            result = run_in_mode(self, lambda t: self._forward(t, metadata_batch), x, metadata_batch)

        if padding_info is not None:
            from ..data.collate import unpad_output
            return unpad_output(result, padding_info)
        if isinstance(images, (list, tuple)):
            return list(result.unbind(0))
        return result

    @abstractmethod
    def _forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """The stage's computation: (N, C, H, W) tensor and Metadata in, tensor out."""
        raise NotImplementedError

    def set_metadata(self, **fields) -> 'Stage':
        """Metadata this stage reads instead of the call's: ``stage.set_metadata(exposure=1.0)``.

        Merged over the metadata of every call, for this stage only (fields derived from a set
        field are recomputed for it, as ``Metadata.replace`` does). Returns the stage.
        """
        self._metadata_overrides = {**(getattr(self, '_metadata_overrides', None) or {}), **fields}
        return self

    def clear_metadata(self) -> 'Stage':
        """Drop the overrides of ``set_metadata``."""
        self._metadata_overrides = {}
        return self

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add derived batch-level parameters (black level masks, curve parameters, ...) to ``metadata`` in place.

        Called once per pipeline forward, before the stage loop. Derived keys use a '_' prefix
        (e.g. '_lin_black_mask') to distinguish them from raw metadata. ``image_shape`` is (N, C, H, W).
        """
        pass

    def _prepare_input_tensor(self, x: Tensor) -> Tensor:
        """Ensure input is in (N, C, H, W) format."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input must be a torch.Tensor, but got {type(x)}")

        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        elif x.dim() == 4:
            pass
        else:
            raise ValueError(f"Input tensor must have 2-4 dimensions, got {x.dim()}")

        return x

    def set_trainable(self, trainable: bool):
        """Set ``requires_grad`` of the stage's parameters. Does not touch train()/eval() mode."""
        self.trainable = trainable
        for param in self.parameters():
            param.requires_grad = trainable

    def validate_metadata(self, metadata: Metadata) -> bool:
        """Validate that required metadata keys are present."""
        missing_keys = [key for key in self.required_metadata if key not in metadata]
        if missing_keys:
            raise MissingMetadataError(
                f"{self.__class__.__name__} requires metadata keys {missing_keys}, "
                f"but only got {metadata.keys(derived=True)}"
            )

    def extra_repr(self) -> str:
        parts = [f"trainable={self.trainable}", f"required_metadata={self.required_metadata}"]
        if self.optional_metadata:
            parts.append(f"optional_metadata={self.optional_metadata}")
        return ", ".join(parts)


_P = TypeVar('_P', bound='Pipeline')


# Default instances behind StandardPipeline(x, meta) and modisp.render, one set per thread
# (a pipeline caches per-call state, so threads cannot share one).
_DEFAULT_INSTANCES = threading.local()


def _freeze(value):
    """Hashable form of constructor kwargs (lists -> tuples, dicts -> sorted item tuples)."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    hash(value)
    return value


def _stack_metadata_list(images, metadata):
    """A list of Metadata for a list of images becomes one stacked Metadata (images of one shape only)."""
    if not (isinstance(metadata, (list, tuple)) and metadata and all(isinstance(m, Metadata) for m in metadata)):
        return metadata
    if isinstance(images, (list, tuple)):
        shapes = {tuple(i.shape) for i in images if isinstance(i, (Tensor, np.ndarray))}
        if len(shapes) > 1 or any(isinstance(i, str) for i in images) and shapes:
            raise ValueError("A list of Metadata goes with images of one shape; these differ. Stack the "
                             "metadata with Metadata.stack([...]) after batching equal-shape images, or "
                             "render each image with its own Metadata in a separate call.")
    return Metadata.stack(list(metadata))


def _input_device(images) -> torch.device:
    """Device of the first tensor in ``images``; CPU for paths."""
    if isinstance(images, (list, tuple)) and images:
        images = images[0]
    return images.device if isinstance(images, Tensor) else torch.device('cpu')


# A list of at least this many paths gets one PerformanceHint pointing at the dataset renderer.
PATHS_HINT = 50


def _check_raw_dtype(images, device: torch.device) -> None:
    """Reject raw tensors the render cannot take: float16/bfloat16 anywhere, float64 on MPS."""
    for x in (images if isinstance(images, (list, tuple)) else (images,)):
        if not isinstance(x, Tensor):
            continue
        if x.dtype in (torch.float16, torch.bfloat16):
            raise ModispError(f"Pipeline: {x.dtype} raw input is not supported; use float32 or float64.")
        if x.dtype == torch.float64 and device.type == 'mps':
            raise ModispDeviceError("Pipeline: MPS does not support float64; use float32 or the CPU.")


def _as_output(out):
    """One (N, C, H, W) tensor when all outputs share a shape, else a list of (C, h, w) tensors.
    The internal form; ``_shape_output`` gives the caller's."""
    if isinstance(out, (list, tuple)) and out and all(isinstance(o, Tensor) for o in out):
        if len({(o.shape, o.dtype, o.device) for o in out}) == 1:
            return torch.stack(out)
        return list(out)
    return out


class _Keep(tuple):
    """The stage names a trace keeps. True even when empty: an empty selection still traces."""

    def __bool__(self) -> bool:
        return True


def _coerce_images(images):
    """The input forms a call accepts, as the ones the render reads: path-likes become str, a tuple a list,
    and a (1, C, H, W) item of a list (a ``load_raw`` tensor) a (C, H, W) tensor."""
    if isinstance(images, os.PathLike):
        return os.fspath(images)
    if isinstance(images, tuple):
        images = list(images)
    if isinstance(images, list):
        return [os.fspath(i) if isinstance(i, os.PathLike)
                else i[0] if isinstance(i, Tensor) and i.dim() == 4 and i.shape[0] == 1 else i
                for i in images]
    return images


def _wants_list(images, crop) -> bool:
    """A list of inputs or a list of crops gives a list; one input with one crop (or none) a tensor."""
    if isinstance(images, (list, tuple)):
        return True
    from ..crops.tiles import TileSet
    return isinstance(images, TileSet) or isinstance(crop, (list, tuple))


def _shape_output(out, as_list: bool):
    """The call's output as the caller gets it: a list of (C, h, w) tensors, or one (N, C, H, W) tensor."""
    if as_list:
        if isinstance(out, Tensor):
            return list(out.unbind(0)) if out.dim() == 4 else [out]
        return list(out)
    if isinstance(out, Tensor):
        return out
    if len({(o.shape, o.dtype, o.device) for o in out}) == 1:
        return torch.stack(list(out))
    sizes = sorted({tuple(o.shape[-2:]) for o in out})
    raise ValueError(f"The images of this batch render to different sizes {sizes}, which do not fit one tensor; "
                     "pass them as a list to get a list of outputs")


def _stage_extents(x: Tensor, metadata) -> Optional[List[Tuple[int, int]]]:
    """Per-image (h, w) of the valid pixels of the padded batch ``x`` at this point of the pipeline, or
    None when no image is padded. Taken from the call's geometry record: input extents (raw extents,
    crop windows) scaled by the demosaic's size change; after DefaultCrop, the recorded output sizes."""
    N, _, H, W = x.shape
    geom = Geometry.of(metadata, N) if metadata is not None else None
    sizes = geom.output_sizes(N) if geom is not None else None
    if sizes is not None:
        ext = [(min(int(h), H), min(int(w), W)) for h, w in sizes]
    else:
        raw = geom.input_extents(H, W) if geom is not None else [(H, W)] * N
        sv = max(1, round(H / max(h for h, _ in raw)))
        sh = max(1, round(W / max(w for _, w in raw)))
        ext = [(min(h * sv, H), min(w * sh, W)) for h, w in raw]
    if len(ext) != N or all(h == H and w == W for h, w in ext):
        return None
    return ext


def _image_view(metadata, i: int, n: int):
    """``metadata`` restricted to image ``i`` of an ``n``-image batch (derived ``_`` fields included)."""
    if metadata is None or not hasattr(metadata, 'tensors'):
        return metadata
    view = metadata.copy()

    def pick(v):
        if isinstance(v, Geometry):
            return v.select(i) if len(v) == n else v
        if isinstance(v, Tensor):
            return v[i:i + 1] if v.dim() > 0 and v.shape[0] == n else v
        if isinstance(v, dict) and v and all(isinstance(t, Tensor) for t in v.values()):
            return {k: pick(t) for k, t in v.items()}
        if isinstance(v, list) and len(v) == n:
            return [v[i]]
        return v
    view.tensors = {k: pick(v) for k, v in metadata.tensors.items()}
    view._uniform = {k: True for k in view.tensors}
    view._batch_size = 1
    view._list_cache = {}
    return view


def split_call_kwargs(cls, kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split kwargs into (constructor kwargs, forward kwargs) by the names ``cls.forward`` takes.

    A keyword that neither ``forward`` nor ``cls.__init__`` takes raises a TypeError naming it.
    """
    call_names = set(inspect.signature(cls.forward).parameters) - {'self'}
    ctor = {k: v for k, v in kwargs.items() if k not in call_names}
    params = inspect.signature(cls.__init__).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        unknown = [k for k in ctor if k not in params]
        if unknown:
            k = unknown[0]
            if _is_metadata_field(k):
                raise TypeError(f"'{k}' is a metadata field, not a call option: use "
                                f"meta.replace({k}=...) or pipe.set_metadata({k}=...)")
            raise TypeError(
                f"{cls.__name__}() got an unexpected keyword argument '{k}'. Call options: "
                f"{', '.join(sorted(call_names - {'images', 'metadata'}))}. "
                f"Constructor options: {', '.join(sorted(p for p in params if p not in ('self', 'kwargs')))}.")
    return ctor, {k: v for k, v in kwargs.items() if k in call_names}


def _is_metadata_field(name: str) -> bool:
    """Whether ``name`` is a field the metadata schema knows (``Metadata.replace(name=...)`` is meaningful)."""
    from ..metadata.fields import FIELD_REGISTRY
    from ..metadata.schema import MetadataSchema
    return name in FIELD_REGISTRY or name in MetadataSchema.DEFAULT_SCHEMA


def default_instance(cls, ctor_kwargs: Dict[str, Any], device) -> 'Pipeline':
    """A ``cls(**ctor_kwargs)`` on ``device``, built once per (class, kwargs, device) in this thread."""
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ModispDeviceError("cuda requested but not available; use device='cpu' (or 'mps' on Apple silicon)")
    try:
        # "hard" is an alias of "exact_hard": both share one cached pipeline.
        key = (cls, _freeze({k: (_MODE_ALIASES.get(v, v) if k == 'mode' and isinstance(v, str) else v)
                             for k, v in ctor_kwargs.items()}), str(device))
    except TypeError:                   # unhashable kwargs: build one for this call only
        return type.__call__(cls, **ctor_kwargs).to(device)
    cache = _DEFAULT_INSTANCES.__dict__.setdefault('pipelines', {})
    inst = cache.get(key)
    if inst is None:
        inst = cache[key] = type.__call__(cls, **ctor_kwargs).to(device)
    return inst


class _PipelineMeta(ABCMeta):
    """Lets ``StandardPipeline(x, meta)`` render, as Fig. 1(d) of the paper prints it.

    Any positional argument means data: the call is shorthand for ``StandardPipeline()(x, meta)``, run on
    a default instance cached per (class, constructor kwargs, input device, thread). Keyword arguments
    that ``forward`` takes (``crop``, ``return_intermediates``, ...) go to the call, the rest to the
    constructor. Without positional arguments the class is constructed as usual (all its constructor
    arguments are keyword-only).
    """

    @overload
    def __call__(cls: Type[_P], **kwargs: Any) -> _P: ...

    @overload
    def __call__(cls, images: Any, /, *args: Any, **kwargs: Any) -> Tensor: ...

    def __call__(cls, *args, **kwargs):
        if not args:
            return super().__call__(**kwargs)
        ctor, call = split_call_kwargs(cls, kwargs)
        return default_instance(cls, ctor, _input_device(args[0]))(*args, **call)


class Pipeline(_Settings, nn.Module, ABC, metaclass=_PipelineMeta):
    """Base class of pipelines: an ordered, named sequence of stages.

    Subclasses define a MODULES list; ``modules=`` overrides it per instance. Entries are:
    - registered names (e.g. 'demosaic', 'gamma_correction'; aliases accepted)
    - module classes (built with the pipeline's options if they are Stages)
    - module instances (used as they are)
    - (name or class, kwargs) pairs: extra constructor kwargs for that stage

    Example:
        class MyPipeline(Pipeline):
            MODULES = [
                'linearization',
                'demosaic',
                'gamma_correction',
                MyCustomModule,
            ]

        pipe = StandardPipeline()
        pipe.stages["tone_map"]                      # the stage (aliases work: "gamma")
        pipe.replace("tone_map", MyToneNet())        # any nn.Module: forward(x), (x, meta) or (x, meta, state)
        pipe.insert_after("demosaic", Blur())
        tail = pipe["demosaic":]                     # a Pipeline sharing the same stage objects
        srgb = StandardPipeline(raw, meta)           # shorthand for StandardPipeline()(raw, meta)

    Stage names are canonical (``tone_map``, ``hue_sat_map``; see modisp.modules.STAGE_ALIASES).
    """

    MODULES: List[Union[str, Type]] = []

    def __init__(
        self,
        *,
        modules: Optional[Sequence[Any]] = None,
        include: Optional[List[str]] = None,
        exclude: Optional[List[str]] = None,
        output_space: Optional[str] = None,
        trainable: bool = False,
        name: Optional[str] = None,
        mode: str = "exact_hard",
        softness: float = 1.0,
        metadata_cache_dir: Optional[str] = None,
        checkpoint: bool = False,
        soft_tail: Optional[float] = None,
    ):
        """All arguments are keyword-only (a positional argument means data, see _PipelineMeta).

        Args:
            modules: stage specs replacing the class's MODULES (see the class docstring).
            include: keep only these stages (names or aliases).
            exclude: drop these stages.
            output_space: output color space of the final color space transformation: "srgb"
                (default), "p3", "prophoto", ... (see modisp.color).
            trainable: whether the stage parameters require grad (default False); metadata is made learnable
                with ``meta.learnable(...)``. It does not change train()/eval() mode.
            name: pipeline name (default: class name).
            mode: "exact_hard" (default), "soft", "surrogate" or "straight_through" (see modisp.core.modes).
                Every stage runs in the pipeline's mode while it runs it.
            softness: knee width in [0, 1] (default 1.0) for "soft" and "surrogate". Change it during training
                with ``set_softness`` or ``modisp.SoftnessSchedule``.
            soft_tail: Advanced. The slope past a limit in "soft" and "surrogate", a float in (0, 1] (None: the
                module constant ``DEFAULT_SOFT_TAIL``, 1e-2). Ignored by the other modes. Passed to every stage;
                change it with ``set_soft_tail``.
            checkpoint: gradient checkpointing per stage (default False): less memory, slower backward. A stage
                can opt out with ``checkpointable = False``. See ``Pipeline.checkpoint``.
            metadata_cache_dir: caches the extracted metadata on disk, so repeated renders of the same files skip
                extraction. None falls back to ``MODISP_METADATA_CACHE_DIR``; caching is off if unset.

        Raises:
            Any error a stage raises while being constructed.
        """
        super().__init__()

        mode, softness = _resolve_mode(mode, softness)

        # Passed to all stages as ``output_space``; only the color space transform and gamma use it.
        output_space = "srgb" if output_space is None else output_space

        if output_space not in DISPLAY_SPACES:
            raise ValueError(_bad_space(output_space, "output_space"))

        self.trainable = trainable
        self.checkpoint = bool(checkpoint)
        self.mode, self.softness = mode, softness
        self.soft_tail = _resolve_soft_tail(soft_tail)
        self.output_space = output_space
        self.name = name or self.__class__.__name__
        self.metadata_cache_dir = metadata_cache_dir or _default_metadata_cache_dir()
        self._extractor = None
        self._encoder = None

        # _module_list and _module_names always change together (see the editing methods).
        self._module_list = nn.ModuleList()
        self._module_names: List[str] = []

        include = None if include is None else {_stages.canonical(n) for n in include}
        exclude = None if exclude is None else {_stages.canonical(n) for n in exclude}
        common = dict(trainable=trainable, mode=mode, softness=softness,
                      output_space=output_space, soft_tail=self.soft_tail)
        built = []
        specs = [(self._resolve_stage(s), s) for s in (self.MODULES if modules is None else modules)]
        valid = [_stages.canonical(n) for (n, _), _s in specs]
        for label, wanted in (("include", include), ("exclude", exclude)):
            unknown = sorted(w for w in (wanted or ()) if w not in valid)
            if unknown:
                close = difflib.get_close_matches(unknown[0], valid, n=1, cutoff=0.6)
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                raise UnknownStageError(f"{label}= has unknown stage name(s) {unknown} for "
                                        f"{type(self).__name__}{hint} Stages are {valid}")
        for (module_name, make), module_spec in specs:

            if include is not None and _stages.canonical(module_name) not in include:
                continue
            if exclude is not None and _stages.canonical(module_name) in exclude:
                continue

            module = make(common)
            if module is None:          # an instance, used as it is
                module = module_spec
                self._check_stage_mode(module)
            else:
                _built_by_pipeline(module)
                built.append(module)
            module_name = self._unique_name(module_name)
            _stages.call_kind(module)
            self._module_list.append(module)
            self._module_names.append(module_name)

        if not trainable:
            for module in built:
                self._set_module_trainable(module, False)
        for module in self._module_list:
            _caps.compute_caps(module)
        _stages.check_order(self._module_names, list(self._module_list))

    def _resolve_stage(self, module_spec) -> Tuple[str, Callable[[Dict[str, Any]], Optional[nn.Module]]]:
        """(stage name, maker) for one MODULES entry; maker(common kwargs) builds the module, or
        returns None for an instance that is used as it is."""
        if isinstance(module_spec, nn.Module):
            return self._default_name(module_spec), lambda common: None
        extra = {}
        if isinstance(module_spec, tuple):
            module_spec, extra = module_spec
            given = sorted(k for k in ('mode', 'softness', 'soft_tail') if k in extra)
            if given:
                raise ValueError(f"Stage spec {module_spec!r} sets {', '.join(given)}: every stage runs in the "
                                 "pipeline's mode, softness and soft_tail; pass them to the pipeline")
        module_name, module_class = self._resolve_module(module_spec)

        def make(common):
            kwargs = {**common, **extra} if issubclass(module_class, Stage) else dict(extra)
            try:
                return module_class(**kwargs)
            except Exception as e:
                raise type(e)(f"Failed to create module '{module_name}': {e}") from e
        return module_name, make

    def _resolve_module(self, module_spec: Union[str, Type]) -> Tuple[str, Type]:
        """Resolve a registered name or a class to (name, class)."""
        from ..modules import stage_class

        if isinstance(module_spec, str):
            return _stages.canonical(module_spec), stage_class(module_spec)
        elif isinstance(module_spec, type):
            return self._default_name(module_spec), module_spec
        else:
            raise TypeError(
                f"Module spec must be str, class, instance or (name, kwargs), got {type(module_spec)}"
            )

    @staticmethod
    def _default_name(module) -> str:
        """Registry name of a module (class or instance), else its class name in snake_case."""
        from ..modules import registered_name
        cls = module if isinstance(module, type) else type(module)
        name = registered_name(cls)
        if name is None:
            return _stages.snake_case(cls.__name__)
        return name

    def _unique_name(self, name: str) -> str:
        """``name``, or ``name_2``, ``name_3``, ... when a stage (or an alias of it) already has it."""
        taken = {_stages.canonical(n) for n in self._module_names}
        if _stages.canonical(name) not in taken:
            return name
        k = 2
        while f"{name}_{k}" in taken:
            k += 1
        return f"{name}_{k}"


    @property
    def stages(self) -> StageDict:
        """The stages by name (a StageDict): ``pipe.stages["tone_map"]``, ``del pipe.stages["tone_map"]``."""
        return StageDict(self)

    @property
    def modules(self) -> StageDict:
        """Alias of ``stages`` (paper Fig. 3c). Calling it still gives nn.Module.modules()."""
        return StageDict(self)

    def names(self) -> List[str]:
        """Stage names in pipeline order."""
        return list(self._module_names)

    @property
    def required_fields(self) -> List[str]:
        """Sorted metadata fields the stages require."""
        return self._get_required_metadata()

    def _position(self, key: Union[int, str]) -> int:
        """List position of a stage given by position or by name (aliases accepted)."""
        if isinstance(key, bool) or not isinstance(key, (int, str)):
            raise TypeError(f"Stage keys are names or integer positions, got {type(key).__name__}")
        if isinstance(key, int):
            n = len(self._module_list)
            if not -n <= key < n:
                raise IndexError(f"Stage index {key} out of range for {n} stages")
            return key % n
        if key in self._module_names:
            return self._module_names.index(key)
        want = _stages.canonical(key)
        for k, n in enumerate(self._module_names):
            if _stages.canonical(n) == want:
                return k
        close = difflib.get_close_matches(key, self._module_names, n=1, cutoff=0.6)
        hint = f" (did you mean '{close[0]}'?)" if close else ""
        raise UnknownStageError(f"No stage '{key}' in {type(self).__name__}{hint} Stages are {self._module_names}")

    def index(self, name: str) -> int:
        """Position of the stage called ``name`` (aliases accepted)."""
        if '.' in name:
            raise ValueError(f"'{name}' is a nested stage; call index() on its container")
        return self._position(name)

    def insert(self, where: Union[int, str], stage: Any, *, name: Optional[str] = None) -> 'Pipeline':
        """Insert ``stage`` before the stage called ``where``, or before position ``where``. Returns self.

        ``stage`` is an instance, a registered name or a ``(name, kwargs)`` pair; an instance is any
        nn.Module (see modisp.core.stages for how it is called). It is registered, so ``.to()``,
        ``parameters()`` and ``state_dict()`` include it. ``name`` defaults to the registry name or the class
        name in snake_case. Warns with StageCompatibilityWarning when its space tags do not fit its neighbors.
        """
        if isinstance(where, int) and not isinstance(where, bool):
            n = len(self._module_list)
            position = max(0, min(n, where + n if where < 0 else where))
        else:
            position = self._position(where)
        return self._insert(position, stage, name)

    def insert_after(self, anchor: str, stage: Any, *, name: Optional[str] = None) -> 'Pipeline':
        """Insert ``stage`` right after the stage ``anchor`` (``stage`` and ``name`` as in ``insert``). Returns self."""
        return self._insert(self._position(anchor) + 1, stage, name)

    def append(self, stage: Any, *, name: Optional[str] = None) -> 'Pipeline':
        """Add ``stage`` as the last stage (``stage`` and ``name`` as in ``insert``). Returns self."""
        return self._insert(len(self._module_list), stage, name)

    def replace(self, old: Union[str, int], stage: Any, *, name: Optional[str] = None) -> 'Pipeline':
        """Put ``stage`` in place of the stage ``old``. It keeps the name unless ``name`` is given. Returns self."""
        return self._replace(old, stage, name)

    def remove(self, *names: Union[str, int]) -> 'Pipeline':
        """Remove the stages called ``names``; all must exist, or none is removed. Returns self."""
        if not names:
            raise TypeError("remove() needs at least one stage name")
        for position in sorted({self._position(n) for n in names}, reverse=True):
            self._remove(position)
        return self

    def copy(self) -> 'Pipeline':
        """An independent deep copy: parameters, buffers and stage lists are not shared with this pipeline.

        Forward hooks are copied as torch copies them, so a hook closure still refers to what it captured.
        ``set_metadata`` overrides that are tensors with a graph (not leaves) cannot be copied: the copy holds
        them detached, as plain values (a leaf with ``requires_grad`` is copied and stays a leaf).
        """
        memo = {}
        for m in self.modules():
            for value in (getattr(m, '_metadata_overrides', None) or {}).values():
                _detach_nonleaves(value, memo)
        new = copy.deepcopy(self, memo)
        new.__dict__.pop('_fused_fns', None)
        # Compiled stage functions close over the original stage; the copy compiles its own.
        for m in new.modules():
            for attr in ('_compiled_forward_fn', '_compile_shape_seen', '_compile_shape_hot'):
                m.__dict__.pop(attr, None)
        _invalidate_plans(new)
        return new

    def _check_stage_mode(self, module) -> None:
        """Warn when a stage built with its own ``mode=`` joins a pipeline that runs another mode."""
        if isinstance(module, Stage) and module.__dict__.get('_mode_given') and module.mode != self.mode:
            _warn(type(module).__name__, f"built with mode={module.mode!r}, but a pipeline runs every stage in "
                  f"its own mode, here {self.mode!r}",
                  "pass mode= to the pipeline; a stage's own mode applies only when it is called on its own")

    def _build_stage(self, module) -> nn.Module:
        """``module`` as an instance: a registered name or (name, kwargs) is built as in __init__."""
        if not isinstance(module, (str, tuple)):
            return module           # an instance (a class is rejected by _check_module)
        common = dict(trainable=self.trainable, mode=self.mode, softness=self.softness,
                      output_space=self.output_space, soft_tail=self.soft_tail)
        built = self._resolve_stage(module)[1](common)
        _built_by_pipeline(built)
        if not self.trainable:
            self._set_module_trainable(built, False)
        ref = next(self.parameters(), next(self.buffers(), None))
        if ref is not None:
            built = built.to(ref.device, ref.dtype if ref.is_floating_point() else None)
        return built

    def _insert(self, position: int, module: Any, name: Optional[str]) -> 'Pipeline':
        module = self._build_stage(module)
        self._check_stage_mode(module)
        name = self._stage_name(module, name)
        _stages.call_kind(module)
        _caps.compute_caps(module)
        self._module_list.insert(position, module)
        self._module_names.insert(position, name)
        self._edited(position)
        return self

    def _replace(self, key: Union[str, int], module: Any, name: Optional[str]) -> 'Pipeline':
        module = self._build_stage(module)
        self._check_module(module)
        self._check_stage_mode(module)
        position = self._position(key)
        if name is not None:
            name = self._stage_name(module, name, skip=position)
        _stages.call_kind(module)
        _caps.compute_caps(module)
        self._module_list[position] = module
        if name is not None:
            self._module_names[position] = name
        self._edited(position)
        return self

    def _remove(self, key: Union[str, int]) -> 'Pipeline':
        position = self._position(key)
        del self._module_list[position]
        del self._module_names[position]
        self._edited(position)
        return self

    @staticmethod
    def _check_module(module) -> None:
        if not isinstance(module, nn.Module):
            raise TypeError(f"Stages are nn.Module instances, got {type(module).__name__}"
                            + (" (a class: instantiate it)" if isinstance(module, type) else ""))

    def _stage_name(self, module: nn.Module, name: Optional[str], skip: Optional[int] = None) -> str:
        """Name for a stage being added: ``name`` (must be free) or a deduplicated default."""
        self._check_module(module)
        if name is None:
            return self._unique_name(self._default_name(module))
        if not isinstance(name, str) or not name or '.' in name:
            raise ValueError(f"Stage names are non-empty strings without '.', got {name!r}")
        name = _stages.canonical(name)
        try:
            taken = self._position(name)
        except KeyError:
            return name
        if taken != skip:
            raise ValueError(f"A stage named '{name}' already exists; pass another name")
        return name

    def _edited(self, position: int) -> None:
        """After an edit: drop fused compiled chains and check the space tags around ``position``."""
        self.__dict__.pop('_fused_fns', None)
        _invalidate_plans(self)
        _stages.check_neighbours(self._module_names, list(self._module_list), position)

    def set_softness(self, softness: float, soft_tail: Optional[float] = None) -> 'Pipeline':
        """Set the pipeline's softness (for annealing); the next forward runs every stage with it.

        In "soft" and "surrogate" softness is the knee width; ``softness=0`` runs the exact_hard code path
        (the tail goes with it). ``soft_tail``, if given, also sets the tail slope (see ``set_soft_tail``).
        In "exact_hard" and "straight_through" softness has no effect. The stages keep their own softness,
        which they use only when called on their own. See ``modisp.SoftnessSchedule``. Returns the pipeline.
        """
        _, softness = _resolve_mode(self.mode, softness)
        if soft_tail is not None:
            self.soft_tail = _resolve_soft_tail(soft_tail)
        self.softness = softness
        return self

    def set_soft_tail(self, soft_tail: float) -> 'Pipeline':
        """Set the pipeline's tail slope ``eps`` of "soft" and "surrogate" (a float in (0, 1]). Returns the pipeline."""
        self.soft_tail = _resolve_soft_tail(soft_tail)
        return self

    def caps(self, name: Union[str, int, None] = None):
        """The StageCaps of stage ``name``, or a name -> StageCaps dict (see modisp.core.caps)."""
        if name is None:
            return {n: _caps.stage_caps(m) for n, m in zip(self._module_names, self._module_list)}
        return _caps.stage_caps(self._module_list[self._position(name)])

    def set_caps(self, name: Union[str, int], **fields) -> 'Pipeline':
        """Declare capabilities of stage ``name`` yourself (they win over probes and survive ``_recheck``).

        ``pipe.set_caps("my_net", receptive_field=7, padding_safe=False)``; fields: receptive_field,
        global_stage, padding_safe, batch_independent, in_channels, out_channels, in_space, out_space, scale.
        """
        _caps.set_override(self._module_list[self._position(name)], **fields)
        _invalidate_plans(self)
        return self

    def _recheck(self, name: Union[str, int, None] = None) -> 'Pipeline':
        """Recompute and re-probe the caps of stage ``name`` or of every stage; use after changing a stage in place."""
        mods = self._module_list if name is None else [self._module_list[self._position(name)]]
        for m in mods:
            _caps.compute_caps(m)
        _invalidate_plans(self)
        return self

    def set_metadata(self, **fields) -> 'Pipeline':
        """Metadata fields every stage reads instead of the call's: ``pipe.set_metadata(exposure=0.5)``.

        Exactly ``meta.replace(**fields)`` on every call's metadata (derived fields recomputed), for
        paths, dicts, Metadata and crops. A stage's own ``set_metadata`` wins for that stage. Returns self.
        """
        self._metadata_overrides = {**(getattr(self, '_metadata_overrides', None) or {}), **fields}
        return self

    def clear_metadata(self) -> 'Pipeline':
        """Drop the overrides of ``set_metadata``."""
        self._metadata_overrides = {}
        return self

    def _with_overrides(self, metadata: Metadata) -> Metadata:
        """``metadata`` with the pipeline's ``set_metadata`` overrides applied (a copy; applied once per copy)."""
        overrides = getattr(self, '_metadata_overrides', None)
        if not overrides or metadata.__dict__.get('_applied_overrides') is overrides:
            return metadata
        out = metadata.replace(**overrides)
        out._applied_overrides = overrides
        return out

    def _with_stages(self, names: List[str], modules: List[nn.Module], outer=None) -> 'Pipeline':
        """A plain Pipeline with these stages (the same objects) and this pipeline's configuration.

        ``outer``: (stages before, stages after), each a list of (name, module), in the pipeline the new
        one was cut from (see ``_outer``)."""
        new = Pipeline(trainable=self.trainable, mode=self.mode, softness=self.softness,
                       output_space=self.output_space, name=self.name,
                       metadata_cache_dir=self.metadata_cache_dir, checkpoint=self.checkpoint,
                       soft_tail=self.soft_tail)
        for attr in ('_use_compile', '_compile_kwargs', 'strip_pixels', 'stream_paths', 'fuse_compiled',
                     'aggressive_memory_cleanup'):
            if attr in self.__dict__:
                setattr(new, attr, self.__dict__[attr])
        if getattr(self, '_metadata_overrides', None):
            new._metadata_overrides = dict(self._metadata_overrides)
        for n, m in zip(names, modules):
            new._module_list.append(m)
            new._module_names.append(new._unique_name(n))
        if outer is not None and (outer[0] or outer[1]):
            new._outer = (tuple(outer[0]), tuple(outer[1]))
        return new

    # The stages around a slice in the pipeline it was cut from: ((name, module) before, (name, module) after).
    # Crops on the slice are planned on the whole sequence (modisp.crops.render).
    _outer: Tuple[Tuple, Tuple] = ((), ())

    def __getitem__(self, key: Union[int, str, slice]) -> Union[nn.Module, 'Pipeline']:
        """``pipe["tone_map"]`` / ``pipe[3]``: the stage. ``pipe[2:5]``, ``pipe[:"tone_map"]``: a new Pipeline
        sharing the stages. An integer end follows Python (the stop is excluded), a name end is included;
        each end of a mixed slice keeps its own rule. See docs/02-pipelines.md."""
        if not isinstance(key, slice):
            return self.stages[key]
        if key.step is not None:
            raise TypeError("Pipeline slices take no step")
        start, stop = self._slice_bounds(key.start, key.stop)
        pairs = list(zip(self._module_names, self._module_list))
        before, after = self._outer
        outer = (list(before) + pairs[:start], pairs[stop:] + list(after)) if start < stop else (before, after)
        return self._with_stages(self._module_names[start:stop], list(self._module_list)[start:stop], outer)

    def _slice_bounds(self, start, stop) -> Tuple[int, int]:
        """List positions [start, stop) of a slice: integers as Python slices them, a name stop included."""
        n = len(self._module_list)
        for v in (start, stop):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, str))):
                raise TypeError(f"Pipeline slices take stage names or integers, got {type(v).__name__}")
        lo, hi, _ = slice(start if not isinstance(start, str) else None,
                          stop if not isinstance(stop, str) else None).indices(n)
        if isinstance(start, str):
            lo = self._position(start)
        if isinstance(stop, str):
            hi = self._position(stop) + 1
        return lo, max(lo, hi)

    def split(self, *, before: Union[int, str]) -> Tuple['Pipeline', 'Pipeline']:
        """``(front, back)``: the stages before ``before`` (a stage name or a position) and the rest.

        ``front + back`` runs the same stages as this pipeline. A crop passed to both renders that crop:
        ``back(front(raw, meta, crop=c), meta, crop=c)`` equals ``pipe(raw, meta, crop=c)`` (docs/02-pipelines.md).
        """
        k = self._position(before) if isinstance(before, str) else self._slice_bounds(before, None)[0]
        return self[:k], self[k:]

    def __add__(self, other) -> 'Pipeline':
        """``pipe_a + pipe_b`` (or ``+ module``): a new Pipeline running both, sharing their stages."""
        if isinstance(other, Pipeline):
            names, mods = other._module_names, list(other._module_list)
            after = other._outer[1]
        elif isinstance(other, nn.Module):
            names, mods = [self._default_name(other)], [other]
            after = self._outer[1]
        else:
            return NotImplemented
        for m in mods:
            _caps.stage_caps(m)
        new = self._with_stages(self._module_names + list(names), list(self._module_list) + mods,
                                (self._outer[0], after))
        new._edited(len(self._module_list))
        return new

    def __radd__(self, other) -> 'Pipeline':
        if not isinstance(other, nn.Module):
            return NotImplemented
        _caps.stage_caps(other)
        new = self._with_stages([self._default_name(other)] + self._module_names, [other] + list(self._module_list),
                                self._outer)
        new._edited(1)
        return new

    def __len__(self) -> int:
        return len(self._module_list)

    def __contains__(self, item) -> bool:
        """``"tone_map" in pipe`` (a stage name, aliases accepted) or ``stage in pipe`` (a stage module)."""
        if isinstance(item, str):
            try:
                self._position(item)
            except (KeyError, IndexError):
                return False
            return True
        return any(m is item for m in self._module_list)

    def __iter__(self):
        """Iterate over the stages (modules), like nn.Sequential."""
        return iter(self._module_list)


    def _extract_metadata(
        self,
        dng_paths: Union[str, List[str]],
        keys: Optional[Union[str, List[str]]] = None,
        num_workers: Optional[int] = None,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """Extract metadata from DNG file(s): a dict for one path, a list of dicts for a list.

        Args:
            keys: extract only these fields (plus prerequisites); 'required' means the fields the
                stages declare as required/optional. None = full extraction.
            num_workers: threads for several files. None = min(n_files, cpu_count, 8); 1 = sequential.
        """
        from ..metadata.extractor import MetadataExtractor
        if self._extractor is None:
            self._extractor = MetadataExtractor(cache_dir=self.metadata_cache_dir, memory_cache=True)

        if keys == 'required':
            keys = self._get_required_metadata(include_optional=True)

        if isinstance(dng_paths, str):
            return self._extractor.extract_from_file(dng_paths, desired_keys=keys)
        return self._extractor.extract_from_files(dng_paths, desired_keys=keys,
                                                  num_workers=num_workers)

    def _get_metadata_batch(
        self,
        metadata: Union[Dict[str, Any], List[Dict[str, Any]]],
        device: Optional[torch.device] = None,
    ) -> Metadata:
        """Encode metadata dict(s) into a Metadata (uniformity flags detected). ``device`` defaults to the pipeline's."""
        from ..metadata.encoder import MetadataEncoder
        if self._encoder is None:
            self._encoder = MetadataEncoder()

        if device is None:
            device = self._device()

        if isinstance(metadata, dict):
            metadata = [metadata]

        return self._with_overrides(self._encoder.encode_batch(metadata, device=device))

    def _get_metadata_batch_preprocessed(
        self,
        metadata: Union[Dict[str, Any], List[Dict[str, Any]], Metadata],
        image_shape: Tuple[int, ...],
        device: Optional[torch.device] = None,
        num_workers: Optional[int] = None,
    ) -> Metadata:
        """Encode metadata and run every stage's preprocess_metadata (derived '_' keys).

        The result can be reused across forward() calls with the same image shape and metadata.

        Args:
            image_shape: image batch shape (N, C, H, W).
            device: defaults to the pipeline's.
            num_workers: threads for the preprocess_metadata calls. None = sequential.
        """
        metadata = as_metadata(metadata)
        if isinstance(metadata, Metadata):
            metadata_batch = self._with_overrides(metadata)
        else:
            metadata_batch = self._get_metadata_batch(metadata, device=device)

        if device is not None:
            metadata_batch = metadata_batch.to(device)

        self._run_metadata_preprocessing(metadata_batch, image_shape, num_workers)

        return metadata_batch

    def _prepare_metadata(
        self,
        metadata: Union[str, List[str], Dict[str, Any], List[Dict[str, Any]], Metadata],
        image_shape: Optional[Tuple[int, ...]] = None,
        device: Optional[torch.device] = None,
        num_workers: Optional[int] = None,
    ) -> Metadata:
        """DNG path(s), dict(s) or Metadata in, ready-to-use Metadata out.

        Runs extraction (level 1), encoding (level 2) and derived-parameter preprocessing (level 3)
        as needed; ``_extract_metadata`` / ``_get_metadata_batch`` / ``_get_metadata_batch_preprocessed``
        do one level each, for caching intermediate results.

        Args:
            image_shape: image batch shape (N, C, H, W). If given, preprocessing runs (level 3);
                if None the batch is returned encoded only (level 2).
            device: defaults to the pipeline's.
            num_workers: threads for extraction/preprocessing. None = auto; 1 = sequential.
        """
        if isinstance(metadata, str) or (
            isinstance(metadata, list) and len(metadata) > 0 and isinstance(metadata[0], str)
        ):
            metadata = self._extract_metadata(metadata, num_workers=num_workers)

        metadata = as_metadata(metadata)
        if isinstance(metadata, Metadata):
            metadata_batch = self._with_overrides(metadata)
            if device is not None:
                metadata_batch = metadata_batch.to(device)
        else:
            metadata_batch = self._get_metadata_batch(metadata, device=device)

        if image_shape is not None:
            self._run_metadata_preprocessing(metadata_batch, image_shape, num_workers)

        return metadata_batch

    def _run_metadata_preprocessing(
        self,
        metadata_batch: Metadata,
        image_shape: Tuple[int, ...],
        num_workers: Optional[int] = None,
    ) -> None:
        """Run every stage's preprocess_metadata on the batch in place.

        The calls are independent by convention (each reads raw keys and writes its own '_' keys),
        so they run in a thread pool when ``num_workers`` > 1 (None = sequential); torch releases
        the GIL in tensor ops.
        """
        from concurrent.futures import ThreadPoolExecutor

        modules = [m for m in self._module_list if hasattr(m, 'preprocess_metadata')]
        workers = 1 if num_workers is None else max(1, int(num_workers))
        if len(modules) <= 1:
            workers = 1

        def run_one(module):
            # Caches a stage adds are tied to the fields it declares, so changing a field drops exactly those.
            with tracking_cache_deps(stage_metadata_fields(module)):
                module.preprocess_metadata(metadata_batch._for_stage(module), image_shape)

        if workers == 1:
            for module in modules:
                run_one(module)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                list(executor.map(bind_context(run_one), modules))
        if hasattr(metadata_batch, '_commit_caches'):
            metadata_batch._commit_caches()


    def forward(
        self,
        images: Union[str, List[str], Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
        metadata: Optional[Union[str, Dict[str, Any], List[Dict[str, Any]], Metadata]] = None,
        *,
        crop: Any = None,
        input_origin: Any = None,
        cfa_phase: Optional[Tuple[int, int]] = None,
        return_intermediates: Union[bool, Sequence[str]] = False,
        num_workers: Optional[int] = None,
        grad: Optional[bool] = None,
    ) -> Union[Tensor, List[Tensor], Tuple[Union[Tensor, List[Tensor]], StageOutputs]]:
        """Render ``images``.

        Gradients follow one rule (modisp.runtime.graph_needed): the graph is recorded iff grad mode
        is on and the input tensor, a metadata tensor or a stage parameter requires grad. Otherwise
        the call runs under ``torch.no_grad()`` with the inference fast paths whatever the ambient
        grad mode, so ``pipe("img.dng")`` never builds a graph while ``pipe(pred, meta)`` with
        ``pred.requires_grad`` does. ``eval()`` / ``train()`` keep their PyTorch meaning only.

        Without a graph, a list of DNG paths renders one image at a time on the CPU (the next one
        decoded on a background thread when there are 3 or more) and in batches of equal-shape
        images on CUDA/MPS. With a graph it renders as one padded batch.

        Args:
            images: a DNG path, a (C, H, W) / (N, C, H, W) tensor or an array; or a list of those
                (sizes may differ). A float tensor is read as stored / 65535 unless its largest value is
                above 2, then as the stored values. An integer tensor is read as stored values.
            metadata: dict, list of dicts, Metadata, or a DNG path (extracted and applied to all
                images). Required unless ``images`` are DNG paths.
            crop: render only part of each image, spatial operations included: a modisp.Crop (output
                pixels) or modisp.Crop.raw (raw-plane pixels), or a list of them (several crops of one
                image, or one per image).
            input_origin: for a raw tensor cut from a larger image: its (top, left) in the raw plane, or
                ``"unknown"`` (spatial operations are skipped), or a list of those, one per image.
            cfa_phase: with ``input_origin="unknown"``, the input's (row, col) offset from the CFA
                pattern origin.
            return_intermediates: True returns ``(output, pipe.trace(...))``; a list of stage names
                traces only those stages (an empty list keeps none, but still returns the pair). False
                or None returns the output alone. Shorthand for ``trace``.
            num_workers: threads for DNG loading, metadata extraction and preprocessing.
                None = min(n_tasks, cpu_count, 8); 1 = single-threaded.
            grad: None applies the rule above; True records the graph, False never does. ``grad=True``
                records it even inside ``torch.no_grad()`` (an explicit request beats the ambient mode);
                the output then requires grad when an input, a metadata tensor or a parameter does.

        Returns:
            One input (a path, a tensor or an array) gives a (N, C, H, W) tensor. A list of inputs,
            or a list of crops, gives a list of (C, h, w) tensors, one per image or crop, whatever
            their sizes.

        Raises:
            CropError: a tensor smaller than the image its metadata describes, without ``crop`` or
                ``input_origin``.
        """
        images = _coerce_images(images)
        metadata = os.fspath(metadata) if isinstance(metadata, os.PathLike) else metadata
        if return_intermediates is not False and return_intermediates is not None:
            stages = None if return_intermediates is True else return_intermediates
            tr = self.trace(images, metadata, stages=stages, crop=crop, input_origin=input_origin,
                            cfa_phase=cfa_phase, num_workers=num_workers, grad=grad)
            return tr.output, tr
        out = self._render(images, metadata, crop=crop, input_origin=input_origin, cfa_phase=cfa_phase,
                           num_workers=num_workers, grad=grad)
        return _shape_output(out, _wants_list(images, crop))

    def trace(
        self,
        images: Union[str, List[str], Tensor, np.ndarray, List[Tensor], List[np.ndarray]],
        metadata: Optional[Union[str, Dict[str, Any], List[Dict[str, Any]], Metadata]] = None,
        *,
        stages: Optional[Sequence[str]] = None,
        crop: Any = None,
        input_origin: Any = None,
        cfa_phase: Optional[Tuple[int, int]] = None,
        on_stage: Optional[StageHook] = None,
        num_workers: Optional[int] = None,
        grad: Optional[bool] = None,
    ) -> StageOutputs:
        """Render ``images`` and keep every stage's output.

        Takes the same arguments as calling the pipeline, plus:

        Args:
            stages: names of the stages to keep (aliases accepted); None keeps all of them.
            on_stage: called as ``on_stage(name, x, meta)`` after every stage, with the stage's output
                (do not change it in place). ``modisp.debug`` has ready-made viewers.

        Returns:
            A StageOutputs: stage name -> output, in pipeline order. ``.output`` is the final image,
            shaped as the call returns it. With a crop, each entry is cut to the crop: stages after
            ``default_crop`` hold exactly the crop, stages from ``post_demosaic_operations`` to
            ``default_crop`` the rectangle the default crop reads, and the stages before
            ``post_demosaic_operations`` (on the raw planes) the raw window the crop was computed
            from, which includes the margin the later stages read (see docs/01-rendering.md).
        """
        images = _coerce_images(images)
        metadata = os.fspath(metadata) if isinstance(metadata, os.PathLike) else metadata
        record = True if stages is None else _Keep([stages] if isinstance(stages, str) else stages)
        out, inter = self._render(images, metadata, crop=crop, input_origin=input_origin, cfa_phase=cfa_phase,
                                  num_workers=num_workers, grad=grad, record=record, on_stage=on_stage)
        out = _shape_output(out, _wants_list(images, crop))
        last = _stages.canonical(self._module_names[-1]) if self._module_names else None
        if last in inter:
            inter[last] = out
        inter.output = out
        return inter

    # File loading, metadata and crop planning are host work that torch.compile cannot trace. Keeping the
    # compiler out lets torch.compile(pipe) run; fuse_compiled compiles the stages themselves.
    @compiler_disable
    def _render(self, images, metadata=None, *, crop=None, input_origin=None, cfa_phase=None, num_workers=None,
                grad=None, record=None, on_stage=None):
        """The call without the output shaping: a tensor, or a list when sizes differ; with ``record``,
        ``(output, StageOutputs)``. Internal callers (crops, mixed batches) use this."""
        metadata = _stack_metadata_list(images, as_metadata(metadata))
        if grad is None:
            grad = graph_needed(images, metadata, [self, *self._module_list])
        grad = bool(grad)
        _check_raw_dtype(images, self._device(images))

        def run(images, metadata):
            with (torch.enable_grad() if grad else torch.no_grad()):
                return self._forward_impl(images, metadata, record, on_stage, num_workers, crop, grad,
                                          input_origin, cfa_phase)

        if not _robust.outermost():         # a nested pipeline: the outermost call handles failures
            return run(images, metadata)
        if self.checkpoint and grad and not optimize_runtime():
            _warn_once(('checkpoint-off', id(self)), 'Pipeline', "checkpoint=True is ignored because the global "
                       "switch is off (MODISP_OPTIMIZE_RUNTIME=0)", "turn the switch on to checkpoint.",
                       FallbackWarning)
        with _robust.Guard():
            try:
                return run(images, metadata)
            except Exception as e:
                return self._handle_failure(e, grad, run, images, metadata)

    def _device(self, images=None) -> torch.device:
        """Where the pipeline runs: its parameters' device; else the one ``.to()`` last named (a pipeline
        without parameters or buffers has nothing to read it from); else the input's, or the CPU."""
        held = next(itertools.chain(self.parameters(), self.buffers()), None)
        if held is not None:
            return held.device
        target = self.__dict__.get('_target_device')
        if target is not None:
            return target
        return _input_device(images) if images is not None else torch.device('cpu')

    def to(self, *args, **kwargs):
        """As ``nn.Module.to``; also remembers the device, so a pipeline with no parameters follows it."""
        out = super().to(*args, **kwargs)
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self.__dict__['_target_device'] = torch.device(device)
        return out

    def cpu(self):
        return self.to('cpu')

    def cuda(self, device=None):
        return self.to(torch.device('cuda', device) if isinstance(device, int) else (device or 'cuda'))

    def _handle_failure(self, exc: Exception, grad: bool, run, images, metadata):
        """GPU errors: inference reruns on the CPU (with a FallbackWarning), training raises (modisp.core.robust)."""
        oom = _robust.is_oom(exc)
        if not (oom or _robust.is_device_error(exc)):
            raise exc
        device, stage = self._device(), _robust.failed_stage(exc)
        gpu = device.type in _robust.GPU_TYPES
        if grad:
            if oom:
                raise _robust.memory_error(device, stage, exc) from exc
            if gpu:
                raise _robust.device_error(device, stage, exc) from exc
            raise exc
        if not gpu:
            raise exc
        _robust.warn_fallback(device, stage, exc, oom)
        del exc
        _robust.free_gpu_memory(device)
        cpu = torch.device('cpu')
        self.to(cpu)
        try:
            out = run(_robust.to_device(images, cpu), _robust.to_device(metadata, cpu))
        finally:
            self.to(device)
        return _robust.to_device(out, device)

    def _forward_impl(self, images, metadata, record, on_stage, num_workers, crop, grad: bool,
                      input_origin=None, cfa_phase=None):
        """The call under the grad mode it chose (grad: whether a graph is recorded)."""
        if (not grad and isinstance(images, list) and len(images) >= PATHS_HINT
                and all(isinstance(p, str) for p in images)):
            _warn("Pipeline", f"rendering {len(images)} DNGs in one call",
                  "modisp.data.render_many renders large sets faster (worker processes, compiled "
                  "stages, pinned memory).", PerformanceHint)
        if grad and self.mode == "exact_hard":
            _caps.warn_pointwise_hard(self._module_names, self._module_list)
        from ..crops.planner import input_origins
        input_origins(input_origin, cfa_phase)
        if crop is None and input_origin is None:
            mismatch = _size_mismatch(images, metadata)
            if mismatch is not None:
                (h, w), (h0, w0) = mismatch
                raise CropError(f"input is {h}x{w} but metadata describes {h0}x{w0}; pass input_origin=(top, left) "
                                "or input_origin='unknown'")
        if crop is not None or input_origin is not None or _is_tile_input(images):
            from ..crops.render import render_crops
            return render_crops(self, images, metadata, crop, input_origin, cfa_phase,
                                record=record, on_stage=on_stage, num_workers=num_workers)

        out = self._forward_full(images, metadata, record, on_stage, num_workers, grad)
        if record:
            out, inter = out
            out = _as_output(out)
            last = _stages.canonical(self._module_names[-1]) if self._module_names else None
            if last in inter:
                inter[last] = out
            return out, inter
        return _as_output(out)

    def _forward_full(self, images, metadata, record, on_stage, num_workers, grad: bool):
        """Whole images (no crop): stream a path list, split mixed batches, or render one batch."""
        paths = isinstance(images, list) and len(images) > 1 and all(isinstance(p, str) for p in images)

        device = self._device(images)

        if (self.stream_paths and metadata is None and not grad and paths
                and not (record or on_stage)):
            return self._render_paths(images, device, num_workers)

        # Metadata given as a DNG path: extract it once and replicate for the batch.
        if isinstance(metadata, str):
            single_metadata = self._extract_metadata(metadata)
            if isinstance(images, str):
                n_images = 1
            elif isinstance(images, list):
                n_images = len(images)
            elif isinstance(images, Tensor):
                n_images = 1 if images.dim() <= 3 else images.shape[0]
            else:
                n_images = 1
            metadata = [single_metadata] * n_images  # the encoder's identity check marks all uniform

        # Different plane counts cannot share one tensor: render each group alone and reassemble in input order.
        plane_counts = self._peek_plane_counts(images)
        if plane_counts is not None and len(set(plane_counts)) > 1:
            return self._forward_mixed_planes(images, metadata, plane_counts, record, on_stage, num_workers)

        # Mixed-orientation batches are not square-padded here: Orientation does it just
        # before flipping, which is cheaper in memory.
        x, metadata_batch, padding_info = preprocess_inputs(
            images, metadata, device=device,
            num_workers=num_workers, desired_keys=self._extraction_keys(),
            cache_dir=self.metadata_cache_dir, needs_metadata=bool(self._get_required_metadata()),
        )
        return self._forward_loaded(x, metadata_batch, padding_info, images, metadata, record, on_stage,
                                    num_workers)

    def _forward_loaded(self, x, metadata_batch, padding_info, images, metadata, record, on_stage, num_workers):
        """forward once the inputs are an (N, C, H, W) batch and a Metadata.

        Creates the call's geometry record (modisp.crops.geometry) and drops it when the call ends."""
        metadata_batch = self._with_overrides(metadata_batch)
        begin_call(metadata_batch, x.shape[0] if x.dim() == 4 else 1)
        try:
            return self._forward_loaded_body(x, metadata_batch, padding_info, images, metadata, record,
                                             on_stage, num_workers)
        finally:
            end_call(metadata_batch)

    def _forward_loaded_body(self, x, metadata_batch, padding_info, images, metadata, record, on_stage,
                             num_workers):
        if x.dim() == 3:
            x = x.unsqueeze(0)

        # Mixed CFA layouts raise in demosaic; split the batch and retry. Uniform batches pay nothing.
        try:
            # A slice's crop: the stages prepare for the raw window of the whole pipeline (crops/render.py).
            shape = metadata_batch.tensors.get('_crop_input_shape', x.shape)
            self._run_metadata_preprocessing(metadata_batch, shape, num_workers)
        except MixedCFABatchError:
            from ..modules.standard.demosaic import Demosaic as _Demosaic
            n_img = x.shape[0]
            groups = _Demosaic.cfa_group_ids(metadata_batch, n_img)
            if isinstance(images, list) and len(images) == n_img and len(set(groups)) > 1:
                return self._forward_mixed_planes(images, metadata, groups, record, on_stage, num_workers)
            raise

        intermediates: List[Tuple[str, Tensor]] = []
        keep = self._intermediate_selection(record)
        # Cross-stage memory for stages whose forward takes `state`; fresh per call.
        state: Dict[str, Any] = {}

        if record or on_stage is not None:
            last = len(self._module_list) - 1
            for i, (module, module_name) in enumerate(zip(self._module_list, self._module_names)):
                try:
                    x = self._step(module, x, metadata_batch, state)
                    if record and (keep is None or _stages.canonical(module_name) in keep):
                        intermediates.append((module_name, x if i == last else x.clone()))
                    if on_stage is not None:
                        on_stage(_stages.canonical(module_name), x, metadata_batch)
                finally:
                    self._cleanup_memory()
        else:
            x = self._run_chain(self._module_list, x, metadata_batch, state)
            self._cleanup_memory()

        out = self._unpad(x, metadata_batch, padding_info)
        if not record:
            return out
        inter = StageOutputs((_stages.canonical(n), t) for n, t in intermediates)
        last = _stages.canonical(self._module_names[-1]) if self._module_names else None
        if last in inter:
            inter[last] = out
        return out, inter

    def _render_paths(self, paths: List[str], device: torch.device,
                      num_workers: Optional[int]) -> Union[Tensor, List[Tensor]]:
        """Render DNG paths without a graph: one at a time on the CPU, equal-shape batches on a GPU.

        On the CPU a padded batch computes the same pixels plus padding in N times the memory and no
        less time, so each image renders alone; with 3 or more, the next is decoded on a background
        thread meanwhile (see modisp.runtime). On CUDA/MPS, images with the same ShapeKey (size, CFA,
        planes, camera, transposing orientation) share batches of up to _auto_batch_size. Outputs
        are in input order.
        """
        from concurrent.futures import ThreadPoolExecutor

        keys = self._extraction_keys()
        if device.type == 'cpu':
            groups = [[i] for i in range(len(paths))]
        else:
            groups = self._shape_groups(paths, device)

        def load(group: List[int]):
            return preprocess_inputs([paths[i] for i in group], None, device=device,
                                     num_workers=num_workers, desired_keys=keys,
                                     cache_dir=self.metadata_cache_dir)

        prefetch = ThreadPoolExecutor(max_workers=1) if len(groups) >= 3 and optimize_runtime() else None
        results: List[Optional[Tensor]] = [None] * len(paths)
        load_bound = bind_context(load)
        try:
            pending = prefetch.submit(load_bound, groups[0]) if prefetch else None
            for k, group in enumerate(groups):
                loaded = pending.result() if prefetch else load(group)
                if prefetch and k + 1 < len(groups):
                    pending = prefetch.submit(load_bound, groups[k + 1])
                x, metadata_batch, padding_info = loaded
                del loaded
                out = self._forward_loaded(x, metadata_batch, padding_info, [paths[i] for i in group], None,
                                           None, None, num_workers)
                del x, metadata_batch
                for j, i in enumerate(group):
                    results[i] = out[j]
        finally:
            if prefetch:
                prefetch.shutdown(wait=True, cancel_futures=True)
        return results

    def _shape_groups(self, paths: List[str], device: torch.device) -> List[List[int]]:
        """Indices of paths grouped by ShapeKey (header peek), in batches of up to _auto_batch_size."""
        from ..data.scan import group_key_for_path
        by_key: Dict[Any, List[int]] = {}
        for i, p in enumerate(paths):
            try:
                key = group_key_for_path(p)
            except Exception:
                key = ('unknown', i)        # unreadable header: alone, and the render reports why
            by_key.setdefault(key, []).append(i)
        groups = []
        for key, idxs in by_key.items():
            size = self._auto_batch_size(key, device) if not isinstance(key, tuple) else 1
            groups.extend(idxs[j:j + size] for j in range(0, len(idxs), size))
        return groups

    @staticmethod
    def _auto_batch_size(key, device: torch.device) -> int:
        """Images of one ShapeKey per batch: what fits in 80% of the free device memory, at most 16.

        Estimate: 8 * 3 float32 frames per image (the peak is a bit under 7 frames per raw plane).
        """
        per_image = 8 * 3 * max(1, key.height * key.width) * 4
        try:
            if device.type == 'cuda':
                free = torch.cuda.mem_get_info(device)[0]
            elif device.type == 'mps':
                free = torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory()
            else:
                return 1
        except Exception:
            return 1
        return int(max(1, min(16, 0.8 * free // per_image)))

    def _intermediate_selection(self, record) -> Optional[set]:
        """Canonical names of the stages whose outputs to keep, or None for all."""
        if isinstance(record, (bool, type(None))):
            return None
        if isinstance(record, str):
            record = [record]
        return {_stages.canonical(self._module_names[self._position(n)]) for n in record}

    def _unpad(self, x: Tensor, metadata_batch: Metadata, padding_info) -> Union[Tensor, List[Tensor]]:
        """The final batch tensor as the caller gets it: unpadded per image when sizes differ."""
        if padding_info is not None:
            from ..data.collate import unpad_output
            # DefaultCrop and Orientation change per-image extents mid-pipeline and record the
            # true output sizes in the geometry record; PaddingInfo only knows the raw sizes.
            sizes = Geometry.of(metadata_batch, x.shape[0]).output_sizes(x.shape[0])
            if sizes is not None:
                padding_info.output_heights = [int(h) for h, _ in sizes]
                padding_info.output_widths = [int(w) for _, w in sizes]
            return unpad_output(x, padding_info)

        # Same-size inputs get no PaddingInfo, but DefaultCrop can still leave per-image sizes
        # that differ (it pads to the largest crop).
        sizes = Geometry.of(metadata_batch, x.shape[0]).output_sizes(x.shape[0])
        if sizes is not None and len(set(sizes)) > 1:
            return [x[i, :, :int(h), :int(w)] for i, (h, w) in enumerate(sizes)]

        return x

    @staticmethod
    def _peek_plane_counts(images) -> Optional[List[int]]:
        """Per-image raw plane counts, or None when trivially uniform (single image, pre-batched tensor).

        For paths it reads the plane count from the raw page header only (no pixel decode); for
        tensors/arrays, from the channel dimension. Runs on every batch call, so it must stay cheap.
        """
        if isinstance(images, str):
            return None
        if isinstance(images, Tensor):
            return None
        if isinstance(images, np.ndarray):
            return None
        if not isinstance(images, list) or len(images) <= 1:
            return None

        counts: List[int] = []
        for img in images:
            if isinstance(img, str):
                from ..metadata.dng_raw import peek_raw_plane_count
                counts.append(peek_raw_plane_count(img))
            elif isinstance(img, Tensor):
                counts.append(img.shape[-3] if img.dim() >= 3 else 1)
            elif isinstance(img, np.ndarray):
                if img.ndim == 3:
                    # Same (H, W, C) rule as preprocess_inputs.
                    counts.append(img.shape[2] if img.shape[2] in (1, 3, 4) else img.shape[0])
                else:
                    counts.append(1)
            else:
                return None  # unknown element type: let the normal path handle it
        return counts

    def _forward_mixed_planes(self, images: List, metadata, plane_counts: List[int], record, on_stage,
                              num_workers: Optional[int]) -> List[Tensor]:
        """Run a batch whose images have different raw plane counts.

        Each group sharing a plane count goes through the normal call (so every stage sees a
        homogeneous batch), and the per-image outputs are reassembled in input order as a list.
        """
        if record:
            raise ValueError(
                "trace / return_intermediates is not supported for mixed plane-count batches (per-stage "
                "tensors differ in shape across groups). Trace each plane count separately."
            )

        n = len(images)
        # Per-image list (or None) so groups can be sliced.
        if metadata is None:
            meta_list = None
        elif isinstance(metadata, list):
            if len(metadata) != n:
                raise ValueError(
                    f"metadata list length ({len(metadata)}) does not match "
                    f"image count ({n}) for a mixed plane-count batch."
                )
            meta_list = metadata
        elif isinstance(metadata, Metadata):
            if metadata.batch_size != n:
                raise ValueError(
                    f"metadata holds {metadata.batch_size} images but the batch has {n}.")
            meta_list = metadata
        else:
            raise ValueError(
                "Mixed plane-count batches take metadata as None (extracted "
                "from DNG paths), a per-image list of dicts or a Metadata; got "
                f"{type(metadata).__name__}."
            )

        groups: Dict[int, List[int]] = {}
        for i, c in enumerate(plane_counts):
            groups.setdefault(c, []).append(i)

        results: List[Optional[Tensor]] = [None] * n
        for _count, idxs in groups.items():
            sub_images = [images[i] for i in idxs]
            if meta_list is None:
                sub_meta = None
            elif isinstance(meta_list, Metadata):
                sub_meta = meta_list.select(idxs)
            else:
                sub_meta = [meta_list[i] for i in idxs]
            sub_out = self._render(sub_images, sub_meta, grad=torch.is_grad_enabled(), on_stage=on_stage,
                                   num_workers=num_workers)
            if isinstance(sub_out, list):
                sub_list = sub_out
            else:
                sub_list = [sub_out[k] for k in range(sub_out.shape[0])]
            for local_i, global_i in enumerate(idxs):
                results[global_i] = sub_list[local_i]

        return results

    def compile(self, enabled: bool = True, **compile_kwargs) -> 'Pipeline':
        """Compile each stage's ``_forward`` with torch.compile (opt-in); the pipeline structure is unchanged.

        Args:
            enabled: False restores eager execution.
            **compile_kwargs: passed to ``torch.compile`` (e.g. ``dynamic=True``, ``mode='max-autotune'``).

        Returns self: ``StandardPipeline().compile()``.
        """
        self._use_compile = bool(enabled)
        self._compile_kwargs = compile_kwargs
        self.__dict__.pop('_fused_fns', None)
        for module in self._module_list:
            module._compile_kwargs = compile_kwargs
            if hasattr(module, '_compiled_forward_fn'):
                del module._compiled_forward_fn
            if isinstance(module, Pipeline):
                module.compile(enabled, **compile_kwargs)
        return self

    def _step(self, module, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        """Run one stage. A stage that is not padding safe (modisp.core.caps) runs per image on a padded batch."""
        try:
            required = module.__dict__.get('_modisp_required')
            if required is None:
                required = module.__dict__['_modisp_required'] = _custom_required(module)
            seen = _stage_view(module, metadata) if required else metadata      # an override can supply a field
            for field in required:
                if field not in seen:
                    raise MissingMetadataError(
                        f"Stage '{self._step_name(module)}' requires metadata field '{field}'; add it with "
                        f"meta.replace({field}=...) or pipe.set_metadata({field}=...)")
            return self._step_checked(module, x, metadata, state)
        except Exception as e:
            name = self._step_name(module)
            _robust.mark_stage(e, name)
            found = (re.match(r"Metadata key '(.+)' not found in batch", str(e.args[0]))
                     if isinstance(e, KeyError) and e.args else None)
            if found:
                field = found.group(1)
                err = MissingMetadataError(
                    f"Stage '{name}' requires metadata field '{field}'; add it with "
                    f"meta.replace({field}=...) or pipe.set_metadata({field}=...)")
                _robust.mark_stage(err, name)
                raise err from e
            raise

    def _step_name(self, module) -> str:
        return next((n for n, m in zip(self._module_names, self._module_list) if m is module),
                    type(module).__name__)

    def _step_checked(self, module, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        caps = module.__dict__.get('_modisp_caps')
        if caps is not None and not caps.padding_safe and x.dim() == 4 and x.shape[0] > 1:
            extents = _stage_extents(x, metadata)
            if extents is not None:
                return self._step_per_image(module, x, metadata, state, extents)
        return self._step_one(module, x, metadata, state)

    def _step_per_image(self, module, x: Tensor, metadata: Metadata, state, extents) -> Tensor:
        """Run ``module`` on each image's valid extent alone and stack the results, zero padded, out of place.

        Each image gets exactly what a single-image run gives it (values and gradients); the cost is
        confined to this stage.
        """
        outs = []
        for i, (h, w) in enumerate(extents):
            xi = x[i:i + 1, :, :h, :w].contiguous()   # same layout as a single-image run, so the same reduction order
            outs.append(self._step_one(module, xi, _image_view(metadata, i, x.shape[0]), state))
        H = max(o.shape[-2] for o in outs)
        W = max(o.shape[-1] for o in outs)
        return torch.cat([F.pad(o, (0, W - o.shape[-1], 0, H - o.shape[-2])) for o in outs], dim=0)

    def _checkpoints(self, module, x: Tensor, metadata: Metadata) -> bool:
        """Whether this stage runs under gradient checkpointing: requested, a graph is being recorded, the
        stage allows it (``checkpointable``; never a nested Pipeline or a stage that takes ``state``), and
        the global switch is on."""
        return (self.checkpoint and torch.is_grad_enabled() and optimize_runtime()
                and not isinstance(module, Pipeline) and getattr(module, 'checkpointable', True)
                and _stages.call_kind(module) < 3 and not torch.compiler.is_compiling()
                and graph_needed(x, metadata, [module]))

    def _step_one(self, module, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        """Run one stage, under gradient checkpointing when ``_checkpoints`` says so."""
        if self.checkpoint and self._checkpoints(module, x, metadata):
            from torch.utils.checkpoint import checkpoint
            # The backward pass runs the stage again after this call has ended, so it gets the settings now.
            settings = _settings_of(self)
            return checkpoint(lambda t: self._step_plain(module, t, metadata, state, settings), x,
                              use_reentrant=False)
        return self._step_plain(module, x, metadata, state)

    def _step_plain(self, module, x: Tensor, metadata: Metadata, state: Optional[dict] = None,
                    settings: Optional[tuple] = None) -> Tensor:
        """Run one stage, compiled or eager depending on the pipeline flag, in this pipeline's mode,
        softness and soft_tail (or in ``settings``, if given).

        With crops, a stage that reads positions would be retraced per crop location, so only
        pointwise stages are compiled. A plain nn.Module stage is called with the arguments its
        forward takes (see modisp.core.stages).
        """
        if hasattr(metadata, '_for_stage'):
            metadata = metadata._for_stage(module)
        kind = _stages.call_kind(module)
        if kind:
            run = lambda t: _stages.call_stage(module, kind, t, metadata, state)
        elif (getattr(self, '_use_compile', False) and hasattr(module, 'compiled_forward')
                and ('_crop_plans' not in metadata or getattr(module, 'pointwise', False))):
            run = lambda t: module.compiled_forward(t, metadata)
        else:
            run = lambda t: module._forward(t, metadata)
        with _runs_as((module,), settings or _settings_of(self)):
            if isinstance(module, Pipeline):
                return run(x)       # a nested pipeline runs its stages in the settings it now has
            return run_in_mode(module, run, x, metadata)

    # Render a list of DNG paths one at a time when no gradient is needed (see _render_paths).
    stream_paths: bool = True

    # Pixels per strip (across the batch) for runs of pointwise stages; 0 runs whole images (see _run_chain).
    strip_pixels: int = STRIP_PIXELS

    # Compiled pipelines only: run consecutive compiled stages as one compiled function, so a chain of
    # per-pixel stages reads and writes the image once. Off by default (ISPRenderer turns it on); not
    # used with intermediates, callbacks or progress, or with the runtime optimizations off (see _run_fused).
    fuse_compiled: bool = False

    def _run_chain(self, modules, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        """Run stages in order, with runs of pointwise stages in row strips.

        Runs chains of pointwise stages in row strips. The result is byte-identical to whole images
        (see modisp.runtime). Autograd, compiled code, GPUs and runs with the optimizations off use
        whole images.
        """
        mods = list(modules)
        if isinstance(x, Tensor) and x.device.type == 'cpu':
            tune_malloc()
        compiled = getattr(self, '_use_compile', False)
        tiling = (self.strip_pixels > 0 and not compiled
                  and isinstance(x, Tensor) and x.dim() == 4 and use_strips(x, metadata, mods))
        fusing = (compiled and self.fuse_compiled and optimize_runtime()
                  and isinstance(x, Tensor) and x.dim() == 4 and '_crop_plans' not in metadata
                  and not (torch.is_grad_enabled() and self.mode == "surrogate"))
        if tiling or fusing:
            mods = [m for m in mods if not (hasattr(m, 'is_identity') and m.is_identity(_stage_view(m, metadata)))]
        i = 0
        while i < len(mods):
            if fusing and self._fusable(mods[i]):
                j = i
                while j < len(mods) and self._fusable(mods[j]):
                    j += 1
                if j - i >= 2:
                    x = self._run_fused(mods[i:j], x, metadata)
                    i = j
                    continue
            if tiling and getattr(mods[i], 'pointwise', False):
                j = i
                while j < len(mods) and getattr(mods[j], 'pointwise', False):
                    j += 1
                # A single stage does not repay the concat.
                if j - i >= 2 and x.numel() // x.shape[1] >= 2 * self.strip_pixels:
                    x = self._run_tiled(mods[i:j], x, metadata, state)
                    i = j
                    continue
            x = self._step(mods[i], x, metadata, state)
            i += 1
        return x

    @staticmethod
    def _fusable(module) -> bool:
        """A stage _step would compile: in the compile scope, not a nested pipeline."""
        caps = module.__dict__.get('_modisp_caps')
        if getattr(module, '_metadata_overrides', None) or _custom_required(module):
            return False    # the fused chain calls _forward on the raw Metadata: no overrides, no field check
        return (hasattr(module, 'compiled_forward') and getattr(module, 'compilable', False)
                and not isinstance(module, Pipeline) and (caps is None or caps.padding_safe))

    def _run_fused(self, mods, x: Tensor, metadata: Metadata) -> Tensor:
        """Run consecutive compiled stages as one torch.compile'd function.

        Compiles a run of stages as one function so Inductor fuses across them. One function per run,
        with dynamic image size. A run that cannot be compiled falls back to stage by stage.
        """
        settings = _settings_of(self)
        key = (tuple(id(m) for m in mods), settings)
        fns = self.__dict__.setdefault('_fused_fns', {})
        fn = fns.get(key)
        if fn is None:
            chain = tuple(mods)

            def run(x: Tensor, metadata: Metadata) -> Tensor:
                for m in chain:
                    x = m._forward(x, metadata)
                return x

            kwargs = dict(getattr(self, '_compile_kwargs', None) or {})
            kwargs.setdefault('dynamic', True)
            fn = fns[key] = torch.compile(run, **kwargs)
        if fn is not False:
            try:
                from torch._dynamo import maybe_mark_dynamic
                maybe_mark_dynamic(x, 2)
                maybe_mark_dynamic(x, 3)
                with _runs_as(mods, settings):
                    return _call_compiled(fn, x, metadata)
            except Exception:
                fns[key] = False
        for m in mods:
            x = self._step(m, x, metadata)
        return x

    def _run_tiled(self, mods, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        """Push row strips through ``mods`` into one output (see modisp.runtime)."""
        # Set once for all strips; the _step of each strip then finds the settings in place.
        with _runs_as(mods, _settings_of(self)):
            return self._run_strips(mods, x, metadata, state)

    def _run_strips(self, mods, x: Tensor, metadata: Metadata, state: Optional[dict] = None) -> Tensor:
        N, _, H, W = x.shape
        pixels = self.strip_pixels
        if not STRIP_WORKERS:
            # One strip at a time across all threads: about 256 K pixels per 12 threads.
            pixels = max(pixels, pixels * torch.get_num_threads() // 12)
        rows = max(1, pixels // (N * W))

        # Strips may run on worker threads, which start without this thread's run context.
        run = _RUN.get()

        def one(start: int) -> Tensor:
            if run is not None and _RUN.get() is not run:
                token = _RUN.set(run)
                try:
                    return one_strip(start)
                finally:
                    _RUN.reset(token)
            return one_strip(start)

        def one_strip(start: int) -> Tensor:
            t = x[:, :, start:start + rows]
            if not t.is_contiguous():
                t = t.contiguous()
            for m in mods:
                t = self._step(m, t, metadata, state)
            return t

        # The first strip runs alone: it fills the stages' caches and gives the output's channel
        # count (gray images gain channels).
        first = one(0)
        out = torch.empty((N, first.shape[1], H, W), dtype=first.dtype)
        out[:, :, :rows] = first

        def rest(start: int) -> None:
            out[:, :, start:start + rows] = one(start)

        for_each_strip(rest, range(rows, H, rows))
        return out

    def _forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """Forward without input preprocessing, used when nested inside another pipeline."""
        return self._run_chain(self._module_list, x, metadata, {})

    def set_trainable(self, trainable: bool):
        """Set ``requires_grad`` of the parameters of all stages. Does not touch train()/eval() mode."""
        self.trainable = trainable
        for module in self._module_list:
            self._set_module_trainable(module, trainable)

    @staticmethod
    def _set_module_trainable(module: nn.Module, trainable: bool) -> None:
        if hasattr(module, 'set_trainable'):
            module.set_trainable(trainable)
        else:
            for param in module.parameters():
                param.requires_grad = trainable

    def _extraction_keys(self) -> List[str]:
        """Metadata fields to extract when rendering DNG paths: the full dump minus unused expensive fields."""
        from ..metadata.fields import dump_keys_excluding_unused_expensive
        return dump_keys_excluding_unused_expensive(
            self._get_required_metadata(include_optional=True)
        )

    def _get_required_metadata(self, include_optional: bool = False) -> List[str]:
        """Sorted metadata keys the stages require; ``include_optional`` adds their optional_metadata."""
        required = set()
        for module in self._module_list:
            if hasattr(module, 'required_metadata'):
                required.update(module.required_metadata)
            if include_optional and hasattr(module, 'optional_metadata'):
                required.update(module.optional_metadata)
        return sorted(list(required))

    def summary(self) -> str:
        """Text summary of the pipeline: stages, parameter counts, required metadata."""
        lines = [
            f"{'='*60}",
            f"{self.name}",
            f"{'='*60}",
            f"Trainable: {self.trainable}",
            *([f"Spec: {self.spec}"] if hasattr(self, "spec") else []),
            f"Number of modules: {len(self._module_list)}",
            "",
            "Modules:",
        ]

        for i, (module, name) in enumerate(zip(self._module_list, self._module_names)):
            param_count = sum(p.numel() for p in module.parameters())
            lines.append(f"  {i+1:2d}. {name:30s} ({param_count:,d} params)")

        lines.extend([
            "",
            "Required metadata:",
        ])
        for key in self._get_required_metadata():
            lines.append(f"  - {key}")

        lines.append(f"{'='*60}")
        return "\n".join(lines)

    def _cleanup_memory(self) -> None:
        """Empty the CUDA cache after a stage. A no-op unless ``pipeline.aggressive_memory_cleanup = True``."""
        if getattr(self, 'aggressive_memory_cleanup', False):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __repr__(self) -> str:
        modules_repr = ", ".join(self._module_names)
        return f"{self.name}(modules=[{modules_repr}], trainable={self.trainable})"

