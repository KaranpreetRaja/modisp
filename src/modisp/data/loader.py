"""`RawLoader`: prefetching, shape-grouped, multi-stream loader for raw ISP work.

Used like a PyTorch `DataLoader` (`for batch in loader`, `len(loader)`), plus `map()` for running
several concurrent forward streams over ingest workers.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import warnings as _warnings
from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Optional,
                    Sequence, Tuple, Union)

import torch
from torch import Tensor

from ..runtime import bind_context
from ..warnings import ModispWarning
from .dataset import RawDataset
from .sampler import ShapeGroupedBatchSampler
from .scan import ShapeGroup

__all__ = [
    "ReadyBatch",
    "WorkerBudget",
    "plan_worker_budget",
    "CompileWindow",
    "RawLoader",
    "resolve_devices",
]

# One compile at a time per process; concurrent tracing from two devices breaks guards.
_COMPILE_LOCK = threading.Lock()


def resolve_devices(devices: Union[None, str, Sequence[str]] = "auto") -> Tuple[str, ...]:
    """The device names to run on.

    "auto" (or None) is every CUDA device, else "mps", else "cpu". A single name or a sequence
    is used as given.
    """
    if isinstance(devices, str):
        devices = (devices,)
    if devices is not None and tuple(devices) != ("auto",):
        return tuple(devices) or ("cpu",)
    n = torch.cuda.device_count()
    if n > 0:
        return tuple(f"cuda:{i}" for i in range(n))
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return ("mps",)
    return ("cpu",)


@dataclass
class ReadyBatch:
    """A batch that is on the device and ready for `pipeline._forward`."""

    images: Tensor
    metadata: Any
    padding_info: Optional[Any] = None
    device: str = "cpu"
    group: Optional[ShapeGroup] = None
    sample_ids: List[str] = field(default_factory=list)
    indices: List[int] = field(default_factory=list)
    batch_index: int = -1
    n_padded: int = 0                   # trailing duplicates from pad_last

    def __len__(self) -> int:
        return int(self.images.shape[0])

    @property
    def n_real(self) -> int:
        """Images that are not `pad_last` duplicates (`len(batch)` includes the duplicates)."""
        return max(0, int(self.images.shape[0]) - int(self.n_padded))

    @property
    def shape_key(self) -> Tuple[int, ...]:
        return tuple(self.images.shape)


@dataclass(frozen=True)
class WorkerBudget:
    """Resolved concurrency plan. Every field is a thread/process count."""

    num_workers: int
    decode_workers: int
    worker_torch_threads: int
    streams_per_device: int
    devices: Tuple[str, ...]
    cpu_count: int

    @property
    def forward_streams(self) -> int:
        return len(self.devices) * self.streams_per_device

    def total_threads(self) -> int:
        return (self.num_workers * self.decode_workers
                + self.forward_streams + 2)

    def describe(self) -> str:
        return (f"{self.num_workers} workers x {self.decode_workers} decode "
                f"+ {self.forward_streams} streams "
                f"({len(self.devices)}x{self.streams_per_device}) "
                f"= {self.total_threads()}/{self.cpu_count} threads")


def plan_worker_budget(
    devices: Sequence[str],
    *,
    num_workers: Optional[int] = None,
    streams_per_device: Optional[int] = None,
    decode_workers: Optional[int] = None,
    cpu_count: Optional[int] = None,
    oversubscribe: float = 1.0,
    forward_on_cpu: bool = False,
) -> WorkerBudget:
    """Choose worker and thread counts for this host.

    The total budget is `os.cpu_count()` unless `cpu_count` is given.
    """
    cpus = int(cpu_count or os.cpu_count() or 8)
    devs = tuple(devices) or ("cpu",)

    if forward_on_cpu:
        spd = int(streams_per_device or 1)
        nw = int(num_workers or max(1, cpus // 8))
        dw = decode_workers if decode_workers else _decode_workers_for(nw, cpus)
        return WorkerBudget(num_workers=nw, decode_workers=dw,
                            worker_torch_threads=max(1, cpus // max(1, nw)),
                            streams_per_device=spd, devices=devs, cpu_count=cpus)

    spd = int(streams_per_device or 2)
    forward = len(devs) * spd
    ingest_budget = max(1, cpus - forward - 2)
    nw = int(num_workers or min(16, max(4, int(ingest_budget / 6 * oversubscribe))))
    nw = max(1, nw)
    dw = int(decode_workers) if decode_workers else _decode_workers_for(nw, cpus)
    return WorkerBudget(num_workers=nw, decode_workers=dw,
                        worker_torch_threads=2, streams_per_device=spd,
                        devices=devs, cpu_count=cpus)


def _decode_workers_for(outer: int, cpus: Optional[int] = None) -> int:
    """Decode threads per ingest worker for a budget of `cpus` cores.

    Same formula as `dng_raw.decode_workers_for`, but for a given core budget.
    """
    budget = int(cpus) if cpus else (os.cpu_count() or 1)
    if outer <= 1:
        return max(1, budget)
    return max(2, budget // outer)


class CompileWindow:
    """Sliding window of compiled batch shapes over a pipeline replica."""

    def __init__(self, pipeline: Any, device: str, *, window: int = 8,
                 min_images: int = 5, verbose: bool = False) -> None:
        self.pipeline = pipeline
        self.device = device
        self.window = int(window)
        self.min_images = int(min_images)
        self.verbose = verbose
        self.hot: List[Tuple[int, ...]] = []
        self.stall_seconds = 0.0
        self.compiled_groups = 0
        self._lock = threading.Lock()

    def _modules(self) -> List[Any]:
        return [m for m in getattr(self.pipeline, "_module_list", [])
                if hasattr(m, "compiled_forward")]

    def _widen(self) -> None:
        """Raise each module's per-instance shape limit to hold this window."""
        for m in self._modules():
            try:
                m.compile_max_shapes = max(int(getattr(m, "compile_max_shapes", 8)),
                                           self.window + 2)
            except Exception:
                pass

    def evict(self, shape: Tuple[int, ...]) -> None:
        """Release a shape's slot once its group is fully consumed."""
        with self._lock:
            if shape in self.hot:
                self.hot.remove(shape)
        for m in self._modules():
            hot = m.__dict__.get("_compile_shape_hot")
            seen = m.__dict__.get("_compile_shape_seen")
            # Module input shapes differ from the batch shape (demosaic changes the channel count),
            # so match on batch and spatial dims only.
            if isinstance(hot, set):
                for k in [k for k in hot
                          if len(k) == 4 and k[0] == shape[0]
                          and k[2] == shape[2] and k[3] == shape[3]]:
                    hot.discard(k)
            if isinstance(seen, dict):
                for k in [k for k in seen
                          if len(k) == 4 and k[0] == shape[0]
                          and k[2] == shape[2] and k[3] == shape[3]]:
                    seen.pop(k, None)

    def warm(self, images: Tensor, metadata: Any) -> None:
        """Compile for this batch shape ahead of the timed forwards.

        Runs the full chain, since `compiled_forward` keys on each module's own input shape.
        """
        shape = tuple(images.shape)
        with self._lock:
            if shape in self.hot:
                return
            while len(self.hot) >= self.window:
                self.evict(self.hot[0])
            self.hot.append(shape)
        self._widen()
        t0 = time.perf_counter()
        try:
            with _COMPILE_LOCK, torch.no_grad():
                for _ in range(2):            # compile triggers on the second sighting
                    self.pipeline._forward(images, metadata)
                _sync(self.device)
        except Exception as e:                # a failed warm-up must not be fatal
            if self.verbose:
                print(f"  [warmup] {shape} failed: {type(e).__name__}: {e}",
                      flush=True)
            with self._lock:
                if shape in self.hot:
                    self.hot.remove(shape)
            return
        self.stall_seconds += time.perf_counter() - t0
        self.compiled_groups += 1
        if self.verbose:
            print(f"  [warmup] compiled {shape} in "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)


def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        # Pass the device: a new thread's current device is cuda:0.
        torch.cuda.synchronize(device)
    elif str(device) == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass


_WS: Dict[str, Any] = {}


def _pack_meta(mb):
    """Flatten an encoded Metadata into numpy arrays for transfer from a worker.

    Metadata is many small tensors; each would need its own shared-memory transfer. numpy arrays
    pickle as plain bytes, so they cross the process boundary in one blob.

    Non-tensor values (variable-length lists, object fields) pass through unchanged.
    """
    import numpy as np                                   # noqa: F401
    packed = {}
    for k, v in mb.tensors.items():
        if isinstance(v, torch.Tensor):
            packed[k] = ("t", v.detach().cpu().numpy())
        elif isinstance(v, dict):
            packed[k] = ("d", {kk: vv.detach().cpu().numpy()
                               for kk, vv in v.items()
                               if isinstance(vv, torch.Tensor)})
        else:
            packed[k] = ("o", v)
    return packed, dict(getattr(mb, "_uniform", {}) or {})


def _unpack_meta(packed, uniform, schema):
    """Inverse of `_pack_meta`."""
    from ..metadata.batch import Metadata
    out = {}
    for k, (kind, v) in packed.items():
        if kind == "t":
            out[k] = torch.from_numpy(v)
        elif kind == "d":
            out[k] = {kk: torch.from_numpy(vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return Metadata(out, schema, uniform=uniform)


# Per-camera profile fields are identical across frames from one body; keep one instance per batch.
_SHARED_OBJECT_KEYS = (
    "profile_lut", "hsv_lut_1", "hsv_lut_2", "noise_profile",
    "linearization_table", "profile_gain_table_map",
)

# digest -> shared instance (about one per camera model)
_OBJ_CANON: Dict[str, Any] = {}
_OBJ_CANON_MAX = 64


def _obj_digest(value: Any) -> Optional[str]:
    """Content hash of an array-like metadata value, or None if it cannot be hashed."""
    import hashlib
    import numpy as np

    def feed(h, v) -> bool:
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                return False
            h.update(str(v.dtype).encode())
            h.update(str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
            return True
        if isinstance(v, (list, tuple)):
            h.update(b"[")
            for item in v:
                if not feed(h, item):
                    return False
            h.update(b"]")
            return True
        return False

    h = hashlib.blake2b(digest_size=16)
    return h.hexdigest() if feed(h, value) else None


def _canonicalise_shared_objects(metas: List[Dict[str, Any]]) -> None:
    """Replace value-identical object fields across a batch with one shared instance.

    Safe because metadata is read-only downstream: `preprocess_metadata` builds new tensors.
    """
    if not metas:
        return
    for key in _SHARED_OBJECT_KEYS:
        present = [m for m in metas if m.get(key) is not None]
        if not present:
            continue
        for m in present:
            v = m[key]
            d = _obj_digest(v)
            if d is None:
                continue
            canon = _OBJ_CANON.get(d)
            if canon is None:
                if len(_OBJ_CANON) >= _OBJ_CANON_MAX:
                    _OBJ_CANON.clear()
                _OBJ_CANON[d] = v
                canon = v
            m[key] = canon


def _worker_init(dataset: RawDataset, torch_threads: int,
                 decode_workers: int) -> None:
    torch.set_num_threads(max(1, int(torch_threads)))
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    _WS.update(_make_state(dataset, decode_workers))


def _make_state(dataset: RawDataset, decode_workers: int) -> Dict[str, Any]:
    """What `_prepare_batch` works on: the dataset, a collate and an encoder."""
    from ..metadata.encoder import MetadataEncoder
    dataset.decode_workers = decode_workers
    return {"ds": dataset, "collate": _make_collate(), "encoder": MetadataEncoder()}


def _make_collate():
    from .collate import ISPCollateFunction
    return ISPCollateFunction(pad_value=0.0, pad_to_multiple=1,
                              return_metadata_batch=False)


def _worker_ping(_x) -> int:
    """No-op used to wait until every pool worker has run its initializer."""
    return 0


def _worker_prepare(job: Tuple[int, List[int]]):
    """Decode, collate and encode one batch. Runs in a worker process."""
    return _prepare_batch(_WS, job)


def _prepare_batch(ws: Dict[str, Any], job: Tuple[int, List[int]]):
    bidx, indices = job
    ds: RawDataset = ws["ds"]
    collate = ws["collate"]
    try:
        items = [ds._load_item(i) for i in indices]
        images = [it[0] for it in items]
        metas = [it[1] for it in items]
        from .collate import ISPCollateFunction
        orients = ISPCollateFunction._extract_orientations_from_metadata_list(metas)
        batched, padding = collate._collate_images(images, orientations=orients)
        # Shared memory is only needed across a process; inline it would be a full-frame copy.
        if not ws.get("inline"):
            try:
                batched.share_memory_()
            except Exception:
                pass
        # Encode in the worker: encode_batch is pure Python, so on the consumer threads it would block the other streams.
        # Byte-identical profile data is shared so the encoder can mark those fields uniform.
        _canonicalise_shared_objects(metas)
        mb = ws["encoder"].encode_batch(metas)
        return bidx, indices, batched, (*_pack_meta(mb), metas), padding, None
    except Exception as e:
        return bidx, indices, None, None, None, f"{type(e).__name__}: {e}"


class RawLoader:
    """Prefetching, shape-grouped loader with optional multi-stream forwards.

    Args:
        dataset: an `RawDataset`.
        batch_size: images per forward.
        devices: devices to run forwards on: "auto" (every CUDA device, else MPS, else CPU), one
            name such as "cpu", or a sequence such as `("cuda:0", "cuda:1")`.
        streams_per_device: concurrent forward threads per device.
        num_workers: ingest processes. None plans automatically (see `plan_worker_budget`);
            0 runs inline, which keeps tracebacks for debugging.
        optimize_processing: group by camera + shape, visit largest groups first, and (with
            `warmup=True`) manage a sliding compile window.
        warmup: pre-warm `torch.compile`. Off by default; helps with fixed-size crops or one
            camera.
        pipeline_factory: `fn(device) -> Pipeline`, called once per device; required for `.map()`.
            Pipelines must not be `deepcopy`'d (buffers and compile state do not survive).
        prefetch_batches: ready-batch queue depth; None derives it from the stream count and a
            host-memory budget.
        on_error: "warn" (default) skips a batch that failed to load, with a `ModispWarning`, and
            lists it in `loader.errors`; "raise" raises `RuntimeError` at the first failed batch.
    """

    def __init__(
        self,
        dataset: RawDataset,
        *,
        batch_size: int = 8,
        shuffle: bool = False,
        devices: Union[str, Sequence[str]] = "auto",
        streams_per_device: Optional[int] = None,
        num_workers: Optional[int] = None,
        decode_workers: Optional[int] = None,
        cpu_count: Optional[int] = None,
        oversubscribe: float = 1.0,
        optimize_processing: bool = True,
        group_order: Optional[str] = None,
        drop_last: bool = False,
        pad_last: bool = False,
        seed: int = 0,
        pipeline_factory: Optional[Callable[[str], Any]] = None,
        warmup: bool = False,
        compile_window: int = 8,
        warmup_min_images: int = 5,
        prefetch_batches: Optional[int] = None,
        prefetch_threads: int = 2,
        host_prefetch_fraction: float = 0.15,
        normalize: bool = True,
        verbose: bool = False,
        on_error: str = "warn",
    ) -> None:
        if on_error not in ("warn", "raise"):
            raise ValueError(f"on_error must be 'warn' or 'raise', got {on_error!r}")
        self.on_error = on_error
        self.errors: List[str] = []
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.devices = resolve_devices(devices)
        self.pipeline_factory = pipeline_factory
        self.warmup = bool(warmup)
        self.compile_window = int(compile_window)
        self.warmup_min_images = int(warmup_min_images)
        self.normalize = bool(normalize)
        self.verbose = bool(verbose)
        self.seed = int(seed)

        forward_on_cpu = all(str(d).startswith("cpu") for d in self.devices)
        self.budget = plan_worker_budget(
            self.devices, num_workers=num_workers,
            streams_per_device=streams_per_device, decode_workers=decode_workers,
            cpu_count=cpu_count, oversubscribe=oversubscribe,
            forward_on_cpu=forward_on_cpu,
        )
        self.num_workers = self.budget.num_workers if num_workers is None else int(num_workers)
        self.prefetch_threads = max(1, int(prefetch_threads))

        self.sampler = ShapeGroupedBatchSampler(
            dataset.corpus, self.batch_size, shuffle=shuffle,
            group_order=group_order or ("size_desc" if optimize_processing else "key"),
            drop_last=drop_last, pad_last=pad_last, seed=seed,
        )
        self._plan = self.sampler.batches()
        self._plan_groups = self.sampler.group_for_batch()
        # Count padding from the batch plan: indices are unique within a group, so a repeat in a
        # batch is padding.
        self._pad_per_batch = [len(b) - len(set(b)) for b in self._plan]

        if prefetch_batches is not None:
            self.prefetch_batches = int(prefetch_batches)
        else:
            self.prefetch_batches = max(2, 2 * self.budget.forward_streams)
        self._host_fraction = host_prefetch_fraction

        self._pipelines: Dict[str, Any] = {}
        self._windows: Dict[str, CompileWindow] = {}
        self._meta_locks: Dict[str, threading.RLock] = {}
        self._pool = None
        self._encoder = None

    def __len__(self) -> int:
        return len(self._plan)

    @property
    def n_images(self) -> int:
        return sum(len(b) for b in self._plan)

    def describe(self) -> str:
        return (f"RawLoader({len(self.dataset)} samples, "
                f"{len(self._plan)} batches of {self.batch_size}, "
                f"{self.budget.describe()}, warmup={self.warmup})")

    def pipeline_for(self, device: str) -> Any:
        if device not in self._pipelines:
            if self.pipeline_factory is None:
                raise RuntimeError("pipeline_factory is required for .map()")
            pipe = self.pipeline_factory(device)
            self._pipelines[device] = pipe
            self._meta_locks[device] = threading.RLock()
            if self.warmup:
                self._windows[device] = CompileWindow(
                    pipe, device, window=self.compile_window,
                    min_images=self.warmup_min_images, verbose=self.verbose)
        return self._pipelines[device]

    def _start_pool(self):
        if self.num_workers <= 0 or self._pool is not None:
            return
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        from ..runtime.options import spawn_environ
        with spawn_environ():
            self._pool = ctx.Pool(
                processes=self.num_workers, initializer=_worker_init,
                initargs=(self.dataset, self.budget.worker_torch_threads,
                          self.budget.decode_workers))

    def start(self) -> "RawLoader":
        """Start the ingest workers (idempotent); returns self."""
        if self.num_workers > 0 and self._pool is None:
            self._start_pool()
            # More tasks than workers, so every worker runs its initializer before we return.
            try:
                list(self._pool.map(_worker_ping,
                                    range(self.num_workers * 4), chunksize=1))
            except Exception:                       # pragma: no cover
                pass
        return self

    def _raw_batches(self, only: Optional[set] = None) -> Iterator[Tuple[int, List[int], Tensor, List[Dict], Any, Optional[str]]]:
        jobs = [j for j in enumerate(self._plan) if only is None or j[0] in only]
        if self.num_workers <= 0:
            # Per loader: two inline loaders must not share the module-level slot.
            torch.set_num_threads(max(1, int(self.budget.worker_torch_threads)))
            os.environ.setdefault("MALLOC_ARENA_MAX", "2")
            ws = _make_state(self.dataset, self.budget.decode_workers)
            ws["inline"] = True
            if self.prefetch_threads > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=self.prefetch_threads) as ex:
                    pending: "List[Any]" = []
                    it = iter(jobs)
                    for _ in range(self.prefetch_threads + 1):
                        try:
                            pending.append(ex.submit(bind_context(_prepare_batch), ws, next(it)))
                        except StopIteration:
                            break
                    while pending:
                        fut = pending.pop(0)
                        try:
                            pending.append(ex.submit(bind_context(_prepare_batch), ws, next(it)))
                        except StopIteration:
                            pass
                        yield fut.result()
                return
            for j in jobs:
                yield _prepare_batch(ws, j)
            return
        self._start_pool()
        for r in self._pool.imap_unordered(_worker_prepare, jobs, chunksize=1):
            yield r

    def _finalize(self, bidx, indices, batched, metas, padding, device) -> ReadyBatch:
        """Move to device, normalize and unpack metadata. Runs on the consumer."""
        from ..core.base import _to_device, normalize_raw_batch
        from ..metadata.encoder import MetadataEncoder

        x = _to_device(batched, device)
        if self.normalize:
            x = normalize_raw_batch(x)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        # `metas` is normally encoded by the worker already; the dict case is the inline path.
        if self._encoder is None:
            self._encoder = MetadataEncoder()
        if isinstance(metas, tuple) and len(metas) == 3:
            mb = _unpack_meta(metas[0], metas[1], self._encoder.schema).to(device)
            mb._sources = list(metas[2])        # per-image source values, so crops can be planned
        elif hasattr(metas, "to"):
            mb = metas.to(device)
        else:
            mb = self._encoder.encode_batch(metas, device=torch.device(device))
        n_pad = (self._pad_per_batch[bidx]
                 if 0 <= bidx < len(self._pad_per_batch) else 0)
        return ReadyBatch(images=x, metadata=mb, padding_info=padding,
                          device=device, group=self._plan_groups[bidx]
                          if bidx < len(self._plan_groups) else None,
                          sample_ids=[self.dataset.samples[i].identifier()
                                      for i in indices],
                          indices=list(indices), batch_index=bidx,
                          n_padded=n_pad)

    def first_batch_per_group(self) -> Iterator[ReadyBatch]:
        """The first batch of every batch group.

        For compiling ahead of a render: covers every shape and camera without decoding the rest.
        """
        firsts: Dict[str, int] = {}
        for bidx, grp in enumerate(self._plan_groups):
            firsts.setdefault(repr(getattr(grp, "key", grp)), bidx)
        device = self.devices[0]
        for bidx, indices, batched, metas, padding, err in self._raw_batches(set(firsts.values())):
            if err is None:
                yield self._finalize(bidx, indices, batched, metas, padding, device)
            else:
                self._batch_failed(bidx, err)

    def _batch_failed(self, bidx: int, err: Any) -> None:
        """Record a failed batch; warn, or raise when ``on_error="raise"``."""
        self.errors.append(f"batch {bidx}: {err}")
        if self.on_error == "raise":
            raise RuntimeError(f"RawLoader: batch {bidx} failed: {err}")
        _warnings.warn(f"RawLoader: batch {bidx} failed: {err}", ModispWarning, stacklevel=3)

    def __iter__(self) -> Iterator[ReadyBatch]:
        """Single-stream iteration; batches land on the first device."""
        device = self.devices[0]
        for bidx, indices, batched, metas, padding, err in self._raw_batches():
            if err is not None:
                self._batch_failed(bidx, err)
                continue
            yield self._finalize(bidx, indices, batched, metas, padding, device)

    def map(
        self,
        fn: Optional[Callable[..., Any]] = None,
        *,
        num_streams: Optional[int] = None,
        ordered: bool = False,
        collect: bool = True,
    ) -> List[Any]:
        """Run `fn` over every batch with concurrent forward streams.

        `fn(batch: ReadyBatch, pipeline, device) -> Any`. If omitted, runs `pipeline._forward` and
        discards the result (for throughput benchmarks).

        A batch that fails to load, or whose `fn` or forward raises, is skipped. As in iteration,
        `on_error="warn"` warns once per failure after the run and lists it in `loader.errors`;
        `on_error="raise"` stops and raises a `RuntimeError` for the first one.

        Streams share one `Pipeline` replica per device; per-stream replicas would each have their
        own compile cache. `_run_metadata_preprocessing` mutates the batch in place, so it runs
        under a per-device lock. `torch.cuda.empty_cache()` runs only after an out-of-memory error.
        """
        streams = int(num_streams or self.budget.forward_streams)
        streams = max(1, streams)
        for d in self.devices:
            self.pipeline_for(d)

        q: "queue.Queue[Optional[Tuple]]" = queue.Queue(maxsize=self.prefetch_batches)
        results: List[Any] = []
        results_lock = threading.Lock()
        errors: List[str] = []
        stop = threading.Event()

        # Timing counters, exposed as `self.stats`.
        stats = {"producer_blocked_s": 0.0, "consumer_blocked_s": 0.0,
                 "device_s": 0.0, "finalize_s": 0.0, "batches": 0}
        stats_lock = threading.Lock()
        self.stats = stats

        def producer():
            try:
                for item in self._raw_batches():
                    if stop.is_set():
                        break
                    t0 = time.perf_counter()
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            pass
                    blocked = time.perf_counter() - t0
                    with stats_lock:
                        stats["producer_blocked_s"] += blocked
            except Exception as e:
                errors.append(f"producer: {type(e).__name__}: {e}")
            finally:
                for _ in range(streams):
                    while not stop.is_set():
                        try:
                            q.put(None, timeout=0.2)
                            break
                        except queue.Full:
                            pass

        def consumer(sid: int):
            device = self.devices[sid % len(self.devices)]
            if str(device).startswith("cuda"):
                # As in _sync.
                try:
                    torch.cuda.set_device(device)
                except Exception:
                    pass
            pipe = self.pipeline_for(device)
            lock = self._meta_locks[device]
            window = self._windows.get(device)
            inflight: List[Any] = []
            pipeline_depth = max(1, int(getattr(self, "pipeline_depth", 2)))
            while not stop.is_set():
                t_wait = time.perf_counter()
                try:
                    item = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                blocked = time.perf_counter() - t_wait
                if item is None:
                    for _e in inflight:
                        try:
                            _e.synchronize()
                        except Exception:
                            pass
                    inflight.clear()
                    break
                with stats_lock:
                    stats["consumer_blocked_s"] += blocked
                bidx, indices, batched, metas, padding, err = item
                if err is not None:
                    errors.append(f"batch {bidx}: {err}")
                    if self.on_error == "raise":
                        stop.set()
                    continue
                try:
                    t_fin = time.perf_counter()
                    batch = self._finalize(bidx, indices, batched, metas,
                                           padding, device)
                    fin = time.perf_counter() - t_fin
                    t_dev = time.perf_counter()
                    batch.metadata = pipe._with_overrides(batch.metadata)
                    with lock, torch.no_grad():
                        # The forward runs without autograd, so metadata only a gradient needs
                        # (e.g. linearization's full-frame masks) is not built.
                        pipe._run_metadata_preprocessing(
                            batch.metadata, batch.images.shape, 1)
                        if window is not None and batch.group is not None \
                                and batch.group.n_images >= window.min_images:
                            window.warm(batch.images, batch.metadata)
                    with torch.no_grad():
                        out = (fn(batch, pipe, device) if fn is not None
                               else pipe._forward(batch.images, batch.metadata))
                    # Sync every few forwards, not every one, so the next batch's copy overlaps compute.
                    if str(device).startswith("cuda"):
                        ev = torch.cuda.Event()
                        ev.record()
                        inflight.append(ev)
                        if len(inflight) > pipeline_depth:
                            inflight.pop(0).synchronize()
                    else:
                        _sync(device)
                    with stats_lock:
                        stats["device_s"] += time.perf_counter() - t_dev
                        stats["finalize_s"] += fin
                        stats["batches"] += 1
                    if collect and fn is not None:
                        with results_lock:
                            results.append((bidx, out) if ordered else out)
                    else:
                        # n_real, not len(batch): pad_last adds duplicates.
                        with results_lock:
                            results.append((bidx, batch.n_real) if ordered
                                           else batch.n_real)
                    del out
                except Exception as e:
                    # Only an out-of-memory error justifies dropping the cache.
                    errors.append(f"batch {bidx} on {device}: "
                                  f"{type(e).__name__}: {e}")
                    if self.on_error == "raise":
                        stop.set()
                    if str(device).startswith("cuda") and \
                            isinstance(e, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()

        prod = threading.Thread(target=bind_context(producer), daemon=True)
        prod.start()
        threads = [threading.Thread(target=bind_context(consumer), args=(i,), daemon=True)
                   for i in range(streams)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        stop.set()
        prod.join(timeout=30)

        self.errors = errors
        if errors:
            if self.on_error == "raise":
                raise RuntimeError(f"RawLoader.map: {errors[0]}")
            for e in errors:
                _warnings.warn(f"RawLoader.map: {e}", ModispWarning, stacklevel=2)
        if ordered:
            results.sort(key=lambda r: r[0])
            return [r[1] for r in results]
        return results

    def shutdown(self) -> None:
        if self._pool is not None:
            try:
                self._pool.terminate()
                self._pool.join()
            except Exception:
                pass
            self._pool = None

    def __enter__(self) -> "RawLoader":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
