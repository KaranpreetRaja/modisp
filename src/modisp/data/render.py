"""`ISPRenderer`: render a directory of raw files across processes and devices.

Typical use is one call:

    from modisp.data import render_many

    report = render_many("/data/raws", out_dir="/data/png")
    print(report.images_per_second)

or from a shell, with no script at all:

    python -m modisp.data /data/raws -o /data/png
    python -m modisp.data /data/raws --benchmark --limit 200

For anything beyond one output file per input, pass a callback. It runs in the worker, so results
never cross a process boundary:

    def save(batch, output):                        # in mypkg/sink.py
        for i, sid in enumerate(batch.sample_ids):
            np.save(f"/out/{sid}.npy", output[i].cpu().numpy())

    render_many("/data/raws", on_batch="mypkg.sink:save")

`num_workers` and `devices` default to a plan derived from the host; override only if needed.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, List, Optional, Sequence, Tuple, Union)

from ..warnings import PerformanceHint, warn
from .loader import resolve_devices

__all__ = [
    "RenderReport",
    "ISPRenderer",
    "render_many",
    "plan_render_workers",
]


@dataclass
class RenderReport:
    """Counts and timings of a render run."""

    n_images: int = 0
    n_ok: int = 0
    n_failed: int = 0
    wall_s: float = 0.0
    render_s: float = 0.0
    startup_s: float = 0.0
    compile_s: float = 0.0
    workers: int = 0
    devices: Tuple[str, ...] = ()
    torch_threads: int = 0              # intra-op threads given to each worker
    allocator: str = "system"           # malloc the forward workers actually ran with
    ingest_workers: int = 0             # ingest processes per forward worker
    errors: List[str] = field(default_factory=list)
    per_worker: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def images_per_second(self) -> float:
        """Throughput over the render window, excluding startup and compile."""
        return self.n_ok / self.render_s if self.render_s > 0 else 0.0

    @property
    def images_per_second_wall(self) -> float:
        """Throughput over total wall time, startup and compile included."""
        return self.n_ok / self.wall_s if self.wall_s > 0 else 0.0

    def __str__(self) -> str:
        return (f"{self.n_ok}/{self.n_images} images in {self.render_s:.1f}s "
                f"({self.images_per_second:.2f} img/s) on {self.workers} workers "
                f"x {len(self.devices)} device(s); "
                f"startup {self.startup_s:.1f}s, compile {self.compile_s:.1f}s"
                + (f", {self.n_failed} failed" if self.n_failed else ""))


def plan_render_workers(devices: Sequence[str],
                        n_images: int,
                        *,
                        num_workers: Optional[int] = None,
                        cpu_count: Optional[int] = None,
                        compiled: bool = False) -> int:
    """Number of forward processes: `num_workers` if given, else planned from devices and CPU count."""
    cpus = int(cpu_count or os.cpu_count() or 8)
    if num_workers:
        return max(1, int(num_workers))
    on_cpu = all(str(d).startswith("cpu") for d in devices)
    if on_cpu:
        n = max(1, (cpus * 2) // 3)
    else:
        n = max(1, len(devices)) * (3 if compiled else 1)
    return max(1, min(n, max(1, n_images)))


def _image_costs(paths: Sequence[str]) -> Dict[str, float]:
    """Relative render cost per image, taken as pixel count.

    Images whose header cannot be read get the median cost (1.0 for all if scanning is unavailable).
    """
    costs: Dict[str, float] = {}
    try:
        from .scan import peek_raw_shape
    except Exception:
        return {p: 1.0 for p in paths}
    for p in paths:
        try:
            shp = peek_raw_shape(p)
            px = 1.0
            for d in shp[-2:]:                      # (planes, H, W): H * W
                px *= float(d)
            costs[p] = max(1.0, px)
        except Exception:
            costs[p] = 0.0
    med = sorted(v for v in costs.values() if v > 0)
    fill = med[len(med) // 2] if med else 1.0
    return {p: (v if v > 0 else fill) for p, v in costs.items()}


def _shard_by_shape(paths: Sequence[str], n: int,
                    keep_groups_whole: bool = False,
                    balance: bool = False) -> List[List[str]]:
    """Split paths into `n` cost-balanced shards, same-shape images adjacent.

    `keep_groups_whole=True` assigns whole shape groups to workers (better under `torch.compile`).

    `balance=True` (with keep_groups_whole) also cuts any group costing more than half a worker's
    fair share into near-equal contiguous pieces before assignment. Otherwise a large camera group
    stays on one worker and the others wait for it. Output is unchanged.
    """
    paths = list(paths)
    n = max(1, int(n))
    if n == 1:
        return [paths]

    keys: Dict[str, Any] = {}
    try:
        from .scan import group_key_for_path
        for p in paths:
            try:
                keys[p] = group_key_for_path(p)
            except Exception:
                keys[p] = ("_unknown",)
    except Exception:
        keys = {p: ("_all",) for p in paths}

    shards: List[List[str]] = [[] for _ in range(n)]
    load = [0.0] * n

    if keep_groups_whole:
        groups: Dict[Any, List[str]] = {}
        for p in paths:
            groups.setdefault(keys[p], []).append(p)
        costs = _image_costs(paths)
        pieces = list(groups.values())
        while len(pieces) < n:
            j = max(range(len(pieces)), key=lambda k: len(pieces[k]))
            if len(pieces[j]) < 2:
                break
            big = pieces.pop(j)
            half = len(big) // 2
            pieces.extend([big[:half], big[half:]])
        if balance:
            target = sum(costs[p] for p in paths) / (2.0 * n)
            cut: List[List[str]] = []
            for piece in pieces:
                c = sum(costs[x] for x in piece)
                k = min(len(piece), max(1, int(math.ceil(c / target)))) if target > 0 else 1
                if k <= 1:
                    cut.append(piece)
                    continue
                size = int(math.ceil(len(piece) / k))
                cut.extend(piece[j:j + size] for j in range(0, len(piece), size))
            pieces = cut
        for members in sorted(pieces, key=lambda m: -sum(costs[x] for x in m)):
            i = load.index(min(load))
            shards[i].extend(members)
            load[i] += sum(costs[x] for x in members)
    else:
        costs = _image_costs(paths)
        for p in sorted(paths, key=lambda q: -costs[q]):
            i = load.index(min(load))
            shards[i].append(p)
            load[i] += costs[p]

    out = []
    for sh in shards:
        if not sh:
            continue
        # Same-shape images adjacent, so the sampler can still batch them.
        sh.sort(key=lambda q: (str(keys.get(q)), q))
        out.append(sh)
    return out


def _count_shapes(paths: Sequence[str]) -> int:
    """Number of distinct raw shapes in a shard (sizes the compiled-shape limit)."""
    try:
        from .scan import peek_raw_shape
    except Exception:
        return 0
    seen = set()
    for p in paths:
        try:
            seen.add(tuple(peek_raw_shape(p)))
        except Exception:
            pass
    return len(seen)


def _shard_round_robin(paths: Sequence[str], n: int) -> List[List[str]]:
    """Even split that ignores shape; best when every image has a different size."""
    paths = list(paths)
    n = max(1, min(int(n), len(paths)))
    shards: List[List[str]] = [[] for _ in range(n)]
    for i, p in enumerate(paths):
        shards[i % n].append(p)
    return [s for s in shards if s]


def _default_pipeline(modules: Optional[Sequence[str]], device: str,
                      use_compile: bool,
                      n_shapes: Optional[int] = None,
                      compile_scope: str = "pointwise",
                      options: Optional[Dict[str, Any]] = None):
    from ..core.base import Pipeline
    from ..pipelines import StandardPipeline

    from ..pipelines._options import with_demosaic

    options = dict(options or {})
    demosaic = options.pop("demosaic", None)
    mods = list(modules) if modules else list(StandardPipeline.MODULES)
    stages = with_demosaic(mods, mods, demosaic) or mods

    class _Render(Pipeline):
        MODULES = stages

    pl = _Render(**options).to(device).eval()
    if use_compile:
        pl.compile(dynamic=True)
        _apply_compile_scope(pl, mods, compile_scope)
        # No intermediates are requested, so consecutive compiled modules can run as one function
        # (with optimize_runtime on).
        pl.fuse_compiled = True
        if n_shapes:
            for m in pl._module_list:
                if hasattr(m, "compile_max_shapes"):
                    m.compile_max_shapes = max(int(getattr(m, "compile_max_shapes", 8)),
                                               int(n_shapes) + 2)
    return pl


def _apply_compile_scope(pl, names: Sequence[str], scope: str) -> None:
    """Restrict torch.compile to part of the pipeline.

    ``"pointwise"`` (the CPU default) compiles only modules flagged `pointwise=True`: camera_to_xyz,
    hue_sat_map, exposure_curve, profile_lut, tone_map, color_space_transform, gamma_correction.
    Their Dynamo guards depend only on shape; the other modules guard on per-image
    metadata and would recompile. Demosaic guards only on the CFA pattern (a few variants), so on GPU it is included
    (``"pointwise,demosaic"``, the GPU default). ``"all"`` compiles everything; a comma list names
    modules explicitly.
    """
    if scope in (None, "", "all"):
        return
    want = {s.strip() for s in str(scope).split(",") if s.strip()}
    for name, m in zip(names, pl._module_list):
        keep = name in want or ("pointwise" in want and getattr(m, "pointwise", False))
        if not keep:
            m.compilable = False


def _raise_dynamo_limits() -> None:
    """Raise Dynamo's recompile limits.

    Each module compiles one variant per (shape, LUT presence); past Dynamo's default limit it
    silently falls back to eager.
    """
    try:
        import torch._dynamo.config as c
        for k in ("recompile_limit", "cache_size_limit"):
            if hasattr(c, k):
                setattr(c, k, max(int(getattr(c, k)), 1024))
        for k in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
            if hasattr(c, k):
                setattr(c, k, max(int(getattr(c, k)), 8192))
    except Exception:
        pass


_TCMALLOC_CANDIDATES = tuple(
    f"{d}/{name}"
    for name in ("libtcmalloc_minimal.so.4", "libtcmalloc.so.4")
    for d in ("/lib64", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib"))


def _find_tcmalloc() -> Optional[str]:
    """Absolute path to libtcmalloc_minimal, or None. `MODISP_TCMALLOC` overrides."""
    from ..runtime import env
    cand = [env("TCMALLOC", "")] + list(_TCMALLOC_CANDIDATES)
    for c in cand:
        if c and os.path.isfile(c):
            return c
    try:
        import ctypes.util
        name = ctypes.util.find_library("tcmalloc_minimal")
        if name:
            for d in ("/lib64", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib"):
                if os.path.isfile(os.path.join(d, name)):
                    return os.path.join(d, name)
    except Exception:
        pass
    return None


def _allocator_env(choice: Optional[str], devices: Sequence[str],
                   verbose: bool = True, explicit: bool = True) -> Dict[str, str]:
    """Environment to spawn CPU forward workers under tcmalloc.

    PyTorch on CPU has no caching allocator, so large intermediates are mapped and zeroed again on
    every use. tcmalloc reuses freed spans instead. Output is the same.

    Returns {} unless every device is a CPU (GPU tensors use CUDA's caching allocator), and if the
    library cannot be found; workers then tune glibc instead (`modisp.runtime.tune_malloc`,
    with optimize_runtime on).

    Args:
        choice: None / "system" = off; "tcmalloc" = on; or an explicit .so path.
        explicit: the caller asked for it, so warn when it cannot be honored (the default chosen by
            optimize_runtime stays silent).
    """
    if not choice or choice == "system":
        return {}
    if not all(str(d).startswith("cpu") for d in devices):
        if verbose and explicit:
            print("[render] cpu_allocator ignored: not a CPU-only run", flush=True)
        return {}
    lib = choice if os.path.sep in str(choice) else _find_tcmalloc()
    if not lib or not os.path.isfile(lib):
        if verbose and explicit:
            print(f"[render] cpu_allocator={choice!r}: library not found; "
                  "using the system allocator", flush=True)
        return {}
    prior = os.environ.get("LD_PRELOAD", "")
    preload = lib if not prior else (prior if lib in prior.split(":") else f"{lib}:{prior}")
    return {
        "LD_PRELOAD": preload,
        # tcmalloc logs every allocation above this size.
        "TCMALLOC_LARGE_ALLOC_REPORT_THRESHOLD": str(1 << 40),
    }


def _cpu_topology() -> Dict[int, List[List[int]]]:
    """socket -> physical cores, each a list of its logical CPUs.

    Read from /sys (Linux), restricted to the CPUs this process may use (taskset/cgroup). Empty
    dict if unavailable.
    """
    try:
        allowed = os.sched_getaffinity(0)
        cores: Dict[Tuple[int, int], List[int]] = {}
        for c in sorted(allowed):
            base = f"/sys/devices/system/cpu/cpu{c}/topology"
            with open(f"{base}/physical_package_id") as f:
                pkg = int(f.read())
            with open(f"{base}/core_id") as f:
                core = int(f.read())
            cores.setdefault((pkg, core), []).append(c)
        out: Dict[int, List[List[int]]] = {}
        for (pkg, core), cpus in sorted(cores.items()):
            out.setdefault(pkg, []).append(sorted(cpus))
        return out
    except Exception:
        return {}


def _plan_cpu_blocks(n_workers: int) -> List[List[int]]:
    """Give each forward worker its own block of whole cores on one socket.

    Each worker gets whole cores (with their hyperthread siblings) on one socket, so its threads,
    ingest processes and memory stay together. With more workers than cores on a
    socket, blocks are single logical CPUs. Returns [] if the topology cannot be read (no pinning).
    """
    topo = _cpu_topology()
    if not topo or n_workers <= 0:
        return []
    sockets = sorted(topo)
    per_socket: Dict[int, List[int]] = {s: [] for s in sockets}
    for i in range(n_workers):
        per_socket[sockets[i % len(sockets)]].append(i)
    blocks: List[List[int]] = [[] for _ in range(n_workers)]
    for s, workers in per_socket.items():
        if not workers:
            continue
        cores = topo[s]
        if len(workers) <= len(cores):
            k = len(cores) // len(workers)
            for j, w in enumerate(workers):
                chunk = cores[j * k:(j + 1) * k] if j < len(workers) - 1 else cores[j * k:]
                blocks[w] = sorted(c for core in chunk for c in core)
        else:
            logical = sorted(c for core in cores for c in core)
            k = max(1, len(logical) // len(workers))
            for j, w in enumerate(workers):
                blocks[w] = logical[j * k:(j + 1) * k] or [logical[j % len(logical)]]
    return blocks


def _loaded_allocator() -> str:
    """Which malloc is mapped in this process (from /proc/self/maps)."""
    try:
        with open("/proc/self/maps") as f:
            maps = f.read()
        if "tcmalloc" in maps:
            return "tcmalloc"
        if "jemalloc" in maps:
            return "jemalloc"
    except Exception:
        pass
    return "system"


def _resolve(spec: Optional[str]):
    """Import a 'pkg.mod:attr' string (callables are passed across spawn as strings)."""
    if not spec:
        return None
    if callable(spec):
        return spec
    mod, _, attr = str(spec).partition(":")
    if not attr:
        raise ValueError(f"expected 'module:attribute', got {spec!r}")
    import importlib
    return getattr(importlib.import_module(mod), attr)


def _worker_main(cfg: Dict[str, Any], out_q, ready_q=None, go_ev=None) -> None:
    """One forward process: own GIL, own CUDA context, own ingest pool.

    torch is imported here rather than in the parent so that no CUDA context is shared between
    processes.
    """
    res: Dict[str, Any] = {"n_ok": 0, "n_err": 0, "errors": [],
                           "t_start": 0.0, "t_end": 0.0, "compile_s": 0.0,
                           "device": cfg.get("device", "?"),
                           "worker": cfg.get("worker_id", -1),
                           "allocator": _loaded_allocator()}
    try:
        if cfg.get("cpus"):
            # Before importing torch, so its OpenMP pool and the ingest processes inherit the mask.
            os.sched_setaffinity(0, set(cfg["cpus"]))
            res["cpus"] = sorted(os.sched_getaffinity(0))
        for k, v in (cfg.get("env") or {}).items():
            os.environ.setdefault(str(k), str(v))
        import torch
        torch.set_num_threads(max(1, int(cfg["torch_threads"])))
        device = cfg["device"]
        if str(device).startswith("cuda"):
            torch.cuda.set_device(device)
        if cfg["use_compile"]:
            try:
                torch._inductor.config.fx_graph_cache = True
            except Exception:
                pass
            _raise_dynamo_limits()

        from .dataset import RawDataset
        from .loader import RawLoader

        ds = RawDataset.from_paths(list(cfg["paths"]))

        factory = _resolve(cfg.get("pipeline_spec"))
        if factory is None:
            def factory(d):                                   # noqa: F811
                return _default_pipeline(cfg.get("modules"), d,
                                         cfg["use_compile"],
                                         cfg.get("n_shapes"),
                                         cfg.get("compile_scope", "pointwise"),
                                         cfg.get("pipeline_options"))

        on_batch = _resolve(cfg.get("on_batch_spec"))
        writer = _resolve(cfg.get("writer_spec"))
        out_dir = cfg.get("output_dir")

        # pad_last keeps batch shapes fixed for compile
        dl = RawLoader(
            ds, batch_size=cfg["batch_size"], devices=(device,),
            streams_per_device=1, num_workers=cfg["ingest_workers"],
            cpu_count=cfg["cpu_budget"], warmup=False,
            decode_workers=cfg.get("decode_workers"),
            prefetch_threads=cfg["prefetch_threads"],
            prefetch_batches=cfg.get("prefetch_batches"),
            pad_last=bool(cfg["use_compile"] and cfg["batch_size"] > 1),
            optimize_processing=True, pipeline_factory=factory,
        )
        try:
            dl.start()
            pipe = dl.pipeline_for(device)

            c0 = time.perf_counter()
            # Compiled: trace every group. Eager: one batch, so CUDA context, cuDNN and allocator
            # start-up are not charged to the render.
            _warm_shapes(dl, ds, pipe, device, cfg["batch_size"],
                         first_only=not cfg["use_compile"])
            res["compile_s"] = time.perf_counter() - c0

            # Writer threads overlap compression with the next forward. The semaphore bounds the
            # queue: each staged frame is a full-resolution uint8 host array.
            import threading
            from concurrent.futures import ThreadPoolExecutor
            n_writers = int(cfg.get("writer_threads", 3)) if out_dir else 0
            pool = ThreadPoolExecutor(max_workers=n_writers) if n_writers else None
            slots = threading.Semaphore(max(1, n_writers) * 4) if pool else None
            fmt = cfg.get("output_format", "png")

            def _submit(path, img):
                slots.acquire()
                def _job():
                    try:
                        _encode_one(path, img)
                    finally:
                        slots.release()
                return pool.submit(_job)

            pending = []

            def _fn(batch, p, dev):
                with torch.no_grad():
                    out = p._forward(batch.images, batch.metadata)
                n = len(batch.sample_ids) - int(getattr(batch, "n_padded", 0))
                if on_batch is not None:
                    on_batch(batch, out)
                elif writer is not None:
                    writer(batch, out, out_dir)
                elif out_dir:
                    for path, img in _stage_batch(batch, out, out_dir, fmt):
                        pending.append(_submit(path, img))
                return max(0, n)

            need_out = bool(on_batch or writer or out_dir)
            if ready_q is not None:
                ready_q.put(cfg.get("worker_id", -1))
            if go_ev is not None:
                go_ev.wait(timeout=600)
            res["t_start"] = time.time()
            counts = dl.map(_fn if need_out else None, num_streams=1,
                            collect=True)
            write_errs = []
            if pool is not None:
                # Rendering ends when the last file is written. A failed write is recorded; the
                # others still count.
                try:
                    for f in pending:
                        try:
                            f.result()
                        except Exception as e:                 # noqa: BLE001
                            write_errs.append(f"write: {type(e).__name__}: {e}")
                finally:
                    pool.shutdown(wait=True)
            res["t_end"] = time.time()
            res["n_ok"] = max(0, sum(int(c) for c in counts if isinstance(c, int))
                              - len(write_errs))
            errs = list(getattr(dl, "errors", [])) + write_errs
            res["n_err"] = len(errs)
            res["errors"] = errs[:5]
            st = dict(getattr(dl, "stats", {}) or {})
            res["stats"] = {k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in st.items()}
        finally:
            dl.shutdown()
    except Exception as e:                                     # noqa: BLE001
        import traceback
        res["errors"] = [f"{type(e).__name__}: {e}",
                         traceback.format_exc()[-800:]]
        res["n_err"] = res.get("n_err", 0) + 1
    finally:
        try:
            out_q.put(res)
        except Exception:
            pass


def _warm_shapes(dl, ds, pipe, device, batch_size, first_only: bool = False) -> None:
    """Trace every batch group this worker will see, before the render clock starts.

    Keyed on the batch group (shape + camera + CFA + orientation), not shape alone, since
    profile_lut also guards on whether the camera carries a LUT. Each forward gets a fresh copy of
    the metadata: the forward changes it in place, and guards built on a changed copy fail on the
    next batch.
    """
    import copy
    import torch
    seen = set()
    # First batch of each group only; iterating the whole loader would decode the shard again.
    for batch in dl.first_batch_per_group():
        grp = getattr(batch, "group", None)
        key = (tuple(batch.images.shape), repr(getattr(grp, "key", grp)))
        if key in seen:
            continue
        seen.add(key)
        try:
            pristine = copy.deepcopy(batch.metadata)
            for _ in range(1 if first_only else 2):
                meta = copy.deepcopy(pristine)
                with torch.no_grad():
                    pipe._run_metadata_preprocessing(meta, batch.images.shape, 1)
                    pipe._forward(batch.images, meta)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
        except Exception:
            pass
        if first_only:
            break


def _stage_batch(batch, out, out_dir, fmt: str):
    """Quantize to uint8 on the device and copy to host; returns ``[(path, HxWxC array)]``."""
    import torch
    os.makedirs(out_dir, exist_ok=True)
    arr = out.detach()
    if arr.dim() == 3:
        arr = arr.unsqueeze(0)
    arr = arr.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1)
    arr = arr.cpu().numpy()
    n_real = arr.shape[0] - int(getattr(batch, "n_padded", 0))
    jobs = []
    for i in range(max(0, n_real)):
        name = (batch.sample_ids[i] if i < len(batch.sample_ids)
                else f"img_{batch.batch_index}_{i}")
        stem = os.path.splitext(os.path.basename(str(name)))[0]
        jobs.append((os.path.join(out_dir, f"{stem}.{fmt}"), arr[i]))
    return jobs


def _encode_one(path, img) -> None:
    """Compress and write one frame. Runs on a writer thread; zlib drops the GIL."""
    try:
        import imageio.v3 as iio
        iio.imwrite(path, img)
    except Exception:
        import numpy as np
        from PIL import Image
        Image.fromarray(np.ascontiguousarray(img)).save(path)


class ISPRenderer:
    """Render many raw files with process-level forward concurrency.

    Args:
        paths: raw file paths, or a directory (see `from_directory`).
        devices: devices to spread workers over, e.g. `("cuda:0", "cuda:1")`. "auto" is every
            visible CUDA device, else MPS, else CPU.
        num_workers: forward processes to spawn. None plans from `plan_render_workers`: 1 per device
            eager, 3 per device compiled, or 2/3 of the cores on CPU.
        batch_size: images per forward. 1 suits a mixed-resolution corpus; raise it for a uniform
            one to amortize per-batch Python cost.
        modules: pipeline module names. None uses `StandardPipeline.MODULES`.
        pipeline_spec: `"pkg.mod:factory"` or a top-level function `factory(device) -> Pipeline`,
            for a custom pipeline. Overrides `modules`, `output_space`, `mode` and `demosaic`.
        on_batch_spec: `"pkg.mod:fn"` or a top-level function `fn(batch, output)`, run in the
            worker once per batch, so results need not be sent back to the parent.
        output_space, mode, demosaic: passed to the default pipeline (``demosaic="bilinear"`` is the
            DNG SDK's interpolation).
        output_dir: if set and no callback is given, writes one image per input.
        output_format: extension for the default sink. PNG is the slowest to write, JPEG and TIFF
            much faster; with PNG the writer is usually the bottleneck.
        compile: `torch.compile` the pipeline and pre-trace every shape a worker will see. Fusing
            the pointwise stages cuts memory traffic. Off by default: tracing takes minutes per
            shape, so it pays off only on large or single-camera runs. Keep `batch_size=1` (see
            the warning in `run`).
        compile_scope: which modules `compile` compiles (see `_apply_compile_scope`). None:
            "pointwise" on CPU, "pointwise,demosaic" on GPUs ("pointwise" with `optimize_runtime`
            off).
        optimize_runtime: runtime tuning from `modisp.runtime` (allocator, pinning, shard balance,
            compile scope). It never changes the output. None follows
            `modisp.options.optimize_runtime`; False gives the plain path everywhere.
        cpu_allocator, pin_workers, balance_shards: override what `optimize_runtime` chose. See
            `_allocator_env`, `_plan_cpu_blocks` and `_shard_by_shape`.

    The callables must cross a `spawn` boundary, so they are import strings or top-level functions
    (pickled by reference); lambdas and local functions are rejected.
    """

    def __init__(
        self,
        paths: Sequence[str],
        *,
        devices: Union[str, Sequence[str]] = "auto",
        num_workers: Optional[int] = None,
        batch_size: int = 1,
        modules: Optional[Sequence[str]] = None,
        pipeline_spec: Union[None, str, Callable] = None,
        on_batch_spec: Union[None, str, Callable] = None,
        output_space: Optional[str] = None,
        mode: Optional[str] = None,
        demosaic: Optional[str] = None,
        writer_spec: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_format: str = "png",
        writer_threads: int = 3,
        compile: bool = False,
        compile_scope: Optional[str] = None,
        cpu_count: Optional[int] = None,
        ingest_workers: Optional[int] = None,
        torch_threads: Optional[int] = None,
        decode_workers: Optional[int] = None,
        optimize_runtime: Optional[bool] = None,
        cpu_allocator: Optional[str] = None,
        pin_workers: Optional[bool] = None,
        balance_shards: Optional[bool] = None,
        prefetch_threads: int = 2,
        prefetch_batches: Optional[int] = None,
        shard_by_shape: bool = True,
        env: Optional[Dict[str, str]] = None,
        verbose: bool = True,
    ) -> None:
        self.paths = [str(p) for p in paths]
        self.devices = resolve_devices(devices)
        self.batch_size = max(1, int(batch_size))
        self.modules = list(modules) if modules else None
        self.pipeline_spec = _check_spawnable(pipeline_spec, "pipeline")
        self.on_batch_spec = _check_spawnable(on_batch_spec, "on_batch")
        self.pipeline_options = {k: v for k, v in (("output_space", output_space), ("mode", mode),
                                                              ("demosaic", demosaic))
                                 if v is not None}
        self.writer_spec = writer_spec
        self.output_dir = output_dir
        self.output_format = output_format
        self.writer_threads = int(writer_threads)
        self.compile = bool(compile)
        self.cpu_count = int(cpu_count or os.cpu_count() or 8)
        self.ingest_workers = ingest_workers
        self.torch_threads = torch_threads
        self.decode_workers = decode_workers
        from ..runtime import optimize_runtime as _runtime_default
        self.optimize_runtime = bool(_runtime_default() if optimize_runtime is None else optimize_runtime)
        on_cpu = all(str(d).startswith("cpu") for d in self.devices)
        auto = self.optimize_runtime
        # Compiling demosaic helps on GPU and hurts on CPU.
        self.compile_scope = compile_scope or ("pointwise,demosaic" if auto and not on_cpu else "pointwise")
        self._allocator_explicit = cpu_allocator is not None
        self.cpu_allocator = cpu_allocator if cpu_allocator is not None else ("tcmalloc" if auto and on_cpu else None)
        self.pin_workers = bool(pin_workers if pin_workers is not None else auto and on_cpu)
        self.balance_shards = bool(balance_shards if balance_shards is not None else auto)
        self.prefetch_threads = int(prefetch_threads)
        self.prefetch_batches = prefetch_batches
        self.shard_by_shape = bool(shard_by_shape)
        self.env = dict(env or {})
        self.verbose = bool(verbose)
        self.workers = plan_render_workers(self.devices, len(self.paths),
                                           num_workers=num_workers,
                                           cpu_count=self.cpu_count,
                                           compiled=self.compile)

    @classmethod
    def from_directory(cls, root: str, *, recursive: bool = True,
                       limit: Optional[int] = None, **kw) -> "ISPRenderer":
        from .scan import find_dngs
        paths = [str(p) for p in find_dngs(root, recursive=recursive)]
        paths.sort()
        if limit:
            paths = paths[:int(limit)]
        if not paths:
            raise FileNotFoundError(f"no raw files under {root}")
        return cls(paths, **kw)

    def run(self) -> RenderReport:
        """Render every path; blocks until all workers finish."""
        import multiprocessing as mp

        n_workers = max(1, min(self.workers, len(self.paths)))
        shards = (_shard_by_shape(self.paths, n_workers,
                                  keep_groups_whole=self.compile,
                                  balance=self.balance_shards)
                  if self.shard_by_shape
                  else _shard_round_robin(self.paths, n_workers))
        n_workers = len(shards)

        # CPU budget per forward worker; ingest pools also run decode threads.
        cpu_budget = max(2, self.cpu_count // n_workers)
        if self.ingest_workers is not None:
            iw = int(self.ingest_workers)
        elif all(str(d).startswith("cpu") for d in self.devices):
            # One ingest helper keeps a batch ready; more would take CPU from the forward.
            iw = 1
        else:
            iw = max(1, min(6, cpu_budget // 3))
        torch_threads = 1 if all(str(d).startswith("cpu") for d in self.devices) \
            else max(1, min(4, cpu_budget // 2))
        if self.torch_threads:
            torch_threads = int(self.torch_threads)

        if self.verbose:
            print(f"[render] {len(self.paths)} images | {n_workers} workers "
                  f"| devices={','.join(self.devices)} | batch={self.batch_size} "
                  f"| ingest={iw}/worker | compile={self.compile} "
                  f"| optimize_runtime={self.optimize_runtime}", flush=True)
        if self.compile and self.batch_size > 1:
            warn("render_many", "batch_size > 1 with compile recompiles per batch "
                 "(metadata-valued Dynamo guards)", "batch_size=1 is faster with compile.",
                 category=PerformanceHint)

        blocks: List[List[int]] = []
        if self.pin_workers:
            if all(str(d).startswith("cpu") for d in self.devices):
                blocks = _plan_cpu_blocks(n_workers)
                if self.verbose:
                    print(f"[render] pinning {n_workers} workers to CPU blocks of "
                          f"{sorted({len(b) for b in blocks})} logical CPUs", flush=True)
            elif self.verbose:
                print("[render] pin_workers ignored: not a CPU-only run", flush=True)

        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        ready_q = ctx.Queue()
        go_ev = ctx.Event()
        # Spawned workers inherit os.environ at exec, and LD_PRELOAD must be set before that. Set
        # it and the runtime switch only for the spawn window, then restore.
        from ..runtime import _ENV as RUNTIME_ENV
        spawn_env = _allocator_env(self.cpu_allocator, self.devices, self.verbose,
                                   explicit=self._allocator_explicit)
        from ..runtime.options import overlay_environ
        spawn_env.update(overlay_environ())
        spawn_env[RUNTIME_ENV] = "1" if self.optimize_runtime else "0"
        if blocks and "OMP_WAIT_POLICY" not in os.environ:
            # Spinning OpenMP threads steal the cores shared with the ingest processes, so default to
            # passive waiting. A caller's OMP_WAIT_POLICY wins.
            spawn_env["OMP_WAIT_POLICY"] = "PASSIVE"
        saved_env = {k: os.environ.get(k) for k in spawn_env}
        os.environ.update(spawn_env)
        procs = []
        t0 = time.perf_counter()
        for i, shard in enumerate(shards):
            cfg = {
                "worker_id": i,
                "paths": shard,
                # Under compile each distinct batch shape needs its own slot, and a group whose size
                # is not a multiple of batch_size ends in a short batch (a second shape). pad_last
                # removes that; the x2 is a margin.
                "n_shapes": ((_count_shapes(shard) * (2 if self.batch_size > 1 else 1))
                             if self.compile else None),
                "device": self.devices[i % len(self.devices)],
                "batch_size": self.batch_size,
                "modules": self.modules,
                "pipeline_spec": self.pipeline_spec,
                "on_batch_spec": self.on_batch_spec,
                "writer_spec": self.writer_spec,
                "output_dir": self.output_dir,
                "output_format": self.output_format,
                "writer_threads": self.writer_threads,
                "use_compile": self.compile,
                "compile_scope": self.compile_scope,
                "pipeline_options": self.pipeline_options,
                "decode_workers": self.decode_workers,
                "cpus": (blocks[i] if blocks else None),
                "ingest_workers": iw,
                "cpu_budget": cpu_budget,
                "torch_threads": torch_threads,
                "prefetch_threads": self.prefetch_threads,
                "prefetch_batches": self.prefetch_batches,
                "env": self.env,
            }
            # Non-daemonic: daemonic processes cannot start children, and each worker has an
            # ingest pool.
            p = ctx.Process(target=_worker_main,
                            args=(cfg, out_q, ready_q, go_ev), daemon=False)
            p.start()
            procs.append(p)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

        # Start barrier: release all workers together once their pipelines are built and ingest
        # pools warm.
        n_ready = 0
        deadline = time.time() + 1800
        while n_ready < len(procs) and time.time() < deadline:
            try:
                ready_q.get(timeout=5)
                n_ready += 1
            except Exception:
                # A worker that dies during setup never signals; stop waiting once ready + dead
                # covers everyone.
                dead = sum(1 for p in procs if not p.is_alive())
                if n_ready + dead >= len(procs):
                    break
        startup_s = time.perf_counter() - t0
        go_ev.set()
        if self.verbose:
            print(f"[render] {n_ready}/{len(procs)} workers ready in "
                  f"{startup_s:.1f}s; starting", flush=True)

        # A worker killed by the OS (OOM, SIGKILL, segfault) never posts a result; poll with a
        # timeout and count a worker that exited without one as failed.
        import queue as _queue
        results = []
        got = set()
        gone_at: Dict[int, float] = {}
        while len(got) < len(procs):
            try:
                r = out_q.get(timeout=2)
                results.append(r)
                got.add(r.get("worker", -1))
                continue
            except _queue.Empty:
                pass
            except Exception as e:                             # noqa: BLE001
                results.append({"n_ok": 0, "n_err": 1,
                                "errors": [f"queue: {type(e).__name__}: {e}"],
                                "t_start": 0.0, "t_end": 0.0, "compile_s": 0.0})
                got.add(-1 - len(results))
                continue
            now = time.time()
            for i, p in enumerate(procs):
                if i in got or p.is_alive():
                    continue
                # A grace period lets a result already in flight arrive.
                if now - gone_at.setdefault(i, now) >= 5:
                    results.append({
                        "n_ok": 0, "n_err": 1, "worker": i,
                        "errors": [f"worker {i} died without reporting "
                                   f"(exit code {p.exitcode}); its shard failed"],
                        "t_start": 0.0, "t_end": 0.0, "compile_s": 0.0})
                    got.add(i)
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
        wall = time.perf_counter() - t0

        return self._report(results, wall, n_workers, startup_s,
                            torch_threads=torch_threads, ingest_workers=iw)

    def _report(self, results, wall, n_workers, startup_s=None,
                torch_threads=0, ingest_workers=0) -> RenderReport:
        """Fold worker results into one report.

        `render_s` is `max(end) - min(start)` over the workers, the window in which any worker was
        rendering; it excludes process startup and the compile pass.
        """
        stamps = [(r["t_start"], r["t_end"]) for r in results
                  if r.get("t_start") and r.get("t_end")]
        render_s = (max(e for _, e in stamps) - min(s for s, _ in stamps)
                    if stamps else 0.0)
        n_ok = sum(int(r.get("n_ok", 0)) for r in results)
        errors: List[str] = []
        for r in results:
            errors.extend(r.get("errors") or [])
        rep = RenderReport(
            n_images=len(self.paths), n_ok=n_ok,
            n_failed=max(0, len(self.paths) - n_ok),
            wall_s=wall, render_s=render_s,
            startup_s=(float(startup_s) if startup_s is not None
                       else max(0.0, wall - render_s)),
            compile_s=max((float(r.get("compile_s", 0.0)) for r in results),
                          default=0.0),
            workers=n_workers, devices=self.devices,
            torch_threads=int(torch_threads), ingest_workers=int(ingest_workers),
            errors=errors[:10], per_worker=results,
            allocator=",".join(sorted({str(r.get("allocator", "?")) for r in results})) or "system",
        )
        if self.verbose:
            print(f"[render] {rep}", flush=True)
            for e in rep.errors[:3]:
                print(f"[render]   ! {e}", flush=True)
        return rep


def _check_spawnable(fn, what: str):
    """A callable has to be pickled by reference to reach a spawned worker."""
    if fn is None or isinstance(fn, str):
        return fn
    name = getattr(fn, "__qualname__", "")
    if not callable(fn) or "<" in name or not getattr(fn, "__module__", None):
        raise ValueError(f"{what}= must be a 'module:function' string or a function defined at the top "
                         f"level of a module, got {fn!r}; workers start with spawn and import it by name.")
    return fn


def render_many(paths_or_dir, *,
                out_dir: Optional[str] = None,
                format: str = "jpg",
                pipeline: Union[None, str, Callable] = None,
                on_batch: Union[None, str, Callable] = None,
                devices: Union[str, Sequence[str]] = "auto",
                num_workers: Optional[int] = None,
                batch_size: int = 1,
                compile: bool = False,
                limit: Optional[int] = None,
                output_space: Optional[str] = None,
                mode: Optional[str] = None,
                demosaic: Optional[str] = None,
                **options) -> RenderReport:
    """Render many raw files over worker processes and devices.

        report = render_many("/data/raws", out_dir="/data/jpg")        # a directory, recursively
        report = render_many(paths, out_dir="out", format="png")       # a list of paths
        report = render_many(paths, devices=("cuda:0", "cuda:1"), compile=True)

    `paths_or_dir` is a directory (searched recursively for DNGs) or a list of paths; `limit` keeps
    the first `n` files. With `out_dir` one `format` image per input is written; without it the
    output goes to `on_batch` or is discarded.

    `pipeline` is `factory(device) -> Pipeline`, and `on_batch` is `fn(batch, output)` run in the
    worker once per batch. Both are a top-level function or a `"module:function"` string, because
    workers start with spawn and import them by name. Without `pipeline` the standard pipeline is
    used, with `output_space`, `mode` and `demosaic` set as given. `num_workers=None` plans one worker per
    device (three when compiled), or two thirds of the cores on CPU. Other keyword arguments are
    those of `ISPRenderer` (for example `modules`, `writer_threads`, `verbose`).

    Returns a `RenderReport`: `images_per_second` is throughput over the render window,
    `images_per_second_wall` includes startup and compile. Call it under
    `if __name__ == "__main__":`.
    """
    kw = dict(devices=devices, num_workers=num_workers, batch_size=batch_size, compile=compile,
              pipeline_spec=pipeline, on_batch_spec=on_batch, output_dir=out_dir, output_format=format,
              output_space=output_space, mode=mode, demosaic=demosaic, **options)
    if isinstance(paths_or_dir, (str, os.PathLike)) and os.path.isdir(paths_or_dir):
        return ISPRenderer.from_directory(str(paths_or_dir), limit=limit, **kw).run()
    if isinstance(paths_or_dir, (str, os.PathLike)):
        paths_or_dir = [paths_or_dir]
    paths = [str(p) for p in paths_or_dir]
    if limit:
        paths = paths[:int(limit)]
    return ISPRenderer(paths, **kw).run()
