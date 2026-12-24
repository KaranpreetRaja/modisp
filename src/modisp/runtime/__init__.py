"""Runtime optimizations: they change how the work is scheduled, never what is computed.

Also home of the gradient rule, graph_needed: a call records an autograd graph only when
something can receive a gradient, and otherwise takes the inference paths below.

With the optimizations on (the default):

* CPU inference runs in row strips of STRIP_PIXELS pixels. Autograd, compiled code and GPUs run
  whole images.
* On macOS the strips run on worker threads (see STRIP_WORKERS).
* A list of 3 or more paths decodes ahead on a background thread.
* Extracted metadata is cached in memory.
* On Linux, glibc keeps freed memory in the process (see tune_malloc).
* ISPRenderer pins workers to cores and can fuse compiled stages.

None of this changes a result. To switch it off:

    modisp.options.optimize_runtime = False     # this process and those it starts
    with modisp.options(optimize_runtime=False):    # for one block
        ...
    MODISP_OPTIMIZE_RUNTIME=0 python train.py   # the same, from the environment
    render_many(paths, optimize_runtime=False)  # one render
    python -m modisp.data DIR --no-optimize-runtime
"""

from __future__ import annotations

import contextvars
import ctypes
import os
import sys
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

_ENV = "MODISP_OPTIMIZE_RUNTIME"


def env(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read ``MODISP_<name>``."""
    from .options import overlay_text
    found, val = overlay_text("MODISP_" + name)
    if not found:
        val = os.environ.get("MODISP_" + name)
    return default if val is None else val


def optimize_runtime() -> bool:
    """Whether the runtime optimizations are on (``modisp.options.optimize_runtime``)."""
    return env("OPTIMIZE_RUNTIME", "1").strip().lower() not in ("0", "false", "no", "off")


# Pixels a strip holds, across the batch.
STRIP_PIXELS = 256 * 1024

# Strips run on worker threads (one torch thread each) or one after another on the caller.
# macOS OpenMP pays a wake-up per op, so workers win there; on Linux the caller is as fast and
# uses less memory.
STRIP_WORKERS = sys.platform == 'darwin'

_STRIP_POOL: Optional[Tuple[int, int, Any]] = None     # (pid, workers, executor)


_MALLOC_TUNED_PID = 0


def tune_malloc() -> None:
    """Make glibc keep freed memory in this process (once per process).

    glibc gives every large block fresh pages and takes them back on free, which is every
    full-frame intermediate on CPU. With mmap off and no trimming, freed frames are reused
    instead of being returned to the OS, so the process keeps its peak memory. Does nothing if
    tcmalloc or jemalloc is already the malloc, off Linux/glibc, or on any failure.
    """
    global _MALLOC_TUNED_PID
    if _MALLOC_TUNED_PID == os.getpid() or not sys.platform.startswith('linux') or not optimize_runtime():
        return
    _MALLOC_TUNED_PID = os.getpid()
    try:
        with open('/proc/self/maps') as f:
            maps = f.read()
        if 'tcmalloc' in maps or 'jemalloc' in maps:
            return
        libc = ctypes.CDLL('libc.so.6')
        M_TRIM_THRESHOLD, M_MMAP_MAX = -1, -4
        libc.mallopt(M_MMAP_MAX, 0)
        libc.mallopt(M_TRIM_THRESHOLD, 2 ** 31 - 1)
    except Exception:
        pass


def requires_grad(value: Any) -> bool:
    """Whether a tensor, or any tensor inside a Metadata / dict / list / tuple, requires grad."""
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    flag = getattr(type(value), 'requires_grad', None)
    if isinstance(flag, property):                  # Metadata or LearnableMetadata
        return bool(value.requires_grad)
    tensors = getattr(value, 'tensors', None)      # Metadata
    if isinstance(tensors, dict):
        value = tensors
    if isinstance(value, dict):
        return any(requires_grad(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(requires_grad(v) for v in value)
    return False


def graph_needed(x: Any = None, meta: Any = None, stages: Any = ()) -> bool:
    """Whether an autograd graph has to be recorded (the gradient rule of MOD-ISP).

    True iff grad mode is on and something can receive a gradient: ``x`` or a metadata tensor in
    ``meta`` requires grad (a LearnableMetadata's parameters included), or a parameter or a
    ``set_metadata`` tensor of one of ``stages`` (a module or iterable of modules) does. Paths and
    plain tensors through the standard stages have no trainable parameters and need no graph. They
    take the inference paths even with grad on.

    Fast paths that drop the graph ask this, not ``torch.is_grad_enabled()``. ``Pipeline.forward``
    asks once per call and, when False, runs under ``torch.no_grad()``; its ``grad`` argument
    overrides the answer.
    """
    if not torch.is_grad_enabled():
        return False
    if requires_grad(x) or requires_grad(meta):
        return True
    if isinstance(stages, torch.nn.Module):
        stages = (stages,)
    stages = [stage for stage in stages if isinstance(stage, torch.nn.Module)]
    if any(p.requires_grad for stage in stages for p in stage.parameters()):
        return True
    # Tensors given through set_metadata on the pipeline or on a stage.
    return any(requires_grad(getattr(m, '_metadata_overrides', None)) for stage in stages for m in stage.modules())


def use_strips(x: torch.Tensor, meta: Any = None, stages: Any = ()) -> bool:
    """Whether to process x in row strips: eager CPU, no graph needed, optimizations on.

    Strips run under no_grad, so pass the ``meta`` and ``stages`` whose gradients they would cut.
    """
    return (x.device.type == 'cpu' and not graph_needed(x, meta, stages)
            and not torch.compiler.is_compiling() and optimize_runtime())


def _strip_pool(workers: int):
    """Worker threads for strips (one torch thread each), or None to run on the caller.

    Keyed by pid: the pool does not survive a fork, so a DataLoader worker builds its own.
    """
    global _STRIP_POOL
    if workers <= 1 or not STRIP_WORKERS or not optimize_runtime():
        return None
    pid = os.getpid()
    if _STRIP_POOL is None or _STRIP_POOL[:2] != (pid, workers):
        from concurrent.futures import ThreadPoolExecutor
        _STRIP_POOL = (pid, workers, ThreadPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)))
    return _STRIP_POOL[2]


def bind_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """fn wrapped to run in a copy of the current context, so a pool thread sees the caller's ``with`` options."""
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.copy().run(fn, *args, **kwargs)


def for_each_strip(fn: Callable[[Any], None], items: Sequence[Any]) -> None:
    """Call fn on each item, on the strip workers when there are any."""
    pool = _strip_pool(torch.get_num_threads())

    def call(item):
        with torch.no_grad():
            fn(item)

    if pool is None:
        for item in items:
            call(item)
    else:
        # Strip threads start with an empty context; hand them the caller's options.
        ctx = contextvars.copy_context()
        list(pool.map(lambda item: ctx.copy().run(call, item), items))


def strip_spans(length: int, size: int) -> List[Tuple[int, int]]:
    """(start, stop) pairs covering range(length) in steps of size."""
    return [(s, min(s + size, length)) for s in range(0, length, size)]


from . import status  # noqa: E402,F401  (modisp.runtime.status after import modisp)
from .options import options  # noqa: E402,F401
