"""Failure handling of Pipeline.forward: GPU errors fall back to the CPU (inference) or raise (training).

* Inference (no graph recorded): a CUDA or MPS out-of-memory error, or a RuntimeError / NotImplementedError
  saying an operation is unsupported on the device, reruns the call on the CPU. It warns
  (``FallbackWarning``) and returns the outputs on the device the call started on. There is no tiling or
  cropping fallback.
* Training (graph recorded): never a fallback. Out of memory raises ``ModispMemoryError`` (with the options
  that help: ``checkpoint=True``, smaller crops, a smaller batch); another GPU error raises ``ModispDeviceError``.

``MODISP_OPTIMIZE_RUNTIME=0`` does not change this behaviour.
"""
import gc
import threading
from collections import OrderedDict
from typing import Any, Iterator, Optional

import torch

from ..errors import ModispDeviceError, ModispMemoryError
from ..warnings import FallbackWarning, warn_once

GPU_TYPES = ('cuda', 'mps')

_DEVICE_ERROR_MARKERS = (
    'not implemented for', 'not currently implemented', 'is not implemented', 'not supported', 'unsupported',
    'cuda error', 'cudnn', 'cublas', 'no kernel image', 'device-side assert', 'mps backend', 'mps framework',
    'not compiled with', 'cuda driver', 'driver version',
)

_state = threading.local()


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_oom(exc: BaseException) -> bool:
    """Out of memory: torch.OutOfMemoryError (CUDA), a MemoryError, or MPS's RuntimeError that says so."""
    for e in _chain(exc):
        if isinstance(e, (torch.OutOfMemoryError, MemoryError)):
            return True
        if isinstance(e, RuntimeError) and 'out of memory' in str(e).lower():
            return True
    return False


def is_device_error(exc: BaseException) -> bool:
    """A non-memory failure of the device: an unsupported operation, a driver or kernel error."""
    for e in _chain(exc):
        if isinstance(e, (RuntimeError, NotImplementedError)) and not isinstance(e, MemoryError):
            msg = str(e).lower()
            if any(m in msg for m in _DEVICE_ERROR_MARKERS):
                return True
    return False


def failed_stage(exc: BaseException) -> Optional[str]:
    for e in _chain(exc):
        name = getattr(e, '_modisp_stage', None)
        if name:
            return name
    return None


def mark_stage(exc: BaseException, name: str) -> None:
    """Remember which stage raised ``exc`` (the innermost one wins)."""
    if getattr(exc, '_modisp_stage', None) is None:
        try:
            exc._modisp_stage = name
        except Exception:
            pass


def outermost() -> bool:
    return getattr(_state, 'depth', 0) == 0


class Guard:
    """Marks the outermost Pipeline.forward of this thread, so a nested pipeline does not handle errors itself."""

    def __enter__(self):
        _state.depth = getattr(_state, 'depth', 0) + 1

    def __exit__(self, *exc):
        _state.depth -= 1


def to_device(obj: Any, device: torch.device) -> Any:
    """Move tensors (and Metadata, lists, tuples, dicts of them) to ``device``; anything else is returned as is."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if hasattr(obj, 'tensors') and hasattr(obj, 'to') and not isinstance(obj, dict):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    if isinstance(obj, OrderedDict):
        out = obj.__class__()
        for k, v in obj.items():
            OrderedDict.__setitem__(out, k, to_device(v, device))
        if getattr(obj, 'output', None) is not None:      # StageOutputs.output is an attribute, not an item
            out.output = to_device(obj.output, device)
        return out
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


def free_gpu_memory(device: torch.device) -> None:
    gc.collect()
    try:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        elif device.type == 'mps':
            torch.mps.empty_cache()
    except Exception:
        pass


def memory_error(device: torch.device, stage: Optional[str], cause: BaseException) -> ModispMemoryError:
    where = f"stage '{stage}' on {device}" if stage else f"the render on {device}"
    return ModispMemoryError(
        f"Pipeline: {where} ran out of memory while recording gradients ({_short(cause)}). Training does not "
        "fall back to the CPU or to tiles. Use Pipeline(checkpoint=True) to store only each stage's input, "
        "render smaller crops (crop=...), or use a smaller batch.")


def device_error(device: torch.device, stage: Optional[str], cause: BaseException) -> ModispDeviceError:
    where = f"stage '{stage}' on {device}" if stage else f"the render on {device}"
    return ModispDeviceError(
        f"Pipeline: {where} failed while recording gradients ({_short(cause)}). Training does not move to the "
        "CPU. Build the pipeline on the CPU, or replace the stage with one the device supports.")


def warn_fallback(device: torch.device, stage: Optional[str], cause: BaseException, oom: bool) -> None:
    kind = 'out of memory' if oom else 'unsupported or failed operation'
    warn_once(('fallback', device.type, kind, stage), stage or 'Pipeline',
              f"{device.type.upper()} {kind} ({_short(cause)}); the run moved to the CPU and the output is the "
              f"CPU result, returned on {device}",
              "use a smaller input or a device that supports this stage to stay on the GPU, or silence this with "
              "warnings.filterwarnings('ignore', category=modisp.FallbackWarning).",
              FallbackWarning)


def _short(exc: BaseException, limit: int = 160) -> str:
    text = ' '.join(str(exc).split())
    return text if len(text) <= limit else text[:limit - 3] + '...'
