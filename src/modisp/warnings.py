"""Warning classes and the warning helpers of MOD-ISP (``modisp.warnings``).

Every library warning goes through ``warn`` or ``warn_once``, worded as: stage (or component)
name, what happened, what the user can do.

    modisp.warnings.warn("tone_map", "got a 3-channel exposure curve", "pass a (N, 2) curve.")
    # UserWarning: tone_map: got a 3-channel exposure curve. pass a (N, 2) curve.

Silence one kind with ``warnings.filterwarnings("ignore", category=modisp.StageCompatibilityWarning)``,
or every MOD-ISP warning with ``category=modisp.ModispWarning``.
"""
import os
import sys
import threading
import warnings as _std
from typing import Optional, Type

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
# Frames of torch.nn module calls and torch._dynamo wrappers sit between the user and the library.
_TORCH_DIRS = tuple(os.sep + os.path.join("torch", d) + os.sep for d in ("nn", "_dynamo"))


class ModispWarning(UserWarning):
    """Base class of every warning MOD-ISP issues."""


class StageCompatibilityWarning(ModispWarning):
    """A pipeline edit put two stages together whose ``out_space`` / ``in_space`` tags differ.

    Only a warning, since a learned stage may bridge two spaces. Untagged stages are not checked.
    """


class PerformanceHint(ModispWarning):
    """A call would run faster another way (e.g. a long list of paths: ``modisp.data.render_many``).
    Never changes the output; MOD-ISP does not start processes on its own."""


class CropPlanningWarning(ModispWarning):
    """A crop was planned around something the library could only estimate or had to leave out.

    Usually a stage's receptive field was probed on random inputs, not declared, so a data-dependent
    stage may reach further. Declare ``receptive_field`` on the class or with ``pipeline.set_caps``.
    Also raised for a raw crop with no margin, and for tiles planned for a different pipeline.
    """


class CropFallbackWarning(ModispWarning):
    """A crop was rendered by rendering the full image and cutting the crop from it.

    Happens when a stage cannot render a crop on its own, or the pipeline lacks a stage that crop
    rendering needs. The crop is exact but costs a full render.
    """


class FallbackWarning(ModispWarning):
    """A call ran differently than requested: a GPU error moved the render to the CPU, or
    checkpointing was requested but is switched off.

    Inference only. The output is the CPU result, returned on the original device."""


class MetadataWarning(ModispWarning):
    """Metadata was missing, malformed or truncated, and the library used a default or skipped the entry."""


class OpcodeWarning(ModispWarning):
    """A DNG opcode could not be parsed or is not supported, and was skipped."""


_ONCE_LOCK = threading.Lock()
_ONCE = set()


def format_message(source: str, what: str, hint: Optional[str] = None) -> str:
    """Format ``"<source>: <what>. <hint>"``."""
    text = f"{source}: {what.rstrip('. ')}."
    return f"{text} {hint[0].upper()}{hint[1:]}" if hint else text


def _is_library_frame(filename: str) -> bool:
    return filename.startswith(_PACKAGE_DIR) or any(d in filename for d in _TORCH_DIRS)


def _outside_level() -> int:
    """stacklevel that points the warning at the first caller outside modisp."""
    frame, level = sys._getframe(2), 2          # the caller of warn / warn_once
    while frame is not None and _is_library_frame(os.path.abspath(frame.f_code.co_filename)):
        frame, level = frame.f_back, level + 1
    return level if frame is not None else 2


def warn(source: str, what: str, hint: Optional[str] = None,
         category: Type[Warning] = ModispWarning, stacklevel: Optional[int] = None) -> None:
    """Issue a library warning with the standard wording (see the module docstring).

    The warning is reported at the first line outside the modisp package. ``stacklevel`` overrides that:
    it counts from the caller of ``warn`` (1 = the line that called it).
    """
    level = _outside_level() if stacklevel is None else stacklevel + 1
    _std.warn(format_message(source, what, hint), category, stacklevel=level)


def warn_once(key, source: str, what: str, hint: Optional[str] = None,
              category: Type[Warning] = ModispWarning, stacklevel: Optional[int] = None) -> bool:
    """``warn`` once per process for each ``key``. Returns True if it warned."""
    with _ONCE_LOCK:
        if key in _ONCE:
            return False
        _ONCE.add(key)
    level = _outside_level() if stacklevel is None else stacklevel + 1
    _std.warn(format_message(source, what, hint), category, stacklevel=level)
    return True


def reset_once(key=None) -> None:
    """Forget the one-time warnings (all, or one key) so they can fire again. For tests."""
    with _ONCE_LOCK:
        if key is None:
            _ONCE.clear()
        else:
            _ONCE.discard(key)


__all__ = ["ModispWarning", "StageCompatibilityWarning", "PerformanceHint", "CropPlanningWarning",
           "CropFallbackWarning", "FallbackWarning", "MetadataWarning", "OpcodeWarning", "warn", "warn_once", "reset_once",
           "format_message"]
