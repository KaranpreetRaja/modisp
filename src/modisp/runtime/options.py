"""Runtime switches of MOD-ISP: one object, ``modisp.options``.

    modisp.options.optimize_runtime = False                  # attribute
    with modisp.options(optimize_runtime=False, metadata_cache_dir="cache"):
        ...                                                  # the old values come back afterwards
    modisp.options.status()                                  # the values, where they came from, what is active

The values live in the environment (``MODISP_OPTIMIZE_RUNTIME``, ``MODISP_METADATA_CACHE_DIR``), which gives
them their initial values and carries a change to DataLoader and renderer workers started afterwards.
A ``with`` block is scoped to the current thread (a context variable read before the environment) and is
handed to the workers that ``RawLoader`` and ``render_many`` start inside it. For your own DataLoader or other
processes, assign the option (``modisp.options.metadata_cache_dir = ...``).
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
from typing import Any, Dict, Iterator, Optional


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off")
    return bool(value)


# name -> (environment variable, default, text -> value, value -> text)
_SWITCHES = {
    "optimize_runtime": ("MODISP_OPTIMIZE_RUNTIME", True, _parse_bool,
                         lambda v: "1" if _parse_bool(v) else "0"),
    "metadata_cache_dir": ("MODISP_METADATA_CACHE_DIR", None, lambda s: s or None,
                           lambda v: None if v is None else os.fspath(v)),
}


# Values set by the ``with`` blocks of this thread/context: name -> text (None = unset). Read before os.environ.
_OVERLAY: "contextvars.ContextVar[Dict[str, Optional[str]]]" = contextvars.ContextVar("modisp_options", default={})
# The open ``with`` blocks of this context, oldest first: (id, values). The overlay is rebuilt from them, so
# blocks may close in any order.
_ENTRIES: "contextvars.ContextVar[tuple]" = contextvars.ContextVar("modisp_option_blocks", default=())
_SPAWN_LOCK = threading.Lock()


def _set_entries(entries: tuple) -> None:
    _ENTRIES.set(entries)
    over: Dict[str, Optional[str]] = {}
    for _id, values in entries:
        over.update(values)
    _OVERLAY.set(over)


def overlay_text(var: str) -> "tuple[bool, Optional[str]]":
    """(True, text) when a ``with`` block of this context sets the environment variable ``var``."""
    for name, (v, *_rest) in _SWITCHES.items():
        if v == var and name in _OVERLAY.get():
            return True, _OVERLAY.get()[name]
    return False, None


def overlay_environ() -> Dict[str, str]:
    """Environment variables for the options set by ``with`` blocks of this context (unset ones are left out)."""
    return {_SWITCHES[n][0]: t for n, t in _OVERLAY.get().items() if t is not None}


@contextlib.contextmanager
def spawn_environ() -> Iterator[None]:
    """Put this context's ``with`` options into os.environ while worker processes start, then restore it."""
    over = _OVERLAY.get()
    if not over:
        yield
        return
    with _SPAWN_LOCK:
        saved = {_SWITCHES[n][0]: os.environ.get(_SWITCHES[n][0]) for n in over}
        for n, t in over.items():
            _write(n, t)
        try:
            yield
        finally:
            for n in over:
                var = _SWITCHES[n][0]
                _write(n, saved[var])


def _write(name: str, text: Optional[str]) -> None:
    var = _SWITCHES[name][0]
    if text is None:
        os.environ.pop(var, None)
    else:
        os.environ[var] = text


def _unknown(names) -> AttributeError:
    return AttributeError(f"modisp.options has no option {names}; the options are {sorted(_SWITCHES)}")


class _Restore:
    """What ``options(...)`` returns: leaving the ``with`` block puts the old values back."""

    def __init__(self, new: Dict[str, Optional[str]]):
        self._new = new
        self._ids: list = []
        self._entered = False

    def __enter__(self):
        self._entered = True
        ident = object()
        self._ids.append(ident)
        _set_entries(_ENTRIES.get() + ((ident, self._new),))
        return options

    def __del__(self):
        # A bare ``options(...)`` call used to set the values process-wide; it now only works in a ``with``.
        if not self._entered and self._new:
            from ..warnings import warn
            warn("modisp.options", "options(...) outside a with block has no effect",
                 hint="use `with modisp.options(...):`, or modisp.options.<name> = value for the whole process")

    def __exit__(self, *exc) -> None:
        ident = self._ids.pop()
        _set_entries(tuple(e for e in _ENTRIES.get() if e[0] is not ident))


class Options:
    """The runtime switches. Attributes read and write them; calling the object sets some, for a ``with`` block.

    ``optimize_runtime`` (bool, default True): the scheduling optimizations of docs/07-runtime.md; they never
    change a result. ``metadata_cache_dir`` (path or None): the on-disk metadata cache used by pipelines
    and datasets built afterwards.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name not in _SWITCHES:
            raise _unknown(repr(name))
        var, default, parse, _ = _SWITCHES[name]
        found, text = overlay_text(var)
        if not found:
            text = os.environ.get(var)
        return default if text is None else parse(text)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in _SWITCHES:
            raise _unknown(repr(name))
        text = _SWITCHES[name][3](value)
        _write(name, text)
        if name in _OVERLAY.get():
            entries = list(_ENTRIES.get())
            for i in range(len(entries) - 1, -1, -1):
                if name in entries[i][1]:
                    entries[i] = (entries[i][0], {**entries[i][1], name: text})
                    break
            _set_entries(tuple(entries))

    def __call__(self, **values: Any) -> _Restore:
        """Set options for a ``with`` block of this thread; the previous values come back on exit.

        Every value is converted first, so a bad one changes nothing. Other threads keep their values; workers
        that ``RawLoader`` and ``render_many`` start inside the block get these. For your own DataLoader or other
        processes, assign the option (``modisp.options.metadata_cache_dir = ...``).
        """
        unknown = sorted(set(values) - set(_SWITCHES))
        if unknown:
            raise _unknown(unknown)
        return _Restore({name: _SWITCHES[name][3](value) for name, value in values.items()})

    def status(self) -> Dict[str, Any]:
        """Each option's value and source ("set" or "default"), and which optimizations are active.

        "set" means an environment variable or an assignment to ``modisp.options``. Every active
        optimization is False when ``optimize_runtime`` is False.
        """
        from .status import optimization_status
        out: Dict[str, Any] = {name: {"value": getattr(self, name),
                                      "source": "set" if overlay_text(var)[0] or var in os.environ else "default"}
                               for name, (var, *_rest) in _SWITCHES.items()}
        out["active"] = optimization_status()
        return out

    def __repr__(self) -> str:
        return "modisp.options(" + ", ".join(f"{n}={getattr(self, n)!r}" for n in _SWITCHES) + ")"


options = Options()
