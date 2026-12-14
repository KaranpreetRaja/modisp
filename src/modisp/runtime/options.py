"""Runtime switches of MOD-ISP: one object, ``modisp.options``.

    modisp.options.optimize_runtime = False                  # attribute
    with modisp.options(optimize_runtime=False, metadata_cache_dir="cache"):
        ...                                                  # the old values come back afterwards
    modisp.options.status()                                  # the values, where they came from, what is active

The values live in the environment (``MODISP_OPTIMIZE_RUNTIME``, ``MODISP_METADATA_CACHE_DIR``), which gives
them their initial values and carries a change to DataLoader and renderer workers started afterwards.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional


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

    def __init__(self, old: Dict[str, Optional[str]]):
        self._old = old

    def __enter__(self):
        return options

    def __exit__(self, *exc) -> None:
        for name, text in self._old.items():
            _write(name, text)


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
        text = os.environ.get(var)
        return default if text is None else parse(text)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in _SWITCHES:
            raise _unknown(repr(name))
        _write(name, _SWITCHES[name][3](value))

    def __call__(self, **values: Any) -> _Restore:
        """Set options now; used as a context manager, restores the previous values on exit."""
        unknown = sorted(set(values) - set(_SWITCHES))
        if unknown:
            raise _unknown(unknown)
        old = {name: os.environ.get(_SWITCHES[name][0]) for name in values}
        for name, value in values.items():
            setattr(self, name, value)
        return _Restore(old)

    def status(self) -> Dict[str, Any]:
        """Each option's value and source ("set" or "default"), and which optimizations are active.

        "set" means an environment variable or an assignment to ``modisp.options``. Every active
        optimization is False when ``optimize_runtime`` is False.
        """
        from .status import optimization_status
        out: Dict[str, Any] = {name: {"value": getattr(self, name),
                                      "source": "set" if var in os.environ else "default"}
                               for name, (var, *_rest) in _SWITCHES.items()}
        out["active"] = optimization_status()
        return out

    def __repr__(self) -> str:
        return "modisp.options(" + ", ".join(f"{n}={getattr(self, n)!r}" for n in _SWITCHES) + ")"


options = Options()
