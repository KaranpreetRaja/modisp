"""Machine-readable descriptors of the supplemental stages (for UIs and servers).

``Cls.describe()`` returns::

    {"name": "saturation", "group": "color", "class": "Saturation",
     "in_space": "prophoto", "out_space": "same",
     "in_channels": 3, "out_channels": 3, "channels": 3,          # None = any channel count
     "params": [{"name": "saturation", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}, ...]}

``supplemental.DESCRIPTORS`` maps registry names to these dicts; ``describe_all()`` lists them.
Every parameter is a constructor argument whose default is the neutral value.
"""

from typing import Any, Dict, List, Optional

from ...core.stages import stage_attr


def param(name: str, default: float, lo: float, hi: float, step: float) -> Dict[str, Any]:
    """One constructor argument: ``{name, default, min, max, step}``."""
    return {"name": name, "default": default, "min": lo, "max": hi, "step": step}


class Describable:
    """Mixin adding the ``describe()`` classmethod.

    Reads ``registry_name``, ``group``, ``PARAMS`` (list of :func:`param`), ``in_channels`` /
    ``out_channels`` (int or None for any) and ``in_space`` / ``out_space``.
    """
    registry_name: Optional[str] = None
    group: str = "misc"
    PARAMS: List[Dict[str, Any]] = []
    in_channels: Optional[int] = None
    out_channels: Optional[int] = None

    @classmethod
    def describe(cls) -> Dict[str, Any]:
        out_ch = cls.out_channels if cls.out_channels is not None else cls.in_channels
        return {
            "name": cls.registry_name or cls.__name__.lower(),
            "group": cls.group,
            "class": cls.__name__,
            "in_space": stage_attr(cls, 'in_space'),
            "out_space": stage_attr(cls, 'out_space'),
            "in_channels": cls.in_channels,
            "out_channels": out_ch,
            "channels": cls.in_channels if cls.in_channels == out_ch else None,
            "params": [dict(p) for p in cls.PARAMS],
        }
