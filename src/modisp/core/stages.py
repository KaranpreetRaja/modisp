"""The stage contract: how a pipeline names, calls and checks its stages.

A stage is any ``nn.Module``:

- ``modisp.Stage`` subclasses run through ``Pipeline._step``, in the mode of the pipeline running them.
- Any other module is called as ``forward(x)``, ``forward(x, meta)`` or ``forward(x, meta, state)``, chosen
  once per class from the number of positional parameters of its ``forward``. ``state`` is a plain dict, new
  for every pipeline call and shared by that call's stages.

Optional class attributes (read with ``stage_attr``; the defaults apply when a module declares nothing):

    receptive_field    None   radius in input pixels that one output pixel depends on; None = unknown
    needs_position     False  output depends on where the pixel is in the frame
    pointwise          False  output pixel depends only on the same input pixel (strip processing)
    in_space           None   space read, e.g. "raw", "linear_raw", "camera_rgb", "xyz_d50", "prophoto",
                              "display_linear", "display"; None = anything
    out_space          None   space written; "same" = whatever it receives; None = unknown
    required_metadata  ()     metadata fields read
    batch_independent  True   each image's output depends only on that image
    padding_safe       None   exact on a batch padded to a common size (None = decided by StageCaps)
    global_stage       None   output depends on the whole image, so crops render the full image
    temporal           False  reserved: stages that take (T, N, C, H, W) with state across frames
    checkpointable     True   reserved: False = never recomputed by gradient checkpointing

Caps are worked out once, when the stage enters a pipeline (see modisp.core.caps).

Stage names: an inserted module is named after its class in snake_case (``_2``, ``_3`` on a clash). Names
accept the aliases in ``modisp.modules.STAGE_ALIASES``; dotted names ("branch.luma.tone_map") address stages
of nested containers.
"""

import inspect
import re
import warnings
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional

import torch.nn as nn

from ..warnings import StageCompatibilityWarning, warn as _warn

STAGE_DEFAULTS: Dict[str, Any] = {
    'receptive_field': None,
    'needs_position': False,
    'pointwise': False,
    'in_space': None,
    'out_space': None,
    'required_metadata': (),
    'batch_independent': True,
    'padding_safe': None,
    'global_stage': None,
    'temporal': False,
    'checkpointable': True,
}

# out_space of a stage that passes on the space it receives (crops, flips).
SAME_SPACE = "same"


def stage_attr(module: nn.Module, name: str) -> Any:
    """A stage contract attribute of ``module``, or its default."""
    return getattr(module, name, STAGE_DEFAULTS[name])


def canonical(name: str) -> str:
    """Canonical spelling of a stage name (aliases resolved)."""
    from ..modules import canonical_stage_name
    return canonical_stage_name(name)


def snake_case(class_name: str) -> str:
    """``XYZToProPhoto`` -> ``xyz_to_pro_photo``, ``MyToneNet`` -> ``my_tone_net``."""
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', '_', class_name).lower()


# 0 = Stage, else the number of arguments forward takes.
_CALL_KINDS: Dict[type, int] = {}


def call_kind(module: nn.Module) -> int:
    """How the pipeline calls ``module`` (see _CALL_KINDS)."""
    cls = type(module)
    kind = _CALL_KINDS.get(cls)
    if kind is None:
        kind = _CALL_KINDS[cls] = _inspect_call_kind(cls)
    return kind


def _inspect_call_kind(cls: type) -> int:
    if hasattr(cls, '_forward') and not getattr(cls, '_forward_from_forward', False):
        return 0
    params = list(inspect.signature(getattr(cls, '_user_forward', None) or cls.forward).parameters.values())[1:]   # drop self
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return 3
    n = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)
    return max(1, min(n, 3))


def call_stage(module: nn.Module, kind: int, x, metadata, state: Optional[dict]):
    """Call a plain nn.Module stage (not a modisp.Stage) with the arguments its forward asks for."""
    fn = getattr(module, '_user_forward', None) or module      # a Stage's own forward moved to _user_forward
    if kind == 1:
        return fn(x)
    if kind == 2:
        return fn(x, metadata)
    return fn(x, metadata, {} if state is None else state)


def check_neighbours(names: List[str], modules: List[nn.Module], position: int) -> None:
    """Warn when the stage at ``position`` (and the pass-through stages after it, plus the next one) receives
    a space other than its ``in_space``. Untagged stages never warn."""
    space, provider = None, None
    for k in range(min(position, len(modules))):
        out = stage_attr(modules[k], 'out_space')
        if out != SAME_SPACE:
            space, provider = out, names[k]
    for k in range(position, len(modules)):
        want = stage_attr(modules[k], 'in_space')
        if want is not None and space is not None and want != space:
            _warn(names[k], f"expects '{want}' but now receives '{space}' from '{provider}'",
                  f"insert a stage that outputs '{want}', or silence this with warnings.filterwarnings('ignore', "
                  "category=modisp.StageCompatibilityWarning).", StageCompatibilityWarning)
            return
        out = stage_attr(modules[k], 'out_space')
        if out != SAME_SPACE:
            if k > position:
                return
            space, provider = out, names[k]


def check_order(names: List[str], modules: List[nn.Module]) -> None:
    """One pass over a whole pipeline: warn for every stage that receives a space other than its ``in_space``.

    Run once when a pipeline is built (an edit checks its own neighbours, see ``check_neighbours``). The
    space starts unknown, so the first stage never warns; untagged stages never warn.
    """
    space, provider = None, None
    for name, module in zip(names, modules):
        want = stage_attr(module, 'in_space')
        if want is not None and space is not None and want != space:
            _warn(name, f"expects '{want}' but now receives '{space}' from '{provider}'",
                  f"put a stage that outputs '{want}' before it, or silence this with "
                  "warnings.filterwarnings('ignore', category=modisp.StageCompatibilityWarning).",
                  StageCompatibilityWarning)
        out = stage_attr(module, 'out_space')
        if out != SAME_SPACE:
            space, provider = out, name


class StageDict:
    """Name-keyed, ordered view of a pipeline's stages: ``pipeline.stages``.

    Supports ``stages["tone_map"]``, ``stages[3]``, ``del stages["tone_map"]``, ``stages["tone_map"] = net``
    (replaces; an unknown name appends), ``in``, ``len``, iteration over names and ``keys()`` / ``values()`` /
    ``items()``. Aliases and dotted names of nested containers are accepted.

    ``pipeline.modules`` is the same view (an alias kept for the paper's Figure 3(c)). Calling it,
    ``pipeline.modules()``, is ``nn.Module.modules(pipeline)``: the recursive iterator over every submodule.
    """

    __slots__ = ('_pipeline',)

    def __init__(self, pipeline):
        self._pipeline = pipeline

    def __call__(self) -> Iterator[nn.Module]:
        return nn.Module.modules(self._pipeline)

    def __len__(self) -> int:
        return len(self._pipeline._module_list)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._pipeline._module_names))

    def keys(self) -> List[str]:
        return list(self._pipeline._module_names)

    def values(self) -> List[nn.Module]:
        return list(self._pipeline._module_list)

    def items(self) -> List:
        return list(zip(self._pipeline._module_names, self._pipeline._module_list))

    def _nested(self, key: str):
        """(container StageDict, name inside it) for a dotted key."""
        head, rest = key.split('.', 1)
        inner = getattr(self[head], 'stages', None)
        if not isinstance(inner, StageDict):
            raise KeyError(f"'{head}' is not a container of stages, so '{key}' does not exist")
        return inner, rest

    def __getitem__(self, key):
        if isinstance(key, str) and '.' in key:
            inner, rest = self._nested(key)
            return inner[rest]
        return self._pipeline._module_list[self._pipeline._position(key)]

    def __setitem__(self, key, module: nn.Module) -> None:
        if isinstance(key, str) and '.' in key:
            inner, rest = self._nested(key)
            inner[rest] = module
        elif isinstance(key, str) and key not in self:
            self._pipeline._insert(len(self), module, key)
        else:
            self._pipeline._replace(key, module, None)

    def __delitem__(self, key) -> None:
        if isinstance(key, str) and '.' in key:
            inner, rest = self._nested(key)
            del inner[rest]
        else:
            self._pipeline._remove(key)

    def __contains__(self, key) -> bool:
        try:
            self[key]
        except (KeyError, IndexError, TypeError):
            return False
        return True

    def index(self, name: str) -> int:
        return self._pipeline.index(name)

    def __repr__(self) -> str:
        body = ", ".join(f"{n}: {type(m).__name__}" for n, m in self.items())
        return f"StageDict({body})"


class StageOutputs(OrderedDict):
    """``pipe.trace`` result: stage name -> output in pipeline order, keyed by canonical names.
    Lookups accept aliases (``tr["gamma"]`` is ``tr["gamma_correction"]``). ``.output`` is the final
    image, shaped as the call returns it, whichever stages were kept."""

    output = None

    def __getitem__(self, key):
        return super().__getitem__(canonical(key) if isinstance(key, str) else key)

    def __contains__(self, key) -> bool:
        return super().__contains__(canonical(key) if isinstance(key, str) else key)

    def get(self, key, default=None):
        return self[key] if key in self else default
