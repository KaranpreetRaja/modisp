"""Rendering modes: exact_hard, soft, surrogate and straight_through.

``mode="exact_hard"`` (default; ``"hard"`` is an alias) renders the exact DNG image and uses its true gradient.
A clip has zero gradient where it binds, so a clipped pixel gets no gradient.

``mode="soft"`` renders a slightly different image whose gradient is the true derivative of what is rendered,
and every pixel the output depends on has a non-zero gradient. Every clip is a pointwise C1 function of the
pixel's own value with two knobs:

* Knee width ``w = softness * W_MAX * range`` (``W_MAX = 0.005``, upper side only): the roll-off starts ``w``
  inside the upper limit. Below the lower limit the clip is the line ``lo + eps*(x - lo)`` (no lower knee).
* Tail slope ``eps = soft_tail`` (default ``DEFAULT_SOFT_TAIL = 1e-2``, always > 0): past a limit the slope
  tends to ``eps``, never to 0.

Upper side, ``x > b = hi - w``, ``d = x - b``:
``y = b + eps*d + (1-eps)*phi_w(d)``, ``phi_k(d) = d / (1 + (d/k)^p)^(1/p)``, ``p = 1.2``; far out
``y ~ hi + eps*(d - w)``. With ``w = 0`` this is ``clip(x) + eps*(x - clip(x))``. Stages that need an in-range
input (table lookups, power encodes) with ``u = soft_clip(x)`` compute ``g(clip(u)) + (u - clip(u))``.
Values below the knee are bit-identical to exact_hard; values past a limit stay out of range by the tail, and
the final float output may lie slightly outside [0, 1]. The ends of flat tone-curve segments and the exposure
toe continue with slope ``eps`` and take no knee. The uint16 rounding steps keep their identity rounding
gradient; this is the one deliberate exception. ``softness`` in [0, 1] sets the knee width; ``softness=0`` runs
the exact_hard code path (the tail is ignored).

``mode="surrogate"`` renders the exact_hard image and uses the gradient of "soft". The pipeline
runs each stage twice, once as exact_hard without a graph and once as soft with one, and returns
``exact + (soft - soft.detach())``. Each stage's soft gradient is taken at the exact input, because the stage
before it returned exact values. With no graph to record (``torch.no_grad()``, or nothing that requires grad)
only the exact_hard pass runs. ``softness`` and ``soft_tail`` act as in "soft".

``mode="straight_through"`` renders the exact_hard image and passes the incoming gradient through every clip
unchanged, as if it were not there, the clips of opcode results and the ends of the tone curve included. Flat
parts of a curve that are not a clip (a flat tone-curve segment inside the range, the exposure toe) keep their
zero gradient.

A stage runs in the mode of the pipeline that runs it. A stage called on its own uses its own mode.

``soft_tail`` (float > 0) is the tail slope of "soft" and "surrogate"; the other modes ignore it.

The soft clips live in ``modisp.modules.kernels.differentiable_ops``. ``set_softness`` on a pipeline (or a
``SoftnessSchedule``) anneals softness during training.

A stage supports all four modes when it clips through ``self._clip``, ``self._opcode_clip`` or
``self._wrap_leaky``, or branches on ``self.leaky`` for its soft code. It writes only the soft behavior;
"surrogate" and "straight_through" follow from it (see docs/05-gradients.md).
"""
from typing import Optional, Tuple

MODES = ("exact_hard", "soft", "surrogate", "straight_through")
MODE_ALIASES = {"hard": "exact_hard"}
DEFAULT_SOFTNESS = 1.0



def resolve_mode(mode: str = "exact_hard", softness: float = DEFAULT_SOFTNESS) -> Tuple[str, float]:
    """Validate (mode, softness) and return them, with the alias "hard" resolved. See the module docstring."""
    mode = MODE_ALIASES.get(mode, mode) if isinstance(mode, str) else mode
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES} (or the alias 'hard' for 'exact_hard'), got {mode!r}.")
    if isinstance(softness, bool) or not isinstance(softness, (int, float)) or not 0.0 <= float(softness) <= 1.0:
        raise ValueError(f"softness must be a number in [0, 1], got {softness!r}")
    return mode, float(softness)


def resolve_soft_tail(soft_tail: Optional[float] = None) -> float:
    """Validate ``soft_tail`` (a number in (0, 1], None means ``DEFAULT_SOFT_TAIL``) and return it as a float."""
    if soft_tail is None:
        from ..modules.kernels.differentiable_ops import DEFAULT_SOFT_TAIL
        return DEFAULT_SOFT_TAIL
    if isinstance(soft_tail, bool) or not isinstance(soft_tail, (int, float)) or not 0.0 < float(soft_tail) <= 1.0:
        raise ValueError(f"soft_tail must be a number in (0, 1], got {soft_tail!r}")
    return float(soft_tail)
