"""Softness annealing: lower the softness of a soft-mode pipeline step by step during training."""
import math
from typing import Iterable, Union

from torch import nn


class SoftnessSchedule:
    """Anneal ``softness`` of a pipeline (or of a list of stages) from ``start`` to ``end`` in ``steps`` steps.

    ``value`` is the current softness; ``step()`` advances one step and applies it with ``set_softness``.
    It is ``start`` before the first step and ``end`` from step ``steps`` on.

    * ``kind="linear"``: ``start + (end - start) * t``
    * ``kind="cosine"``: ``end + (start - end) * 0.5 * (1 + cos(pi * t))``

    with ``t = min(step / steps, 1)``. Typical use: train with ``mode="soft"`` and anneal to 0, which runs
    the hard code path (the exact DNG render), so training ends on the render that is evaluated::

        pipe = modisp.StandardPipeline(mode="soft")
        sched = modisp.SoftnessSchedule(pipe, start=1.0, end=0.0, steps=1000, kind="cosine")
        for batch in loader:
            loss = ...
            loss.backward(); opt.step()
            sched.step()

    Args:
        target: a ``Pipeline``, a stage, or an iterable of stages (anything with ``set_softness``).
        start: softness at step 0, in [0, 1].
        end: softness from step ``steps`` on, in [0, 1].
        steps: number of steps of the schedule (>= 1).
        kind: "linear" or "cosine".
    """

    def __init__(self, target: Union[nn.Module, Iterable[nn.Module]], start: float = 1.0, end: float = 0.0,
                 steps: int = 1000, kind: str = "linear"):
        if kind not in ("linear", "cosine"):
            raise ValueError(f"kind must be 'linear' or 'cosine', got {kind!r}")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError(f"steps must be an int >= 1, got {steps!r}")
        for name, v in (("start", start), ("end", end)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{name} must be a number in [0, 1], got {v!r}")
        self.targets = [target] if hasattr(target, "set_softness") else list(target)
        for t in self.targets:
            if not hasattr(t, "set_softness"):
                raise TypeError(f"{type(t).__name__} has no set_softness; pass a Pipeline or soft-mode stages")
        self.start, self.end, self.steps, self.kind = float(start), float(end), steps, kind
        self.step_count = 0
        self._apply()

    def _at(self, n: int) -> float:
        t = min(max(n, 0) / self.steps, 1.0)
        if self.kind == "linear":
            return self.start + (self.end - self.start) * t
        return self.end + (self.start - self.end) * 0.5 * (1.0 + math.cos(math.pi * t))

    @property
    def value(self) -> float:
        """The current softness."""
        return self._at(self.step_count)

    def _apply(self) -> None:
        v = min(max(self.value, 0.0), 1.0)
        for t in self.targets:
            t.set_softness(v)

    def step(self) -> float:
        """Advance one step, apply the new softness, and return it."""
        self.step_count += 1
        self._apply()
        return self.value
