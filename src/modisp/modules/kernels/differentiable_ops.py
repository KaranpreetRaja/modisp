"""Clip and rounding helpers shared by the stages.

How a clip behaves in each mode (exact_hard, soft, straight_through) is described in core/modes.py. Rounding to
the uint16 grid always has an identity backward. ``MODISP_SOFT_W`` and ``MODISP_SOFT_TAIL`` override the knee width
and tail slope when set.
"""
import os

import torch
from torch import Tensor


# soft: knee width as a fraction of the range at softness 1 (upper side only).
W_MAX = 0.005
# soft: default tail slope.
DEFAULT_SOFT_TAIL = 1e-2
# soft: exponent of the knee compression ``_phi``.
SOFT_POWER = 1.2


def _env_float(name: str):
    v = os.environ.get(name)
    return None if v is None or not v.strip() else float(v)


def soft_params(softness: float, tail=None):
    """``(w_frac, eps)``: knee width as a fraction of the range, and tail slope (``MODISP_SOFT_*`` override)."""
    w = _env_float("MODISP_SOFT_W")
    if w is None:
        w = W_MAX * softness
    eps = _env_float("MODISP_SOFT_TAIL")
    if eps is None:
        eps = DEFAULT_SOFT_TAIL if tail is None else float(tail)
    if not 0.0 <= w <= 0.5:
        raise ValueError(f"the knee width must be a fraction of the range in [0, 0.5], got {w}")
    if not 0.0 < eps <= 1.0:
        raise ValueError(f"the tail slope must be in (0, 1], got {eps}")
    return w, eps


def _sum_to(g: Tensor, b: Tensor) -> Tensor:
    return g.sum_to_size(b.shape) if g.shape != b.shape else g


class _BoundedRange(torch.autograd.Function):
    """``torch.clip`` forward with a fixed gradient rule at the limits, the same on every torch version.

    The gradient w.r.t. ``x`` passes where ``lo <= x <= hi`` (limits included) and is 0 elsewhere and at NaN.
    A Tensor limit gets the gradient where it binds strictly (``x < lo``, ``x > hi``). This is the rule torch
    applied up to 2.13; from 2.14 torch gives 0 (float limit) or a half share (Tensor limit) at a tie.
    """

    @staticmethod
    def forward(ctx, x: Tensor, lo, hi) -> Tensor:
        lo_t, hi_t = isinstance(lo, Tensor), isinstance(hi, Tensor)
        ctx.lo, ctx.hi = (None if lo_t else lo), (None if hi_t else hi)
        ctx.lo_t, ctx.hi_t = lo_t, hi_t
        ctx.save_for_backward(x, lo if lo_t else None, hi if hi_t else None)
        return torch.clamp(x, min=lo, max=hi)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, lo_s, hi_s = ctx.saved_tensors
        lo = lo_s if ctx.lo_t else ctx.lo
        hi = hi_s if ctx.hi_t else ctx.hi
        gx = glo = ghi = None
        if ctx.needs_input_grad[0]:
            keep = None
            if lo is not None:
                keep = x >= lo
            if hi is not None:
                keep = (x <= hi) if keep is None else (keep & (x <= hi))
            gx = grad_output if keep is None else torch.where(keep, grad_output, 0.0)
            gx = _sum_to(gx, x)
        if ctx.lo_t and ctx.needs_input_grad[1]:
            glo = _sum_to(torch.where(x < lo, grad_output, 0.0), lo).to(lo.dtype)
        if ctx.hi_t and ctx.needs_input_grad[2]:
            ghi = _sum_to(torch.where(x > hi, grad_output, 0.0), hi).to(hi.dtype)
        return gx, glo, ghi


def bounded(x: Tensor, lo=None, hi=None) -> Tensor:
    """``x`` limited to ``[lo, hi]`` (either may be None, float or Tensor) with the true derivative.

    Exactly ``torch.clip(x, lo, hi)`` forward. At ``x == lo`` or ``x == hi`` the gradient w.r.t. ``x`` is 1
    on every torch version (see ``_BoundedRange``).
    """
    if lo is None and hi is None:
        return x
    if not (torch.is_grad_enabled() and (_needs_grad(x) or _needs_grad(lo) or _needs_grad(hi))):
        return torch.clamp(x, min=lo, max=hi)
    return _BoundedRange.apply(x, lo, hi)


def _needs_grad(t) -> bool:
    return isinstance(t, Tensor) and t.requires_grad


class _SnapIdentityClamp(torch.autograd.Function):
    """Clip forward, identity backward."""

    @staticmethod
    def forward(ctx, x: Tensor, min_val: float, max_val: float) -> Tensor:
        return torch.clamp(x, min=min_val, max=max_val)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return grad_output, None, None


class _SnapIdentityRoundClamp(torch.autograd.Function):
    """clip(round(x)) forward, identity backward, nothing saved."""

    @staticmethod
    def forward(ctx, x: Tensor, min_val: float, max_val: float) -> Tensor:
        return torch.clamp(torch.round(x), min=min_val, max=max_val)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return grad_output, None, None


class _SnapIdentityFloorClamp(torch.autograd.Function):
    """clip(floor(x)) forward, identity backward, nothing saved."""

    @staticmethod
    def forward(ctx, x: Tensor, min_val: float, max_val: float) -> Tensor:
        return torch.clamp(torch.floor(x), min=min_val, max=max_val)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return grad_output, None, None


def ste_round_clamp(x: Tensor, min_val: float, max_val: float) -> Tensor:
    """clip(round(x)) (the uint16 snap) with identity backward."""
    return _SnapIdentityRoundClamp.apply(x, min_val, max_val)


def ste_floor_clamp(x: Tensor, min_val: float, max_val: float) -> Tensor:
    """clip(floor(x)) with identity backward."""
    return _SnapIdentityFloorClamp.apply(x, min_val, max_val)


def ste_clamp(x: Tensor, min_val: float = 0.0, max_val: float = 1.0) -> Tensor:
    """Clip with identity backward."""
    return _SnapIdentityClamp.apply(x, min_val, max_val)


def keep_gradient(x: Tensor, exact: Tensor) -> Tensor:
    """``exact`` (a clip of ``x``, or anything computed from it) with the gradient of ``x``.

    Non-finite entries of ``x`` are zeroed first, since ``inf - inf`` is NaN. Used by mode "straight_through".
    """
    if not (torch.is_grad_enabled() and x.requires_grad):
        return exact
    xs = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    return exact.detach() - (xs.detach() - xs)


def ste_minimum(x: Tensor, y: Tensor) -> Tensor:
    """torch.minimum with identity backward w.r.t. x, also where x > y."""
    return x + (torch.minimum(x, y) - x).detach()


def hard_clamp(x: Tensor, min_val: float = 0.0, max_val: float = 1.0, ste: bool = False) -> Tensor:
    """Hard clip; ``ste`` (mode "straight_through") makes the backward identity instead of zero outside the range."""
    if ste:
        return ste_clamp(x, min_val, max_val)
    return bounded(x, min_val, max_val)


def hard_minimum(x: Tensor, y: Tensor, ste: bool = False) -> Tensor:
    """Hard minimum; ``ste`` (mode "straight_through") gives identity w.r.t. x and none w.r.t. y.

    ``x + (min(x, y) - x)`` can differ from ``min(x, y)`` in the last bit on clipped elements, so the
    non-ste branch adds the detached residual to reproduce the ste value exactly.
    """
    if ste:
        return ste_minimum(x, y)
    m = torch.minimum(x, y)
    return m + ((x + (m - x)) - m).detach()


def clip(x: Tensor, lo=0.0, hi=1.0, softness: float = 0.0, clip_grad: bool = True, leaky: bool = False,
         tail=None) -> Tensor:
    """Clip used by every stage. The mode picks how it behaves.

    ``lo=None`` clips from above only: a minimum with ``hi`` (float or Tensor).
    """
    if softness > 0.0 and leaky:
        return leaky_clip(x, lo, hi, softness, clip_grad, tail=tail)
    if lo is None and hi is None:
        return x
    if lo is None:
        y = hi if isinstance(hi, Tensor) else torch.full_like(x, hi)
        return hard_minimum(x, y, ste=not clip_grad)
    if isinstance(lo, Tensor) or isinstance(hi, Tensor):
        raise TypeError("a two-sided hard clip takes float bounds; use lo=None for a tensor upper bound")
    return hard_clamp(x, lo, hi, ste=not clip_grad)


def opcode_clip(x: Tensor, lo=None, hi=None, softness: float = 0.0, clip_grad: bool = True,
                leaky: bool = False, tail=None) -> Tensor:
    """Clip of an opcode result (white-level minimum, output pin): the soft clip in soft mode, else the
    exact clip, with its true gradient or (``clip_grad=False``) the gradient passed through."""
    if softness > 0.0 and leaky:
        return leaky_clip(x, lo, hi, softness, clip_grad, tail=tail)
    if clip_grad:
        return bounded(x, lo, hi)
    return keep_gradient(x, torch.clamp(x, min=lo, max=hi))


def _range_unit(lo, hi, unit):
    """Range the knee width is a fraction of: ``unit``, else ``hi - lo`` for float bounds, else 1."""
    if unit is not None:
        return float(unit)
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return float(hi) - float(lo)
    return 1.0


def _phi(d: Tensor, k: float) -> Tensor:
    """``d / (1 + (d/k)^p)^(1/p)`` for ``d >= 0``: slope 1 at 0, saturates at ``k``."""
    return d * torch.pow(1.0 + torch.pow(d / k, SOFT_POWER), -1.0 / SOFT_POWER)


def _knee(x: Tensor, lo, hi, w: float, eps: float) -> Tensor:
    """Soft clip ``u(x)`` for absolute knee width ``w > 0``.

    Identity up to ``b = hi - w``, then ``b + eps*d + (1-eps)*phi_w(d)`` with ``d = x - b``; below ``lo``
    the line ``lo + eps*(x - lo)``.
    """
    zero = torch.zeros_like(x)
    y = x
    if hi is not None:
        b = hi - w
        up = x > b
        d = torch.where(up, x - b, zero)
        y = torch.where(up, b + eps * d + (1.0 - eps) * _phi(d, w), y)
    if lo is not None:
        y = torch.where(x < lo, lo + eps * (x - lo), y)
    return y


def _hard_c(x: Tensor, lo, hi) -> Tensor:
    """Hard clip, with the same bits as the hard path."""
    if lo is None and hi is None:
        return x
    if lo is None:
        y = hi if isinstance(hi, Tensor) else torch.full_like(x, hi)
        return hard_minimum(x, y, ste=False)
    if hi is None:
        return torch.maximum(x, lo) if isinstance(lo, Tensor) else bounded(x, lo, None)
    return bounded(x, lo, hi)


def _outside(x: Tensor, lo, hi):
    out = x < lo if lo is not None else None
    if hi is not None:
        above = x > hi
        out = above if out is None else (out | above)
    return out


def _excess(x: Tensor, lo, hi, softness: float, c: Tensor, unit=None, tail=None) -> Tensor:
    """``u(x) - c`` where ``c`` is the hard clip of x.

    With ``w = 0`` the inside is masked to exactly 0, so the in-range gradient is the clip's own with no
    cancelling +eps/-eps terms.
    """
    w_frac, eps = soft_params(softness, tail)
    if w_frac == 0.0:
        outside = _outside(x, lo, hi)
        return eps * torch.where(outside, x - c, torch.zeros_like(x))
    return _knee(x, lo, hi, w_frac * _range_unit(lo, hi, unit), eps) - c


def _soft_parts(x: Tensor, lo, hi, softness: float, unit=None, tail=None):
    """``(c, e)`` with ``c + e = u(x)``: ``c = clip(u)``, ``e`` the tail past a limit (masked to 0 inside)."""
    w_frac, eps = soft_params(softness, tail)
    if w_frac == 0.0:
        c = _hard_c(x, lo, hi)
        return c, eps * torch.where(_outside(x, lo, hi), x - c, torch.zeros_like(x))
    u = _knee(x, lo, hi, w_frac * _range_unit(lo, hi, unit), eps)
    c = _hard_c(u, lo, hi)
    return c, torch.where(_outside(u, lo, hi), u - c, torch.zeros_like(u))


def _detach(b):
    return b.detach() if isinstance(b, Tensor) else b


def leaky_split(x: Tensor, lo=0.0, hi=1.0, softness: float = 1.0, clip_grad: bool = True, unit=None, tail=None):
    """Parts ``(c, e)`` of the soft clip, ``u(x) == c + e``.

    With ``clip_grad=False`` the identity gradient is carried by ``c`` and ``e`` carries none.
    """
    if lo is None and hi is None:
        return x, torch.zeros_like(x)
    if clip_grad:
        return _soft_parts(x, lo, hi, softness, unit, tail)
    with torch.no_grad():
        xd = x.detach()
        c, e = _soft_parts(xd, _detach(lo), _detach(hi), softness, unit, tail)
    return c + (x - xd), e


def leaky_clip(x: Tensor, lo=0.0, hi=1.0, softness: float = 1.0, clip_grad: bool = True,
               unit=None, tail=None) -> Tensor:
    """Soft clip ``u(x)``: knee of width ``softness * W_MAX * range``, then a tail of slope ``eps``.

    With ``w = 0`` this is ``clip(x) + eps*(x - clip(x))``. Bounds may be float, Tensor or None.
    ``unit`` is the range size (default ``hi - lo``, or 1).
    """
    c, e = leaky_split(x, lo, hi, softness, clip_grad, unit, tail)
    return c + e


def leaky_wrap(g, x: Tensor, lo=0.0, hi=1.0, softness: float = 1.0, clip_grad: bool = True,
               unit=None, tail=None) -> Tensor:
    """Soft-mode wrap of a stage ``g`` that needs an in-range input: ``g(clip(u)) + (u - clip(u))``.

    ``g`` must return a tensor shaped like x. Below the knee this is ``g(x)`` bit for bit.
    """
    c, e = leaky_split(x, lo, hi, softness, clip_grad, unit, tail)
    return g(c) + e


def leaky_round_clip(x: Tensor, lo: float, hi: float, softness: float, clip_grad: bool = True,
                     scale: float = 1.0, tail=None) -> Tensor:
    """Soft clip, then ``* scale`` and rounding with identity gradient.

    Equals ``round(x * scale)`` below the knee. The tail survives, so results can exceed the integer range.
    """
    y = leaky_clip(x, lo, hi, softness, clip_grad, tail=tail) * scale
    return y + (torch.round(y) - y).detach()
