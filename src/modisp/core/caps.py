"""
Stage capabilities (``StageCaps``): what a pipeline may assume about a stage.

A pipeline needs four facts about every stage to crop, tile and batch correctly:

    receptive_field   radius, in input pixels, that one output pixel depends on (None = unknown)
    global_stage      the output depends on the whole image (a mean, a histogram, attention):
                      crops are not exact, so they render the full image
    padding_safe      on a batch padded to a common size, the valid pixels of each image come out
                      exactly as when it is run alone, and no gradient reaches the padding
    batch_independent each image's output depends only on that image

Caps are computed once per stage, when it enters a pipeline or on ``pipeline._recheck()``, and cached
on the stage as ``module._modisp_caps``. Forward only reads the cache.

Precedence, per field (the ``provenance`` dict records which rule decided each one):

1. ``declared``  class attributes (``receptive_field``, ``pointwise``, ``padding_safe``,
   ``global_stage``, ``batch_independent``, ``input_rect``) or ``pipeline.set_caps(name, ...)``.
   Library stages (everything in modisp.modules / modisp.pipelines) always take this path: they declare
   their caps and are never probed.
2. ``static``    a module that is a leaf of known local ops (Conv, Pool, activation, norm over channels)
   or an ``nn.Sequential`` of them: radius = sum of dilation * (k - 1) / 2. Only stride-1 ops count.
   Containers with a custom ``forward`` are never walked, because their functional ops are invisible.
3. ``probed``    only for a stage called as ``forward(x)`` (call kind 1): see ``probe_stage``.
4. ``unknown``   the default: not padding safe (runs per image on padded batches), reach
   unknown (crops render the full image), batch independent.

The probe misses data-dependent reach, receptive fields of 31 px or more (reported as global), anything
that needs metadata, and randomness other than dropout. Declare the caps on the class in those cases.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PROBE_SEED = 20261121
PROBE_SIZES = (33, 65)
PROBE_JITTER = 0.05

_CAPS_ATTR = '_modisp_caps'
_OVERRIDE_ATTR = '_modisp_caps_override'

_CAP_FIELDS = ('receptive_field', 'global_stage', 'padding_safe', 'batch_independent',
               'in_channels', 'out_channels', 'in_space', 'out_space', 'scale')


@dataclass
class StageCaps:
    """The capability record of one stage instance (see the module docstring).

    ``provenance[field]`` is "declared", "static", "probed" or "unknown" for each of ``receptive_field``,
    ``global_stage``, ``padding_safe``, ``batch_independent`` (and "probed" / "declared" for the shape fields).
    Treat it as read-only; change a value with ``pipeline.set_caps``.
    """

    receptive_field: Optional[int] = None     # radius in input pixels; None = unknown
    global_stage: bool = False                # output depends on the whole image: not crop safe
    padding_safe: bool = False                # exact on a padded batch (valid region, values and gradients)
    batch_independent: bool = True            # image i's output depends only on image i
    in_channels: Optional[int] = None
    out_channels: Optional[int] = None
    in_space: Optional[str] = None            # the stage's in_space / out_space tags
    out_space: Optional[str] = None
    scale: Optional[float] = None             # output size / input size (1.0 = same size); None = unknown
    library: bool = False                     # a modisp stage: declared, never probed
    has_input_rect: bool = False              # the stage plans its own crop rectangle (input_rect)
    provenance: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def reach(self) -> Optional[int]:
        """Pixels of margin a crop needs around this stage's output, or None when it cannot be bounded."""
        return None if self.global_stage else self.receptive_field

    @property
    def crop_safe(self) -> bool:
        """True when a crop can be planned for this stage (own input_rect, a known reach, or none needed)."""
        return self.has_input_rect or self.reach is not None

    def describe(self) -> str:
        """One line for ``pipeline.summary()``."""
        rf = ('global' if self.global_stage else str(self.receptive_field) if self.receptive_field is not None
              else 'input_rect' if self.has_input_rect else '?')
        p = self.provenance
        return (f"rf={rf}[{p.get('receptive_field', '?')}] padding_safe={self.padding_safe}"
                f"[{p.get('padding_safe', '?')}] batch_independent={self.batch_independent}"
                f"[{p.get('batch_independent', '?')}]")


def is_library(module: nn.Module) -> bool:
    """True for a stage defined by modisp itself (or a subclass of one): its caps are declared."""
    for cls in type(module).__mro__:
        mod = cls.__module__ or ''
        if mod.startswith('modisp.') and mod not in ('modisp.core.base', 'modisp.core.stages', 'modisp.core.caps'):
            return True
    return False


def stage_caps(module: nn.Module, kind: Optional[int] = None) -> StageCaps:
    """The cached caps of ``module``; computed (once) if it has none yet."""
    caps = module.__dict__.get(_CAPS_ATTR)
    if caps is None:
        caps = compute_caps(module, kind)
    return caps


def compute_caps(module: nn.Module, kind: Optional[int] = None, probe: bool = True) -> StageCaps:
    """Compute the caps of ``module``, cache them on it and return them. Probes only if nothing declares the field."""
    from .stages import call_kind
    kind = call_kind(module) if kind is None else kind
    caps = _declared_or_static(module, kind)
    if probe and not caps.library and _needs_probe(caps) and kind == 1:
        _apply_probe(module, caps)
    _finish(caps)
    for name, value in (module.__dict__.get(_OVERRIDE_ATTR) or {}).items():
        setattr(caps, name, value)
        caps.provenance[name] = 'declared'
    module.__dict__[_CAPS_ATTR] = caps
    return caps


def set_override(module: nn.Module, **values: Any) -> StageCaps:
    """Pin caps fields on ``module`` ("declared"); they survive ``_recheck``."""
    for name in values:
        if name not in _CAP_FIELDS:
            raise ValueError(f"unknown capability '{name}'; fields are {list(_CAP_FIELDS)}")
    module.__dict__.setdefault(_OVERRIDE_ATTR, {}).update(values)
    caps = module.__dict__.get(_CAPS_ATTR)
    if caps is None:
        return compute_caps(module)
    for name, value in values.items():
        setattr(caps, name, value)
        caps.provenance[name] = 'declared'
    return caps


def _declared_names(module: nn.Module) -> Dict[str, Any]:
    """Contract attributes set explicitly on the instance or on a non-base class of its MRO."""
    from .base import Stage
    found: Dict[str, Any] = {}
    for name in ('receptive_field', 'pointwise', 'padding_safe', 'global_stage', 'batch_independent',
                 'in_space', 'out_space'):
        if name in module.__dict__ and not name.startswith('_'):
            found[name] = module.__dict__[name]
            continue
        for cls in type(module).__mro__:
            if cls in (Stage, nn.Module, object):
                break
            if name in cls.__dict__:
                found[name] = cls.__dict__[name]
                break
    return found


def _overrides_input_rect(module: nn.Module) -> bool:
    from .base import Stage
    fn = getattr(type(module), 'input_rect', None)
    return fn is not None and fn is not Stage.input_rect


_LOCAL_LEAVES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.AvgPool2d, nn.MaxPool2d, nn.ReLU, nn.LeakyReLU,
                 nn.PReLU, nn.GELU, nn.SiLU, nn.ELU, nn.Sigmoid, nn.Tanh, nn.Softplus, nn.Hardtanh,
                 nn.ReLU6, nn.Identity, nn.BatchNorm2d, nn.GroupNorm, nn.Dropout, nn.Dropout2d)


def _static_radius(module: nn.Module) -> Optional[int]:
    """Sum of dilation * (k - 1) / 2 over a Sequential of known stride-1 local ops, else None."""
    if isinstance(module, nn.Sequential):
        total = 0
        for child in module:
            r = _static_radius(child)
            if r is None:
                return None
            total += r
        return total
    if isinstance(module, nn.Conv2d):
        k, d = module.kernel_size, module.dilation
        if any(v != 1 for v in module.stride) or any(v % 2 == 0 for v in k):
            return None
        if module.padding != 'same' and any(p != dv * (kv - 1) // 2 for p, dv, kv in zip(module.padding, d, k)):
            return None
        return max(dv * (kv - 1) // 2 for dv, kv in zip(d, k))
    if isinstance(module, (nn.AvgPool2d, nn.MaxPool2d)):
        stride = module.stride if isinstance(module.stride, (tuple, list)) else (module.stride,) * 2
        ks = module.kernel_size if isinstance(module.kernel_size, (tuple, list)) else (module.kernel_size,) * 2
        pad = module.padding if isinstance(module.padding, (tuple, list)) else (module.padding,) * 2
        if any(s != 1 for s in stride) or any(k % 2 == 0 or p != (k - 1) // 2 for k, p in zip(ks, pad)):
            return None
        return max((k - 1) // 2 for k in ks)
    if isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        return 0 if isinstance(module, nn.BatchNorm2d) else None   # GroupNorm pools over H and W
    if isinstance(module, _LOCAL_LEAVES) and not list(module.children()):
        return 0
    return None


def _batchnorm_training(module: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) and (m.training or not m.track_running_stats)
               for m in module.modules())


def _declared_or_static(module: nn.Module, kind: int) -> StageCaps:
    caps = StageCaps()
    prov = caps.provenance
    decl = _declared_names(module)
    caps.library = is_library(module)
    caps.has_input_rect = _overrides_input_rect(module)
    caps.in_space = getattr(module, 'in_space', None)
    caps.out_space = getattr(module, 'out_space', None)
    rf = decl.get('receptive_field')
    if caps.library:
        # Library stages: declared, never probed.
        caps.receptive_field = rf
        caps.global_stage = bool(decl.get('global_stage', False))
        caps.padding_safe = bool(decl.get('padding_safe', True))
        caps.batch_independent = bool(decl.get('batch_independent', True))
        for name in ('receptive_field', 'global_stage', 'padding_safe', 'batch_independent'):
            prov[name] = 'declared'
        return caps

    if 'global_stage' in decl and decl['global_stage'] is not None:
        caps.global_stage = bool(decl['global_stage'])
        prov['global_stage'] = 'declared'
    if decl.get('pointwise'):
        caps.receptive_field = 0
        prov['receptive_field'] = 'declared'
    elif rf is not None:
        caps.receptive_field = int(rf)
        prov['receptive_field'] = 'declared'
    elif caps.has_input_rect:
        prov['receptive_field'] = 'declared'       # the stage's own input_rect is the declaration
    else:
        r = _static_radius(module)
        if r is not None:
            caps.receptive_field = r
            prov['receptive_field'] = 'static'
            if r == 0:
                caps.scale = 1.0
        else:
            prov['receptive_field'] = 'unknown'
    if 'global_stage' not in prov:
        prov['global_stage'] = 'static' if prov['receptive_field'] in ('declared', 'static') else 'unknown'

    if decl.get('padding_safe') is not None:
        caps.padding_safe = bool(decl['padding_safe'])
        prov['padding_safe'] = 'declared'
    elif caps.receptive_field == 0 and not caps.global_stage:
        caps.padding_safe = True
        prov['padding_safe'] = 'declared' if prov['receptive_field'] == 'declared' else 'static'
    elif prov['receptive_field'] in ('declared', 'static') and caps.receptive_field not in (None, 0):
        caps.padding_safe = False                  # reads its neighbours, padding included
        prov['padding_safe'] = 'static'
    else:
        prov['padding_safe'] = 'unknown'

    if decl.get('batch_independent') is not None:
        caps.batch_independent = bool(decl['batch_independent'])
        prov['batch_independent'] = 'declared'
    elif prov['receptive_field'] == 'static':
        caps.batch_independent = not _batchnorm_training(module)
        prov['batch_independent'] = 'static'
    else:
        prov['batch_independent'] = 'unknown'
    return caps


def warn_pointwise_hard(names, modules) -> None:
    """One-time warning for a stage that cannot move a saturated pixel (called with gradients on, exact_hard mode).

    Fires for a stage that is not a library stage, whose reach is known to be 0 (measured by the probe, read from
    its layers, or declared), that has a parameter with ``requires_grad``. A stage whose reach is unknown never warns:
    """
    from ..warnings import warn_once
    for name, module in zip(names, modules):
        caps = module.__dict__.get(_CAPS_ATTR)
        if (caps is None or caps.library or caps.global_stage or caps.receptive_field != 0
                or caps.provenance.get('receptive_field') not in ('probed', 'static', 'declared')):
            continue
        if not any(p.requires_grad for p in module.parameters()):
            continue
        warn_once(('pointwise-hard', id(module)), name,
                  "pointwise stage with trainable parameters in exact_hard mode: gradients of saturated pixels are "
                  "blocked; consider mode='surrogate' (the exact image with soft gradients) or mode='soft' "
                  "(soft clips in the image too)")


def _needs_probe(caps: StageCaps) -> bool:
    p = caps.provenance
    return (p.get('receptive_field') == 'unknown' or p.get('padding_safe') == 'unknown'
            or p.get('batch_independent') == 'unknown')


def _finish(caps: StageCaps) -> None:
    """Defaults for what nothing decided, and the consistency rules between fields."""
    p = caps.provenance
    if caps.global_stage:
        caps.padding_safe = caps.padding_safe if p.get('padding_safe') == 'declared' else False
    for name in ('receptive_field', 'global_stage', 'padding_safe', 'batch_independent'):
        p.setdefault(name, 'unknown')
    if caps.provenance.get('receptive_field') == 'unknown' and not caps.library:
        caps.notes.append("reach unknown: crops render the full image (declare receptive_field)")
    if caps.provenance.get('padding_safe') == 'unknown':
        caps.padding_safe = False


def _apply_probe(module: nn.Module, caps: StageCaps) -> None:
    try:
        result = probe_stage(module)
    except Exception as e:                              # a probe never breaks an insert
        caps.notes.append(f"probe failed: {type(e).__name__}: {str(e)[:120]}")
        return
    if result is None:
        caps.notes.append("probe could not run the stage on a (1, C, S, S) float32 CPU input")
        return
    p = caps.provenance
    caps.in_channels, caps.out_channels, caps.scale = result['in_channels'], result['out_channels'], result['scale']
    if p.get('receptive_field') == 'unknown':
        caps.receptive_field = result['receptive_field']
        p['receptive_field'] = 'probed'
        if not caps.global_stage or p.get('global_stage') != 'declared':
            caps.global_stage = result['global_stage']
            p['global_stage'] = 'probed'
        if result['global_stage']:
            caps.notes.append("probed as global: the support grew with the image size")
        else:
            caps.notes.append(f"receptive field measured as {result['receptive_field']} px on random inputs; "
                              "a data-dependent stage can reach further: declare it to be sure")
    if p.get('padding_safe') == 'unknown':
        caps.padding_safe = bool(result['padding_safe'])
        p['padding_safe'] = 'probed'
        if not caps.padding_safe and result.get('padding_reason'):
            caps.notes.append(f"not padding safe: {result['padding_reason']}")
    if p.get('batch_independent') == 'unknown':
        caps.batch_independent = bool(result['batch_independent'])
        p['batch_independent'] = 'probed'


def _cpu_copy(module: nn.Module) -> nn.Module:
    m = copy.deepcopy(module)
    m.__dict__.pop(_CAPS_ATTR, None)
    return m.to(device='cpu', dtype=torch.float32)


def _make_input(kind: str, S: int, C: int, batch: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(PROBE_SEED + seed)
    if kind == 'noise':
        return torch.rand(batch, C, S, S, generator=g)
    if kind == 'smooth':
        low = torch.rand(batch, C, 5, 5, generator=g)
        return F.interpolate(low, size=(S, S), mode='bilinear', align_corners=False)
    x = torch.full((batch, C, S, S), 0.5)                # 'impulse': a constant plus one bright pixel
    x[:, :, S // 2, S // 2] = 1.0
    return x


_INPUT_KINDS = ('noise', 'smooth', 'impulse')


def _call(m: nn.Module, x: torch.Tensor):
    with torch.random.fork_rng(devices=[]):               # the user's random stream is left as it was
        torch.default_generator.manual_seed(PROBE_SEED)   # same dropout masks for every call
        return m(x)


def _channel_candidates(module: nn.Module) -> List[int]:
    first = next((c.in_channels for c in module.modules() if isinstance(c, (nn.Conv1d, nn.Conv2d, nn.Conv3d))), None)
    out = [first] if first else []
    return out + [c for c in (3, 1, 4) if c not in out]


def _find_channels(m: nn.Module):
    for C in _channel_candidates(m):
        try:
            with torch.no_grad():
                y = _call(m, _make_input('noise', 33, C))
        except Exception:
            continue
        if isinstance(y, torch.Tensor) and y.dim() == 4 and y.shape[0] == 1:
            return C, y
    return None


def _support(m: nn.Module, x: torch.Tensor):
    """Chebyshev radius (input pixels) of the support of the centre output pixel; None if it has none."""
    S = x.shape[-1]
    xg = x.clone().requires_grad_(True)
    y = _call(m, xg)
    if not (isinstance(y, torch.Tensor) and y.dim() == 4 and y.requires_grad):
        return None
    g = torch.Generator().manual_seed(PROBE_SEED + 1)
    cy, cx = y.shape[2] // 2, y.shape[3] // 2
    w = torch.rand(y.shape[1], generator=g) + 0.5
    (y[0, :, cy, cx] * w).sum().backward()
    if xg.grad is None:
        return None
    gr = xg.grad[0]
    nz = ((gr != 0) | torch.isnan(gr)).any(0)
    if not nz.any():
        return None
    c_in = int(round((cy + 0.5) * S / y.shape[2] - 0.5))
    ys, xs = torch.nonzero(nz, as_tuple=True)
    return int(torch.maximum((ys - c_in).abs(), (xs - c_in).abs()).max())


def _jittered(m: nn.Module) -> nn.Module:
    j = copy.deepcopy(m)
    g = torch.Generator().manual_seed(PROBE_SEED + 2)
    with torch.no_grad():
        for p in j.parameters():
            p.add_(PROBE_JITTER * torch.randn(p.shape, generator=g) * (p.abs().mean() + 1.0))
    return j


def _perturb_support(m: nn.Module, x: torch.Tensor) -> int:
    """Largest ring radius whose perturbation changes the centre output pixel (0 if none does)."""
    S = x.shape[-1]
    with torch.no_grad():
        y0 = _call(m, x)
        cy, cx = y0.shape[2] // 2, y0.shape[3] // 2
        c = int(round((cy + 0.5) * S / y0.shape[2] - 0.5))
        idx = torch.arange(S)
        dist = torch.maximum((idx.view(-1, 1) - c).abs(), (idx.view(1, -1) - c).abs())
        g = torch.Generator().manual_seed(PROBE_SEED + 3)
        found = 0
        for r in range(0, S // 2 + 1):
            ring = dist == r
            if not ring.any():
                break
            xp = x.clone()
            xp[0, :, ring] += torch.rand(x.shape[1], int(ring.sum()), generator=g) + 0.25
            y = _call(m, xp)
            if not torch.equal(y[0, :, cy, cx], y0[0, :, cy, cx]):
                found = r
    return found


def _radius(m: nn.Module, mj: nn.Module, x: torch.Tensor) -> int:
    """Gradient support of the stage and of its jittered-weight copy (a zero-initialised layer has no gradient
    until its weights move), whichever reaches further; perturbation probe when neither has a gradient."""
    found = [r for r in (_support(m, x), _support(mj, x)) if r is not None]
    return max(found) if found else _perturb_support(m, x)


def probe_stage(module: nn.Module) -> Optional[Dict[str, Any]]:
    """Measure the caps of a stage called as ``forward(x)``. CPU, float32, fixed seed, at most 65 x 65.

    * receptive_field: gradient support of the centre output pixel at 33 x 33 and 65 x 65, maximum over a
      noise, a smooth and a constant-plus-impulse input (perturbation probe when the gradient is zero or absent,
      jittered-weight copy for zero-initialised layers). Support that reaches the border of the 65 x 65 image,
      or that grows with the image size, marks the stage global.
    * batch_independent: output[0] of (x0, x1) equals output[0] of (x0, x1').
    * padding_safe: an image padded with 0, 1e6 or NaN gives the same valid region, equal to the stage run on
      the unpadded image alone, and the gradient into the padding is exactly zero.

    Returns None when the stage cannot run on a plain tensor. Deterministic.
    """
    with torch.enable_grad():
        m = _cpu_copy(module)
        found = _find_channels(m)
        if found is None:
            return None
        C, y = found
        scale = y.shape[-1] / 33
        mj = _jittered(m)
        radii = {}
        for S in PROBE_SIZES:
            radii[S] = max(_radius(m, mj, _make_input(k, S, C, seed=i)) for i, k in enumerate(_INPUT_KINDS))
        r33, r65 = radii[33], radii[65]
        glob = r65 >= PROBE_SIZES[1] // 2 - 1 or (r33 <= 13 and r65 > r33)
        out = {'in_channels': C, 'out_channels': int(y.shape[1]), 'scale': float(scale),
               'receptive_field': r65, 'global_stage': bool(glob)}
        out['batch_independent'] = _batch_independent(m, C) and _batch_independent(mj, C)
        out['padding_safe'], out['padding_reason'] = _padding_safe(m, C, scale)
        if out['padding_safe']:
            out['padding_safe'], out['padding_reason'] = _padding_safe(mj, C, scale)
        return out


def _batch_independent(m: nn.Module, C: int) -> bool:
    with torch.no_grad():
        x0, x1, x2 = (_make_input('noise', 33, C, seed=s) for s in (10, 11, 12))
        a = _call(m, torch.cat([x0, x1]))
        b = _call(m, torch.cat([x0, x2]))
    return bool(torch.allclose(a[0], b[0], rtol=1e-5, atol=1e-7, equal_nan=True))


def _padding_safe(m: nn.Module, C: int, scale: float):
    if scale not in (1.0,) and not (scale > 1 and float(scale).is_integer()):
        return False, f"output scale {scale}"
    h = w = 24
    P = 40
    s = int(scale)
    valid = _make_input('noise', h, C, seed=20)
    with torch.no_grad():
        alone = _call(m, valid)
    for fill in (0.0, 1e6, float('nan')):
        x = torch.full((1, C, P, P), fill)
        x[:, :, :h, :w] = valid
        xg = x.clone().requires_grad_(True)
        y = _call(m, xg)
        if y.shape[-1] != P * s:
            return False, 'output size changes'
        got = y[:, :, :h * s, :w * s]
        if not torch.equal(got.detach(), alone):
            return False, f"valid region differs from the stage run alone (padding = {fill})"
        if y.requires_grad:
            got.sum().backward()
            gp = xg.grad.clone()
            gp[:, :, :h, :w] = 0
            if (gp != 0).any():
                return False, "gradient reaches the padding"
    return True, None
