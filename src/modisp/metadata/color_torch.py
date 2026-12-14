"""Differentiable twin of ``color_spec`` in torch float64.

``color_spec`` (exact, numpy) supplies every value the pipeline renders with. This module computes
the same quantities from tensors so gradients reach the raw color tags (AsShotNeutral, ColorMatrix,
ForwardMatrix, CameraCalibration, AnalogBalance, ReductionMatrix, AsShotWhiteXY).
A learnable field's derived values combine them as ``exact + (twin - twin.detach())``, so the render does
not change when a color tag is learnable.

Gradients where the DNG SDK is not smooth:

- ``sdk_round`` (matrices rounded to 1e-4, neutrals to 1e-6): identity gradient.
- branches (temperature outside the profile range, the 0.99..1.01 ColorMatrix normalization, which
  pair member to interpolate): decided on the current values, then differentiated as written.
- scene white solve (``ColorSpec.neutral_to_xy``): implicit gradient at the fixed point.
- triple-illuminant profiles (DNG 1.6): the three blend weights are held constant.
"""

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from . import color_spec as cs
from .derived import compute_matrix_from_pcs_prophoto, kTempTable

F64 = torch.float64

_PCS = torch.tensor(cs.PCS_XYZ, dtype=F64)
_D50 = torch.tensor(cs.D50_XY, dtype=F64)
_BRADFORD = torch.tensor([[0.8951, 0.2664, -0.1614],
                          [-0.7502, 1.7135, 0.0367],
                          [0.0389, -0.0685, 1.0296]], dtype=F64)
_PCS_TO_PROPHOTO = torch.tensor(compute_matrix_from_pcs_prophoto(), dtype=F64)


def as_tensor(v, cols: int = 3) -> Optional[torch.Tensor]:
    """Tag value (list / Fraction / array / tensor) as a float64 (rows, cols) tensor, or None."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        a = v.to(F64).reshape(-1)
    else:
        m = cs._matrix(v, cols=1)
        if m is None:
            return None
        a = torch.from_numpy(m.reshape(-1))
    if a.numel() == 0 or a.numel() % cols:
        return None
    return a.reshape(-1, cols)


def as_vector(v) -> Optional[torch.Tensor]:
    """Per-channel value as a float64 (n,) tensor, or None."""
    m = as_tensor(v, cols=1)
    return None if m is None else m.reshape(-1)


def round_ste(a: torch.Tensor, factor: float) -> torch.Tensor:
    """``sdk_round`` forward, identity backward."""
    t = a.detach() * factor
    r = torch.trunc(torch.where(t > 0.0, t + 0.5, t - 0.5)) * (1.0 / factor)
    return a + (r - a.detach())


def _bounded(x, lo=None, hi=None):
    """``bounded`` from the stage kernels, imported when first called (the metadata package loads first)."""
    from ..modules.kernels.differentiable_ops import bounded
    return bounded(x, lo, hi)


def xy_to_xyz(xy: torch.Tensor) -> torch.Tensor:
    """XYtoXYZ with the SDK's pins."""
    x = _bounded(xy[0], 0.000001, 0.999999)
    y = _bounded(xy[1], 0.000001, 0.999999)
    if float((x + y).detach()) > 0.999999:
        s = 0.999999 / (x + y)
        x, y = x * s, y * s
    return torch.stack([x / y, torch.ones_like(x), (1.0 - x - y) / y])


def xyz_to_xy(v: torch.Tensor) -> torch.Tensor:
    total = v[0] + v[1] + v[2]
    if float(total.detach()) > 0.0:
        return v[:2] / total
    return _D50.to(v.device)


def sdk_invert(a: torch.Tensor, hint: Optional[torch.Tensor] = None) -> torch.Tensor:
    if hint is not None and a.shape[0] != a.shape[1] and a.shape[0] == hint.shape[1] and a.shape[1] == hint.shape[0]:
        return torch.linalg.inv(hint @ a) @ hint
    if a.shape[0] == a.shape[1]:
        return torch.linalg.inv(a)
    b = a.T
    return torch.linalg.inv(b @ a) @ b


def map_white_matrix(white1: torch.Tensor, white2: torch.Tensor) -> torch.Tensor:
    w1 = _bounded(_BRADFORD @ xy_to_xyz(white1), 0.0)
    w2 = _bounded(_BRADFORD @ xy_to_xyz(white2), 0.0)
    ratio = torch.where(w1 > 0.0, w2 / torch.where(w1 > 0.0, w1, torch.ones_like(w1)), torch.full_like(w1, 10.0))
    return torch.linalg.inv(_BRADFORD) @ torch.diag(_bounded(ratio, 0.1, 10.0)) @ _BRADFORD


def normalize_color_matrix(m: torch.Tensor) -> torch.Tensor:
    coord = m @ _PCS
    max_coord = coord.max()
    mc = float(max_coord.detach())
    if mc > 0.0 and (mc < 0.99 or mc > 1.01):
        m = m * (1.0 / max_coord)
    return round_ste(m, 10000)


def normalize_forward_matrix(m: torch.Tensor) -> torch.Tensor:
    xyz = m @ torch.ones(m.shape[1], dtype=F64)
    return (_PCS / xyz).unsqueeze(1) * m


def xy_to_temperature(xy: torch.Tensor) -> torch.Tensor:
    """Temperature part of ``derived.xy_to_temp_tint``. The locus segment is picked on the values, then
    the interpolation is differentiated. Returns 0 for a white off the table, like the numpy version."""
    x, y = xy[0], xy[1]
    denom = 1.5 - x + 6.0 * y
    u = 2.0 * x / denom
    v = 3.0 * y / denom
    uf, vf = float(u.detach()), float(v.detach())
    last_dt = 0.0
    for idx in range(1, len(kTempTable)):
        e = kTempTable[idx]
        norm = (1.0 + e.t * e.t) ** 0.5
        du, dv = 1.0 / norm, e.t / norm
        dt_f = -(uf - e.u) * dv + (vf - e.v) * du
        if dt_f <= 0.0 or idx == len(kTempTable) - 1:
            dt = -(-(u - e.u) * dv + (v - e.v) * du)
            dt = _bounded(dt, 0.0)
            f = torch.zeros_like(u) if idx == 1 else dt / (last_dt + dt)
            r = kTempTable[idx - 1].r * f + e.r * (1.0 - f)
            return 1e6 / r
        last_dt = -(u - e.u) * dv + (v - e.v) * du
    return torch.zeros_like(x)


def _temperature_weight(white: torch.Tensor, t1: float, t2: float) -> torch.Tensor:
    t = xy_to_temperature(white)
    tf = float(t.detach())
    if tf <= t1:
        return torch.ones_like(t)
    if tf >= t2:
        return torch.zeros_like(t)
    return (1.0 / t - 1.0 / t2) / (1.0 / t1 - 1.0 / t2)


class ColorSpecT:
    """``color_spec.ColorSpec`` on tensors. ``ref`` is the numpy spec of the same values; branches,
    illuminant temperatures and lights come from it."""

    def __init__(self, md: Dict[str, Any], ref: cs.ColorSpec):
        self.ref = ref
        n = ref.channels
        cm1 = normalize_color_matrix(as_tensor(md.get('color_matrix_1')))
        cm2 = as_tensor(md.get('color_matrix_2'))
        cm2 = normalize_color_matrix(cm2) if cm2 is not None and cm2.shape == cm1.shape else None

        def fwd(key):
            m = as_tensor(md.get(key), cols=n)
            return round_ste(m, 10000) if m is not None and m.shape == (3, n) else None

        fm1, fm2, fm3 = fwd('forward_matrix_1'), fwd('forward_matrix_2'), fwd('forward_matrix_3')
        rm1, rm2 = fwd('reduction_matrix_1'), fwd('reduction_matrix_2')
        cm3 = as_tensor(md.get('color_matrix_3'))
        cm3 = normalize_color_matrix(cm3) if cm3 is not None and cm3.shape == cm1.shape else None

        eye = torch.eye(n, dtype=F64)
        cc = [eye, eye, eye]
        if cs._signature(md.get('camera_calibration_signature')) == cs._signature(md.get('profile_calibration_signature')):
            for i, key in enumerate(('camera_calibration_1', 'camera_calibration_2', 'camera_calibration_3')):
                m = as_tensor(md.get(key), cols=n)
                if m is not None and m.shape == (n, n):
                    cc[i] = m
        cc1, cc2, cc3 = cc

        ab = torch.ones(n, dtype=F64)
        b = as_vector(md.get('analog_balance'))
        if b is not None:
            b = b[:n]
            if b.numel() == n and float(b.min().detach()) > 0.0:
                ab = round_ste(b * (1.0 / b.min()), 1000000.0)
        self.analog_balance = torch.diag(ab)

        if fm1 is not None:
            fm1 = normalize_forward_matrix(fm1)
        cm1 = self.analog_balance @ cc1 @ cm1
        if ref.num_illuminants == 1:
            cm2, fm2, rm2, cc2 = cm1, fm1, rm1, cc1
        elif ref.num_illuminants == 3:
            if fm2 is not None:
                fm2 = normalize_forward_matrix(fm2)
            if fm3 is not None:
                fm3 = normalize_forward_matrix(fm3)
            cm2 = self.analog_balance @ cc2 @ cm2
            cm3 = self.analog_balance @ cc3 @ cm3
        else:
            if fm2 is not None:
                fm2 = normalize_forward_matrix(fm2)
            cm2 = self.analog_balance @ cc2 @ cm2
            t1, t2 = ref.profile_temperatures
            if t1 > t2:
                cm1, cm2 = cm2, cm1
                fm1, fm2 = fm2, fm1
                rm1, rm2 = rm2, rm1
                cc1, cc2 = cc2, cc1
        self.t1, self.t2 = ref.t1, ref.t2
        self.cm = (cm1, cm2, cm3)
        self.fm = (fm1, fm2, fm3)
        self.rm = (rm1, rm2, None)
        self.cc = (cc1, cc2, cc3)

    @staticmethod
    def _interp(pair, g: torch.Tensor):
        a, b = pair
        if a is not None and b is not None:
            gf = float(g.detach())
            return a if gf >= 1.0 else (b if gf <= 0.0 else g * a + (1.0 - g) * b)
        return a if a is not None else b

    def find_xyz_to_camera(self, white: torch.Tensor, cm=None):
        cm = self.cm if cm is None else cm
        if self.ref.num_illuminants == 3:
            w = cs.triple_illuminant_weights(tuple(white.detach().tolist()), *self.ref.lights)

            def blend(t):
                if any(m is None for m in t):
                    return None
                return w[0] * t[0] + w[1] * t[1] + w[2] * t[2]
            return blend(cm), blend(self.fm), None, blend(self.cc)
        g = _temperature_weight(white, self.t1, self.t2)
        return (self._interp(cm[:2], g), self._interp(self.fm[:2], g),
                self._interp(self.rm[:2], g), self._interp(self.cc[:2], g))

    def neutral_to_xy(self, neutral: torch.Tensor) -> torch.Tensor:
        """Scene white of ``neutral`` (``ColorSpec.neutral_to_xy``).

        If the iteration converges (the usual case) the result is a fixed point and the backward uses
        the implicit-function theorem. Some profiles oscillate for all 30 iterations; the SDK then
        returns the mean of the last two iterates (not a fixed point), so the 30 iterations are
        unrolled instead.
        """
        converged = _white_solve_converges(self.ref, neutral.detach().cpu().numpy())
        if not converged:
            last = _D50.clone()
            for p in range(30):
                nxt = xyz_to_xy(sdk_invert(self.find_xyz_to_camera(last)[0]) @ neutral)
                if p == 29:
                    nxt = (last + nxt) * 0.5
                last = nxt
            return last
        white = torch.tensor(self.ref.neutral_to_xy(neutral.detach().cpu().numpy()), dtype=F64)
        cms = [m for m in self.cm if m is not None]
        return _ImplicitWhite.apply(self, white, neutral, *cms)

    def set_white_xy(self, white: torch.Tensor):
        cm, fm, rm, cc = self.find_xyz_to_camera(white)
        cw = cm @ xy_to_xyz(white)
        cw = _bounded(cw * (1.0 / cw.max()), 0.001, 1.0)
        pcs_to_camera = cm @ map_white_matrix(_D50, white)
        pcs_to_camera = (1.0 / (pcs_to_camera @ _PCS).max()) * pcs_to_camera
        if fm is not None:
            itr = sdk_invert(self.analog_balance @ cc)
            ref = itr @ cw
            camera_to_pcs = fm @ torch.diag(1.0 / ref) @ itr
        else:
            camera_to_pcs = sdk_invert(pcs_to_camera, rm)
        return cw, camera_to_pcs


def _white_solve_converges(spec: cs.ColorSpec, neutral: np.ndarray) -> bool:
    """Whether ``ColorSpec.neutral_to_xy`` converges before its last iteration (same steps)."""
    neutral = np.asarray(neutral, dtype=np.float64)
    last = cs.D50_XY
    for p in range(29):
        cm = spec.find_xyz_to_camera(last)[0]
        nxt = cs.xyz_to_xy(cs.sdk_invert(cm) @ neutral)
        if abs(nxt[0] - last[0]) + abs(nxt[1] - last[1]) < 0.0000001:
            return True
        last = nxt
    cm = spec.find_xyz_to_camera(last)[0]
    nxt = cs.xyz_to_xy(cs.sdk_invert(cm) @ neutral)
    return abs(nxt[0] - last[0]) + abs(nxt[1] - last[1]) < 0.0000001


class _ImplicitWhite(torch.autograd.Function):
    """xy* with xy* = F(xy*, neutral, cm...), F(xy) = XYZtoXY(inv(FindXYZtoCamera(xy)) @ neutral).

    Backward: v^T dxy*/dtheta = w^T dF/dtheta with (I - dF/dxy)^T w = v, all at the converged point.
    """

    @staticmethod
    def forward(ctx, spec, white, neutral, *cms):
        ctx.spec = spec
        ctx.save_for_backward(white, neutral, *cms)
        return white.clone()

    @staticmethod
    def backward(ctx, grad_white):
        white, neutral, *cms = ctx.saved_tensors
        spec = ctx.spec
        with torch.enable_grad():
            xy = white.detach().requires_grad_(True)
            n = neutral.detach().requires_grad_(True)
            leaves = [m.detach().requires_grad_(True) for m in cms]
            it = iter(leaves)
            cm = tuple(None if m is None else next(it) for m in spec.cm)
            out = xyz_to_xy(sdk_invert(spec.find_xyz_to_camera(xy, cm)[0]) @ n)
            rows = []
            for k in range(2):
                g, = torch.autograd.grad(out[k], xy, retain_graph=True, allow_unused=True)
                rows.append(torch.zeros_like(xy) if g is None else g)
            jac = torch.stack(rows)
            w = torch.linalg.solve((torch.eye(2, dtype=F64) - jac).T, grad_white)
            grads = torch.autograd.grad(out, [n, *leaves], grad_outputs=w, allow_unused=True)
        grads = [torch.zeros_like(t) if g is None else g for g, t in zip(grads, [n, *leaves])]
        return (None, None, *grads)


def compute_color_spec_torch(md: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Differentiable outputs of ``color_spec.compute_color_spec`` for one image.

    ``md``: raw tag values; float64 tensors among them receive gradients. ``ref``: the exact
    ``compute_color_spec`` result for the same values. Returns float64 tensors for scene_white_xy, hue_sat_map_weight,
    camera_neutral, camera_to_xyz_matrix and camera_to_rgb_matrix (stacked pair, (2, 3, n)).
    """
    if md.get('color_matrix_1') is None:
        return {}
    spec_np = cs.ColorSpec(*(_numpy(md.get(k)) for k in (
        'color_matrix_1', 'color_matrix_2', 'forward_matrix_1', 'forward_matrix_2',
        'reduction_matrix_1', 'reduction_matrix_2', 'camera_calibration_1', 'camera_calibration_2',
        'analog_balance', 'calibration_illuminant_1', 'calibration_illuminant_2',
        'camera_calibration_signature', 'profile_calibration_signature', 'color_matrix_3',
        'forward_matrix_3', 'camera_calibration_3', 'calibration_illuminant_3')),
        md.get('illuminant_data') or (None, None, None))
    spec = ColorSpecT(md, spec_np)
    white = _resolve_white(spec, md.get('as_shot_neutral'), md.get('as_shot_white_xy'))
    cw, camera_to_pcs = spec.set_white_xy(white)
    out = {
        'scene_white_xy': white,
        'hue_sat_map_weight': _hue_sat_weight(white, md),
        'camera_neutral': cw,
        'camera_to_xyz_matrix': camera_to_pcs,
        'camera_to_rgb_matrix': torch.stack([camera_to_pcs, _PCS_TO_PROPHOTO @ camera_to_pcs]),
    }
    return out


def _numpy(v):
    """Detached host value for the numpy ColorSpec, which reads tags with float()."""
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().to(F64).numpy().reshape(-1)
    return v


def _resolve_white(spec: ColorSpecT, as_shot_neutral, as_shot_white_xy) -> torch.Tensor:
    n_ch = spec.ref.channels
    if as_shot_neutral is not None:
        n = as_vector(as_shot_neutral)[:n_ch]
        if n.numel() == n_ch and float(n.max().detach()) > 0.0:
            return spec.neutral_to_xy(round_ste(n * (1.0 / n.max()), 1000000.0))
    if as_shot_white_xy is not None:
        w = as_vector(as_shot_white_xy)
        if w.numel() >= 2 and float(w[0].detach()) > 0.0 and float(w[1].detach()) > 0.0:
            return round_ste(w[:2], 1000000.0)
    return torch.tensor(cs.D55_XY, dtype=F64)


def _hue_sat_weight(white: torch.Tensor, md: Dict[str, Any]) -> torch.Tensor:
    d = md.get('illuminant_data') or (None, None, None)
    t1 = cs.illuminant_temperature(md.get('calibration_illuminant_1'), d[0])
    t2 = cs.illuminant_temperature(md.get('calibration_illuminant_2'), d[1])
    if t1 <= 0.0 or t2 <= 0.0 or t1 == t2:
        return torch.ones((), dtype=F64)
    rev = t1 > t2
    if rev:
        t1, t2 = t2, t1
    g = _temperature_weight(white, t1, t2)
    return 1.0 - g if rev else g
