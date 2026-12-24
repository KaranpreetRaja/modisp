"""Learnable metadata: which fields can require grad, how the gradient flows, and the derivations
recomputed when a field changes.

    meta = modisp.read_metadata("img.dng")
    fit = meta.learnable("as_shot_neutral", "exposure")    # LearnableMetadata (nn.Module), float64
    opt = torch.optim.Adam(fit.parameters(), lr=1e-2)
    loss = mse(pipe(raw, fit), target); loss.backward(); opt.step()
    fitted = fit.freeze()                                    # a plain Metadata, values kept

Source fields are read from the DNG (``as_shot_neutral``, ``color_matrix_1``, ...) or set by the user
(``exposure``). Derived fields (``camera_to_rgb_matrix``, ``camera_neutral``, ...) are computed from them
(``DERIVATIONS`` below, ``requires`` in ``FIELD_REGISTRY``). Learning a source field recomputes its
derived fields; learning a derived field makes it a leaf. Learning a field together with one of its
derived fields is an error. A derived field's value always comes from the exact numpy derivation; a
torch twin (``color_torch``) only adds the gradient.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .fields import (FIELD_REGISTRY, _EXPOSURE_CURVE_PROVIDES, _EXPOSURE_CURVE_REQUIRES, _WHITE_POINT_REQUIRES,
                     calibrated_color_matrices)


def _bounded(x, lo=None, hi=None):
    """``bounded`` from the stage kernels, imported when first called (the metadata package loads first)."""
    from ..modules.kernels.differentiable_ops import bounded
    return bounded(x, lo, hi)


@dataclass(frozen=True)
class Derivation:
    """Derived fields computed from source fields, exactly (numpy) and differentiably (torch)."""
    name: str
    sources: Tuple[str, ...]          # fields read (host dict keys)
    outputs: Tuple[str, ...]          # fields written
    essential: Tuple[str, ...]        # host keys that must be present to recompute at all
    exact: Callable[[Dict[str, Any]], Dict[str, Any]]
    torch: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, torch.Tensor]]


def _color_exact(host: Dict[str, Any]) -> Dict[str, Any]:
    from .color_spec import compute_color_spec
    return compute_color_spec({k: host.get(k) for k in _WHITE_POINT_REQUIRES})


def _color_torch(md: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    from .color_torch import compute_color_spec_torch
    return compute_color_spec_torch({k: md.get(k) for k in _WHITE_POINT_REQUIRES}, ref)


def _xyz_half(m):
    """The first matrix of the (2, 3, planes) camera_to_rgb_matrix pair, flat."""
    a = m.reshape(2, -1)[0] if isinstance(m, torch.Tensor) else np.asarray(m, dtype=np.float64).reshape(2, -1)[0]
    return a


def _xyz_half_exact(host: Dict[str, Any]) -> Dict[str, Any]:
    return {'camera_to_xyz_matrix': _xyz_half(host['camera_to_rgb_matrix'])}


def _xyz_half_torch(md: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {'camera_to_xyz_matrix': _xyz_half(md['camera_to_rgb_matrix'])}


_EXPOSURE_SOURCES = _EXPOSURE_CURVE_REQUIRES
_EXPOSURE_OUTPUTS = _EXPOSURE_CURVE_PROVIDES


def _scalar(v, default=0.0):
    if v is None:
        return default
    if isinstance(v, torch.Tensor):
        return float(v.detach().reshape(-1)[0]) if v.numel() else default
    if isinstance(v, (list, tuple, np.ndarray)):
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        return float(a[0]) if a.size else default
    return float(v)


def _exposure_host(host: Dict[str, Any]) -> Dict[str, Any]:
    """Inputs of derived.calculate_exposure_curve_params, built from a host dict as fields.py does."""
    return {
        'baseline_exposure': _scalar(host.get('baseline_exposure')),
        'baseline_exposure_offset': _scalar(host.get('baseline_exposure_offset')),
        'exposure': _scalar(host.get('exposure')),
        'shadow_scale': _scalar(host.get('shadow_scale'), 1.0),
        'support_overrange': host.get('support_overrange', False),
        'colorimetric_reference': host.get('colorimetric_reference', 0),
        'default_black_render': host.get('default_black_render'),
        'black_level': host.get('black_level'),
        'white_level': host.get('white_level'),
        'cfa_pattern': host.get('cfa_pattern'),
    }


def _exposure_exact(host: Dict[str, Any]) -> Dict[str, Any]:
    from .derived import calculate_exposure_curve_params
    parms: Dict[str, Any] = {}
    calculate_exposure_curve_params(_exposure_host(host), parms)
    return {k: parms[k] for k in _EXPOSURE_OUTPUTS}


def _exposure_torch(md: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """derived.calculate_exposure_curve_params on tensors (same min/max, branches on the values)."""
    f64 = torch.float64

    def t(key, default=0.0):
        v = md.get(key)
        if isinstance(v, torch.Tensor):
            return v.to(f64).reshape(-1)[0]
        return torch.tensor(_scalar(v, default), dtype=f64)

    tag, offset, user = t('baseline_exposure'), t('baseline_exposure_offset'), t('exposure')
    shadow_scale = t('shadow_scale', 1.0)
    from .derived import detect_samples_per_pixel
    host = _exposure_host(md)
    if detect_samples_per_pixel(host) > 1:
        stage3_gain = torch.pow(torch.tensor(2.0, dtype=f64), tag)
        baseline = tag + offset - tag
    else:
        stage3_gain = torch.ones((), dtype=f64)
        baseline = tag + offset
    total = user + baseline
    white = 1.0 / torch.pow(torch.tensor(2.0, dtype=f64), _bounded(total, 0.0))
    black = ref['shadows'] * shadow_scale * stage3_gain * 0.001
    black = torch.minimum(black, 0.99 * white)
    slope = 1.0 / (white - black) if float(white.detach()) > float(black.detach()) else torch.ones((), dtype=f64)
    if float(slope.detach()) > 0:
        radius = torch.minimum(0.5 * black, (1.0 / 16.0) / slope)
    else:
        radius = torch.zeros((), dtype=f64)
    qscale = slope / (4.0 * radius) if float(radius.detach()) > 0.0 else torch.zeros((), dtype=f64)
    return {'render_baseline_exposure': baseline, '_stage3_gain': stage3_gain, '_exposure_ramp_white': white,
            '_exposure_ramp_black': black, '_exposure_ramp_slope': slope, '_exposure_ramp_radius': radius,
            '_exposure_ramp_qscale': qscale, 'total_exposure_ev': total}


_CALIBRATED_SOURCES = ('color_matrix_1', 'color_matrix_2', 'camera_calibration_1', 'camera_calibration_2')
_CALIBRATED_OUTPUTS = ('calibrated_color_matrix_1', 'calibrated_color_matrix_2')


def _calibrated_exact(host: Dict[str, Any]) -> Dict[str, Any]:
    return dict(zip(_CALIBRATED_OUTPUTS, calibrated_color_matrices(*(host.get(k) for k in _CALIBRATED_SOURCES))))


def _calibrated_torch(md: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """CameraCalibrationN @ ColorMatrixN on tensors (ColorMatrixN alone without a calibration)."""
    out = {}
    for i, name in enumerate(_CALIBRATED_OUTPUTS, start=1):
        cm, cc = _f64(md.get(f'color_matrix_{i}')), _f64(md.get(f'camera_calibration_{i}'))
        if cm is None:
            continue
        if cc is None:
            out[name] = cm
            continue
        k = int(round(cc.numel() ** 0.5))
        out[name] = (cc.reshape(k, k) @ cm.reshape(-1, 3)).reshape(-1)
    return out


def _f64(v) -> Optional[torch.Tensor]:
    """A host value (Fractions, list, array, tensor) as a flat float64 tensor, or None."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.to(torch.float64).reshape(-1)
    return torch.tensor([float(x) for x in np.asarray(v, dtype=object).reshape(-1)], dtype=torch.float64)


DERIVATIONS: Tuple[Derivation, ...] = (
    Derivation('color', _WHITE_POINT_REQUIRES, tuple(FIELD_REGISTRY['camera_to_rgb_matrix'].provides),
               ('color_matrix_1',), _color_exact, _color_torch),
    Derivation('xyz_half', ('camera_to_rgb_matrix',), ('camera_to_xyz_matrix',),
               (), _xyz_half_exact, _xyz_half_torch),
    Derivation('calibrated', _CALIBRATED_SOURCES, _CALIBRATED_OUTPUTS,
               ('color_matrix_1',), _calibrated_exact, _calibrated_torch),
    Derivation('exposure', _EXPOSURE_SOURCES, _EXPOSURE_OUTPUTS,
               ('baseline_exposure',), _exposure_exact, _exposure_torch),
)


def derivations_reading(name: str) -> List[Derivation]:
    return [d for d in DERIVATIONS if name in d.sources]


def derived_of(name: str) -> FrozenSet[str]:
    """Every field recomputed when ``name`` changes (transitively)."""
    out, todo = set(), [name]
    while todo:
        for d in derivations_reading(todo.pop()):
            for o in d.outputs:
                if o not in out and o != name:
                    out.add(o)
                    todo.append(o)
    return frozenset(out)


def derivation_of(name: str) -> Optional[Derivation]:
    """The derivation that computes ``name``, or None for a source field."""
    for d in DERIVATIONS:
        if name in d.outputs:
            return d
    return None


@dataclass(frozen=True)
class LearnableField:
    kind: str           # 'source' | 'derived' | 'table' | 'opcode'
    gradient: str       # how the gradient reaches the render
    forward: str        # exactness of the forward


_EXACT = "exact (numpy reference computation), bit-identical to the file render at the initial value"
_COLOR = ("torch float64 twin of the DNG colour specification (sdk_round: identity gradient; scene-white solve: "
          "implicit-function theorem, unrolled when the reference implementation's iteration does not converge) -> "
          "camera_to_xyz/rgb_matrix, camera_neutral (clip point), hue_sat_map_weight (HueSatMap blend)")

LEARNABLE_FIELDS: Dict[str, LearnableField] = {
    # colour source fields (the 'color' derivation)
    'as_shot_neutral': LearnableField('source', _COLOR, _EXACT),
    'as_shot_white_xy': LearnableField('source', _COLOR + "; only used when AsShotNeutral is absent", _EXACT),
    'color_matrix_1': LearnableField('source', _COLOR, _EXACT),
    'color_matrix_2': LearnableField('source', _COLOR, _EXACT),
    'color_matrix_3': LearnableField('source', _COLOR + "; triple-illuminant weights held constant", _EXACT),
    'forward_matrix_1': LearnableField('source', _COLOR, _EXACT),
    'forward_matrix_2': LearnableField('source', _COLOR, _EXACT),
    'forward_matrix_3': LearnableField('source', _COLOR + "; triple-illuminant weights held constant", _EXACT),
    'camera_calibration_1': LearnableField('source', _COLOR + "; only when the calibration signatures match", _EXACT),
    'camera_calibration_2': LearnableField('source', _COLOR + "; only when the calibration signatures match", _EXACT),
    'camera_calibration_3': LearnableField('source', _COLOR + "; only when the calibration signatures match", _EXACT),
    'analog_balance': LearnableField('source', _COLOR, _EXACT),
    'reduction_matrix_1': LearnableField('source', _COLOR + "; used only without forward matrices", _EXACT),
    'reduction_matrix_2': LearnableField('source', _COLOR + "; used only without forward matrices", _EXACT),
    # colour derived fields (leaves)
    'camera_to_rgb_matrix': LearnableField('derived', "white balance matrix (pair [XYZ, ProPhoto]); the XYZ half is "
                                           "copied to camera_to_xyz_matrix, the ProPhoto half is read by "
                                           "camera_to_xyz(matrix_space='prophoto')", "leaf"),
    'camera_to_xyz_matrix': LearnableField('derived', "white balance matrix of the XYZ output space", "leaf"),
    'camera_neutral': LearnableField('derived', "white balance clip point (min(x, neutral)): gradient where the clip "
                                     "is active (hard mode) or with the soft-mode slope", "leaf"),
    'hue_sat_map_weight': LearnableField('derived', "HueSatMap dual-illuminant blend weight "
                                         "(hsv_lut_1 * w + hsv_lut_2 * (1 - w))", "leaf"),
    # exposure (the 'exposure' derivation)
    'exposure': LearnableField('source', "user exposure (EV): exposure ramp (torch) and the exposure tone of the "
                               "tone table; max(0, total) in the ramp's white point by spec", _EXACT),
    'baseline_exposure': LearnableField('source', "-> render_baseline_exposure -> exposure ramp and tone table",
                                        _EXACT),
    'baseline_exposure_offset': LearnableField('source', "-> render_baseline_exposure -> exposure ramp and tone "
                                               "table", _EXACT),
    'shadow_scale': LearnableField('source', "exposure ramp black point", _EXACT),
    'render_baseline_exposure': LearnableField('derived', "exposure ramp and tone table (not ProfileGainTableMap's "
                                               "exposure weight, which reads it as a constant)", "leaf"),
    'shadows': LearnableField('derived', "exposure ramp black point", "leaf"),
    # tables read by stages (no derived fields)
    'profile_tone_curve': LearnableField('table', "C2 spline (slopes: exact tridiagonal solve, adjoint solve in "
                                         "the backward) evaluated into the tone table, then linear table lookup",
                                         _EXACT),
    'hsv_lut_1': LearnableField('table', "HueSatMap trilinear interpolation into the 8 corner entries", _EXACT),
    'hsv_lut_2': LearnableField('table', "HueSatMap trilinear interpolation into the 8 corner entries", _EXACT),
    'profile_lut': LearnableField('table', "LookTable trilinear interpolation into the 8 corner entries", _EXACT),
    'profile_gain_table_map': LearnableField('table', "the gain table: trilinear in (x, y, weight)", _EXACT),
    # opcode parameters
    'fix_vignette_radial': LearnableField('opcode', "(N, 7): k0..k4, cx, cy of the first FixVignetteRadial. The "
                                          "reference's 16-bit gain table is piecewise constant, so the gradient is the "
                                          "polynomial's at each pixel's continuous radius (identity backward)",
                                          _EXACT),
    'warp_rectilinear': LearnableField('opcode', "(N, S, 6): kr0..kr3, kt0, kt1 per coefficient set of the first "
                                       "WarpRectilinear. Source positions in torch float64 (exact); the binned "
                                       "bicubic resampler is piecewise constant in them, so the gradient is a "
                                       "(C1) bicubic sample of the input at those positions (identity backward)",
                                       _EXACT),
    'gain_map': LearnableField('opcode', "(N, K, rows, cols, planes): the gains of the K GainMap opcodes; the "
                               "reference interpolator is linear in them (exact gradient)", _EXACT),
}

NOT_LEARNABLE: Dict[str, str] = {
    'scene_white_xy': "not read by any stage; learn as_shot_neutral or as_shot_white_xy",
    'calibrated_color_matrix_1': "derived copy not read by the pipeline; learn color_matrix_1",
    'calibrated_color_matrix_2': "derived copy not read by the pipeline; learn color_matrix_2",
    'total_exposure_ev': "not read by any stage; learn exposure or render_baseline_exposure",
    'scene_gain': "applied at forward time; pass a tensor that requires grad (meta['scene_gain'] = t)",
    'cfa_pattern': "integer CFA layout", 'cfa_layout': "integer CFA layout",
    'cfa_repeat_pattern_dim': "integer dimensions", 'cfa_plane_color': "integer plane map",
    'orientation': "integer EXIF orientation", 'default_crop_origin': "crop rectangle (integer geometry)",
    'default_crop_size': "crop rectangle (integer geometry)", 'active_area': "integer rectangle",
    'masked_area': "integer rectangles", 'original_height': "image dimension", 'original_width': "image dimension",
    'calibration_illuminant_1': "illuminant code (integer)", 'calibration_illuminant_2': "illuminant code (integer)",
    'calibration_illuminant_3': "illuminant code (integer)",
    'color_channels': "integer", 'num_illuminants': "integer",
    'opcode_lists': "opcode structure; learn fix_vignette_radial, warp_rectilinear or gain_map",
    'rgb_tables': "RGBTables samples and masks; learn exposure, or replace the stage with a custom one",
    'linearization_table': "integer-indexed lookup table (exact fixed-point path); learn a later stage instead",
    'black_level': "the exact fixed-point linearization path is inference-only; learn exposure or a later stage instead",
    'white_level': "the exact fixed-point linearization path is inference-only; learn exposure or a later stage instead",
}


def check_learnable(name: str) -> None:
    if name in LEARNABLE_FIELDS:
        return
    if name in NOT_LEARNABLE:
        raise ValueError(f"metadata field '{name}' is not learnable: {NOT_LEARNABLE[name]}")
    raise ValueError(f"metadata field '{name}' is not learnable (see modisp.LEARNABLE_FIELDS for the list)")


def check_conflicts(names) -> None:
    """Raise if a field and one of its own derived fields are learnable together."""
    names = list(dict.fromkeys(names))
    for a in names:
        below = derived_of(a)
        for b in names:
            if b in below:
                raise ValueError(f"cannot learn '{a}' and '{b}' together: '{b}' is derived from '{a}' "
                                 f"(learning '{b}' makes it a leaf; learning '{a}' recomputes it)")


class LearnableMetadata(nn.Module):
    """Metadata whose learnable fields are parameters of this module; ``meta.learnable(...)`` makes one.

        fit = meta.learnable("as_shot_neutral", "exposure")
        opt = torch.optim.Adam(fit.parameters(), lr=1e-2)
        loss = mse(pipe(raw, fit, crop=c), target); loss.backward(); opt.step()
        fitted = fit.freeze()                 # a plain Metadata with the learned values

    Pipelines, ``modisp.render``, crops and ``graph_needed`` take it wherever they take a Metadata.
    ``fit.metadata`` is the live view: its fields read the parameters, and the fields derived from
    them are recomputed. ``fit.params`` holds the parameters (an ``nn.ParameterDict`` keyed by field).
    """

    def __init__(self, metadata):
        super().__init__()
        self.params = metadata._params
        self._meta = metadata

    @property
    def metadata(self):
        """The live Metadata (learnable fields read from the parameters)."""
        return self._meta

    def freeze(self):
        """A new plain Metadata with the current values; field shapes and dtypes as in the original."""
        return self._meta._frozen()

    def to(self, *args, **kwargs) -> 'LearnableMetadata':
        """Move the parameters (in place, as ``nn.Module.to``) and the metadata tensors.

        On MPS (no float64) float64 parameters become float32. A dtype alone casts the parameters.
        """
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is not None:
            super().to(dtype=dtype)
        if device is not None:
            self._meta = self._meta.to(device)
        return self

    def cpu(self) -> 'LearnableMetadata':
        return self.to('cpu')

    def cuda(self, device=None) -> 'LearnableMetadata':
        return self.to(torch.device('cuda') if device is None else torch.device('cuda', device)
                       if isinstance(device, int) else device)

    def __getitem__(self, key: str):
        return self._meta[key]

    def __contains__(self, key: str) -> bool:
        return key in self._meta

    @property
    def learnable_fields(self) -> List[str]:
        return list(self.params.keys())

    @property
    def requires_grad(self) -> bool:
        return self._meta.requires_grad

    @property
    def batch_size(self) -> int:
        return self._meta.batch_size

    @property
    def device(self) -> torch.device:
        return self._meta.device

    def extra_repr(self) -> str:
        return f"batch_size={self.batch_size}, fields={self.learnable_fields}"
