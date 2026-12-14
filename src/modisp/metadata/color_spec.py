"""Camera color specification: the DNG color-matrix procedure, following the DNG SDK.

From the raw color tags of a DNG, computes what the render uses to go from camera RGB
to linear ProPhoto RGB:

    white_xy        scene white (solved from CameraNeutral, else AsShotWhiteXY, else D55)
    camera_white    fCameraWhite: white-balance clip point in camera space
    camera_to_pcs   fCameraToPCS: camera -> XYZ D50
    hue_sat_g       HueSatMap interpolation weight (illuminant-1 weight, tag order)

The effective ColorMatrix is AnalogBalance * CameraCalibration * ColorMatrix, with
CameraCalibration applied only when Camera/ProfileCalibrationSignature match.
"""

from typing import Optional, Sequence

import numpy as np

D50_XY = (0.3457, 0.3585)
D55_XY = (0.3324, 0.3474)

# Illuminant code -> temperature (lsOther needs IlluminantData; unknown -> 0)
_ILLUMINANT_TEMPERATURE = {
    17: 2850.0, 3: 2850.0,                     # StandardLightA, Tungsten
    24: 3200.0,                                # ISOStudioTungsten
    23: 5000.0,                                # D50
    20: 5500.0, 1: 5500.0, 9: 5500.0, 4: 5500.0, 18: 5500.0,   # D55, Daylight, FineWeather, Flash, StdB
    21: 6500.0, 19: 6500.0, 10: 6500.0,        # D65, StdC, CloudyWeather
    22: 7500.0, 11: 7500.0,                    # D75, Shade
    12: (5700.0 + 7100.0) * 0.5,               # DaylightFluorescent
    13: (4600.0 + 5500.0) * 0.5,               # DayWhiteFluorescent
    14: (3800.0 + 4500.0) * 0.5, 2: (3800.0 + 4500.0) * 0.5,   # CoolWhiteFluorescent, Fluorescent
    15: (3250.0 + 3800.0) * 0.5,               # WhiteFluorescent
    16: (2600.0 + 3250.0) * 0.5,               # WarmWhiteFluorescent
}


LS_OTHER = 255

# Illuminant white points; lsOther uses IlluminantData
_ILLUMINANT_WHITE_XY = {
    17: (0.4476, 0.4074), 3: (0.4476, 0.4074),                  # StdA, Tungsten
    18: (0.348483, 0.351747),                                   # StdB
    19: (0.310061, 0.316150),                                   # StdC
    23: (0.3457, 0.3585),                                       # D50
    20: (0.3324, 0.3474), 1: (0.3324, 0.3474), 9: (0.3324, 0.3474), 4: (0.3324, 0.3474),
    21: (0.3127, 0.3290), 10: (0.3127, 0.3290),                 # D65, Cloudy
    22: (0.2990, 0.3149), 11: (0.2990, 0.3149),                 # D75, Shade
    12: (0.31310, 0.33727), 13: (0.34588, 0.35875), 14: (0.37417, 0.37281),
    2: (0.37208, 0.37529), 15: (0.40910, 0.39430), 16: (0.44018, 0.40329),
}


def _code(code):
    if isinstance(code, (list, tuple)):
        code = code[0] if code else None
    return None if code is None else int(code)


def illuminant_temperature(code, illuminant_data=None) -> float:
    """Illuminant code to temperature in K (0.0 for unknown codes).

    lsOther (255) uses the temperature of the profile's IlluminantData white, 0.0 without it
    (the DNG SDK rejects such a profile).
    """
    code = _code(code)
    if code is None:
        return 0.0
    if code == LS_OTHER:
        return xy_to_temperature(illuminant_data) if illuminant_data is not None else 0.0
    return _ILLUMINANT_TEMPERATURE.get(code, 0.0)


def illuminant_white_xy(code, illuminant_data=None) -> tuple:
    """White xy of an illuminant, passed through an XYZ round trip as SetWhiteXY does; unknown codes give D50."""
    code = _code(code)
    if code == LS_OTHER and illuminant_data is not None:
        xy = illuminant_data
    elif code == 24:
        xy = temperature_tint_to_xy(3200.0, 0.0)                   # ISOStudioTungsten
    else:
        xy = _ILLUMINANT_WHITE_XY.get(code, D50_XY)
    return xyz_to_xy(xy_to_xyz(xy))


def sdk_round(a, factor: float):
    """Round half away from zero at 1/factor, as the SDK does: Round(x * factor) * (1 / factor)."""
    a = np.asarray(a, dtype=np.float64)
    t = a * factor
    return np.trunc(np.where(t > 0.0, t + 0.5, t - 0.5)) * (1.0 / factor)


def xy_to_xyz(xy) -> np.ndarray:
    """XYtoXYZ, with x, y and x + y pinned below 1 like the SDK."""
    x = min(max(float(xy[0]), 0.000001), 0.999999)
    y = min(max(float(xy[1]), 0.000001), 0.999999)
    if x + y > 0.999999:
        s = 0.999999 / (x + y)
        x *= s
        y *= s
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def xyz_to_xy(v) -> tuple:
    total = float(v[0] + v[1] + v[2])
    if total > 0.0:
        return (float(v[0]) / total, float(v[1]) / total)
    return D50_XY


PCS_XYZ = xy_to_xyz(D50_XY)


def sdk_invert(a: np.ndarray, hint: Optional[np.ndarray] = None) -> np.ndarray:
    """Inverse of a square matrix, else the pseudo-inverse (or the hint-based inverse when hint is given)."""
    if hint is not None and a.shape[0] != a.shape[1] and a.shape[0] == hint.shape[1] and a.shape[1] == hint.shape[0]:
        return np.linalg.inv(hint @ a) @ hint
    if a.shape[0] == a.shape[1]:
        return np.linalg.inv(a)
    b = a.T
    return np.linalg.inv(b @ a) @ b


def map_white_matrix(white1, white2) -> np.ndarray:
    """MapWhiteMatrix: linearized Bradford adaptation from white1 to white2."""
    mb = np.array([[0.8951, 0.2664, -0.1614],
                   [-0.7502, 1.7135, 0.0367],
                   [0.0389, -0.0685, 1.0296]], dtype=np.float64)
    w1 = np.maximum(mb @ xy_to_xyz(white1), 0.0)
    w2 = np.maximum(mb @ xy_to_xyz(white2), 0.0)
    a = np.diag([min(max(w2[i] / w1[i] if w1[i] > 0.0 else 10.0, 0.1), 10.0) for i in range(3)])
    return np.linalg.inv(mb) @ a @ mb


def normalize_color_matrix(m: np.ndarray) -> np.ndarray:
    """Normalize a ColorMatrix as SetColorMatrix1/2/3 does: scale so D50 maps to ~1, round to 1e-4."""
    coord = m @ PCS_XYZ
    max_coord = float(coord.max())
    if max_coord > 0.0 and (max_coord < 0.99 or max_coord > 1.01):
        m = m * (1.0 / max_coord)
    return sdk_round(m, 10000)


def normalize_forward_matrix(m: np.ndarray) -> np.ndarray:
    """Scale a ForwardMatrix so that camera (1, 1, 1) maps to D50."""
    xyz = m @ np.ones(m.shape[1], dtype=np.float64)
    return np.diag(PCS_XYZ) @ np.linalg.inv(np.diag(xyz)) @ m


_TINT_SCALE = -3000.0     # Tint scale (derived.xy_to_temp_tint uses 1.0)


def xy_to_temperature_tint(xy) -> tuple:
    """(Temperature, Tint) from the SDK's locus table; its extended search only differs below 2000 K."""
    from .derived import xy_to_temp_tint
    t, tint = xy_to_temp_tint(tuple(xy))
    if t is None:
        return 0.0, 0.0
    return float(t), float(tint) * _TINT_SCALE


def xy_to_temperature(xy) -> float:
    return xy_to_temperature_tint(xy)[0]


def temperature_tint_to_xy(temperature: float, tint: float) -> tuple:
    """xy for a temperature and tint from the SDK locus table (valid for >= 2000 K)."""
    from .derived import kTempTable
    r = 1.0e6 / temperature
    offset = tint * (1.0 / _TINT_SCALE)
    for index in range(30):
        if r < kTempTable[index + 1].r or index == 29:
            f = (kTempTable[index + 1].r - r) / (kTempTable[index + 1].r - kTempTable[index].r)
            u = kTempTable[index].u * f + kTempTable[index + 1].u * (1.0 - f)
            v = kTempTable[index].v * f + kTempTable[index + 1].v * (1.0 - f)
            uu1, vv1 = 1.0, kTempTable[index].t
            uu2, vv2 = 1.0, kTempTable[index + 1].t
            len1 = (1.0 + vv1 * vv1) ** 0.5
            len2 = (1.0 + vv2 * vv2) ** 0.5
            uu1, vv1 = uu1 / len1, vv1 / len1
            uu2, vv2 = uu2 / len2, vv2 / len2
            uu3 = uu1 * f + uu2 * (1.0 - f)
            vv3 = vv1 * f + vv2 * (1.0 - f)
            len3 = (uu3 * uu3 + vv3 * vv3) ** 0.5
            uu3, vv3 = uu3 / len3, vv3 / len3
            u += uu3 * offset
            v += vv3 * offset
            return (1.5 * u / (u - 4.0 * v + 2.0), v / (u - 4.0 * v + 2.0))
    return D50_XY


def triple_illuminant_weights(white, light1, light2, light3) -> tuple:
    """CalculateTripleIlluminantWeights; ``white`` and the lights are xy."""
    def point(xy):
        t, tint = xy_to_temperature_tint(xy)
        return (min(1500.0 / t, 1.0) if t > 0 else 1.0, tint * (1.0 / 200.0))
    p = point(white)
    ws = []
    for lw in (light1, light2, light3):
        q = point(lw)
        ws.append(1.0 / ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + 1.0e-8))
    total = sum(ws)
    ws = [w / total for w in ws]
    ws = [w * w * (3.0 - 2.0 * w) for w in ws]                          # SmoothStep
    k = 0.02
    ws = [min(max((w - k) * (1.0 / (1.0 - k)), 0.0), 1.0) for w in ws]
    total = sum(ws)
    w1, w2 = ws[0] / total, ws[1] / total
    return w1, w2, max(1.0 - w1 - w2, 0.0)


def _matrix(v, rows=None, cols=3) -> Optional[np.ndarray]:
    if v is None:
        return None
    a = np.array([float(x) for x in np.asarray(v, dtype=object).reshape(-1)], dtype=np.float64)
    if a.size == 0 or a.size % cols:
        return None
    return a.reshape(-1, cols) if rows is None else a.reshape(rows, cols)


def _signature(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        b = bytes(v)
    elif isinstance(v, str):
        return v.split("\x00")[0]
    else:
        b = b"".join(x if isinstance(x, (bytes, bytearray)) else bytes([int(x)]) for x in v)
    return b.split(b"\x00")[0].decode("latin-1")



class ColorSpec:
    """Color specification for a single-, dual- or triple-illuminant profile with any channel count."""

    def __init__(self, color_matrix_1, color_matrix_2=None, forward_matrix_1=None, forward_matrix_2=None,
                 reduction_matrix_1=None, reduction_matrix_2=None, camera_calibration_1=None,
                 camera_calibration_2=None, analog_balance=None, calibration_illuminant_1=None,
                 calibration_illuminant_2=None, camera_calibration_signature=None,
                 profile_calibration_signature=None, color_matrix_3=None, forward_matrix_3=None,
                 camera_calibration_3=None, calibration_illuminant_3=None,
                 illuminant_data=(None, None, None)):
        cm1 = _matrix(color_matrix_1)
        if cm1 is None:
            raise ValueError("ColorMatrix1 is required")
        n = cm1.shape[0]
        self.channels = n
        cm1 = normalize_color_matrix(cm1)
        cm2 = _matrix(color_matrix_2)
        cm2 = normalize_color_matrix(cm2) if cm2 is not None and cm2.shape == cm1.shape else None
        fm1 = _matrix(forward_matrix_1, cols=n)
        fm2 = _matrix(forward_matrix_2, cols=n)
        fm1 = sdk_round(fm1, 10000) if fm1 is not None and fm1.shape == (3, n) else None
        fm2 = sdk_round(fm2, 10000) if fm2 is not None and fm2.shape == (3, n) else None
        rm1 = _matrix(reduction_matrix_1, cols=n)
        rm2 = _matrix(reduction_matrix_2, cols=n)
        rm1 = sdk_round(rm1, 10000) if rm1 is not None and rm1.shape == (3, n) else None
        rm2 = sdk_round(rm2, 10000) if rm2 is not None and rm2.shape == (3, n) else None

        cm3 = _matrix(color_matrix_3)
        cm3 = normalize_color_matrix(cm3) if cm3 is not None and cm3.shape == cm1.shape else None
        fm3 = _matrix(forward_matrix_3, cols=n)
        fm3 = sdk_round(fm3, 10000) if fm3 is not None and fm3.shape == (3, n) else None

        d1, d2, d3 = illuminant_data
        t1 = illuminant_temperature(calibration_illuminant_1, d1)
        t2 = illuminant_temperature(calibration_illuminant_2, d2)
        self.profile_temperatures = (t1, t2)
        self.lights = (illuminant_white_xy(calibration_illuminant_1, d1),
                       illuminant_white_xy(calibration_illuminant_2, d2),
                       illuminant_white_xy(calibration_illuminant_3, d3))

        cc1 = np.eye(n)
        cc2 = np.eye(n)
        cc3 = np.eye(n)
        if _signature(camera_calibration_signature) == _signature(profile_calibration_signature):
            for i, src in enumerate((camera_calibration_1, camera_calibration_2, camera_calibration_3)):
                m = _matrix(src, cols=n)
                if m is not None and m.shape == (n, n):
                    if i == 0:
                        cc1 = m
                    elif i == 1:
                        cc2 = m
                    else:
                        cc3 = m

        ab = np.ones(n)
        if analog_balance is not None:
            b = np.array([float(x) for x in analog_balance][:n], dtype=np.float64)
            if b.size == n and b.min() > 0.0:
                ab = sdk_round(b * (1.0 / b.min()), 1000000.0)    # SetAnalogBalance
        self.analog_balance = np.diag(ab)

        if fm1 is not None:
            fm1 = normalize_forward_matrix(fm1)
        cm1 = self.analog_balance @ cc1 @ cm1

        self.num_illuminants = 2
        if cm2 is None or t1 <= 0.0 or t2 <= 0.0 or t1 == t2:
            t1 = t2 = 5000.0
            cm2, fm2, rm2, cc2 = cm1, fm1, rm1, cc1
            self.num_illuminants = 1
        elif cm3 is not None:
            # DNG 1.6 triple illuminant: no temperature ordering, matrices blended by
            # CalculateTripleIlluminantWeights.
            self.num_illuminants = 3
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
            if t1 > t2:
                t1, t2 = t2, t1
                cm1, cm2 = cm2, cm1
                fm1, fm2 = fm2, fm1
                rm1, rm2 = rm2, rm1
                cc1, cc2 = cc2, cc1
        self.t1, self.t2 = t1, t2
        self.cm = (cm1, cm2, cm3)
        self.fm = (fm1, fm2, fm3)
        self.rm = (rm1, rm2, None)
        self.cc = (cc1, cc2, cc3)

    # FindXYZtoCamera_SingleOrDual
    def _weight(self, white) -> float:
        t = xy_to_temperature(white)
        if t <= self.t1:
            return 1.0
        if t >= self.t2:
            return 0.0
        return (1.0 / t - 1.0 / self.t2) / (1.0 / self.t1 - 1.0 / self.t2)

    @staticmethod
    def _interp(pair, g):
        a, b = pair
        if a is not None and b is not None:
            return a if g >= 1.0 else (b if g <= 0.0 else g * a + (1.0 - g) * b)
        return a if a is not None else b

    def find_xyz_to_camera(self, white):
        if self.num_illuminants == 3:
            w = triple_illuminant_weights(white, *self.lights)

            def blend(t):
                if any(m is None for m in t):
                    return None
                return w[0] * t[0] + w[1] * t[1] + w[2] * t[2]
            return blend(self.cm), blend(self.fm), None, blend(self.cc)
        g = self._weight(white)
        return (self._interp(self.cm[:2], g), self._interp(self.fm[:2], g),
                self._interp(self.rm[:2], g), self._interp(self.cc[:2], g))

    def neutral_to_xy(self, neutral) -> tuple:
        neutral = np.asarray(neutral, dtype=np.float64)
        last = D50_XY
        for p in range(30):
            cm = self.find_xyz_to_camera(last)[0]
            nxt = xyz_to_xy(sdk_invert(cm) @ neutral)
            if abs(nxt[0] - last[0]) + abs(nxt[1] - last[1]) < 0.0000001:
                return nxt
            if p == 29:
                nxt = ((last[0] + nxt[0]) * 0.5, (last[1] + nxt[1]) * 0.5)
            last = nxt
        return last

    def set_white_xy(self, white):
        """SetWhiteXY: returns (camera_white, camera_to_pcs)."""
        cm, fm, rm, cc = self.find_xyz_to_camera(white)
        cw = cm @ xy_to_xyz(white)
        mx = float(cw.max())
        if mx == 0.0:
            raise ValueError("camera white max entry is zero")
        cw = np.clip(cw * (1.0 / mx), 0.001, 1.0)
        pcs_to_camera = cm @ map_white_matrix(D50_XY, white)
        scale = float((pcs_to_camera @ PCS_XYZ).max())
        if scale == 0.0:
            raise ValueError("degenerate color matrix")
        pcs_to_camera = (1.0 / scale) * pcs_to_camera
        if fm is not None:
            itr = sdk_invert(self.analog_balance @ cc)
            ref = itr @ cw
            camera_to_pcs = fm @ np.linalg.inv(np.diag(ref)) @ itr
        else:
            camera_to_pcs = sdk_invert(pcs_to_camera, rm)
        return cw, camera_to_pcs


def resolve_white_xy(spec: ColorSpec, as_shot_neutral=None, as_shot_white_xy=None) -> tuple:
    """Scene white xy from CameraNeutral, else CameraWhiteXY, else D55."""
    if as_shot_neutral is not None:
        n = np.array([float(x) for x in as_shot_neutral], dtype=np.float64)[: spec.channels]
        if n.size == spec.channels and n.max() > 0.0:
            n = sdk_round(n * (1.0 / n.max()), 1000000.0)            # SetCameraNeutral
            return spec.neutral_to_xy(n)
    if as_shot_white_xy is not None:
        w = [float(x) for x in as_shot_white_xy]
        if len(w) >= 2 and w[0] > 0.0 and w[1] > 0.0:
            return (float(sdk_round(w[0], 1000000.0)), float(sdk_round(w[1], 1000000.0)))   # SetCameraWhiteXY
    return D55_XY


def hue_sat_weight(white, calibration_illuminant_1, calibration_illuminant_2, illuminant_data=None) -> float:
    """HueSatMapForWhite_Dual weight for HueSatMap 1 (tag order)."""
    d = illuminant_data or (None, None, None)
    t1 = illuminant_temperature(calibration_illuminant_1, d[0])
    t2 = illuminant_temperature(calibration_illuminant_2, d[1])
    if t1 <= 0.0 or t2 <= 0.0 or t1 == t2:
        return 1.0
    rev = t1 > t2
    if rev:
        t1, t2 = t2, t1
    t = xy_to_temperature(white)
    g = 1.0 if t <= t1 else (0.0 if t >= t2 else (1.0 / t - 1.0 / t2) / (1.0 / t1 - 1.0 / t2))
    return 1.0 - g if rev else g


def compute_color_spec(md: dict) -> dict:
    """Color-spec outputs for one image's raw tag values (see module docstring)."""
    if md.get('color_matrix_1') is None:
        # Monochrome (no ColorMatrix1): the SDK copies the plane into R, G, B with no
        # clip or matrix; identity matrix and unit white reproduce that.
        from .derived import compute_matrix_from_pcs_prophoto
        eye = np.eye(3)
        return {
            'scene_white_xy': D50_XY, 'hue_sat_map_weight': 1.0, 'camera_neutral': (1.0, 1.0, 1.0),
            'camera_to_xyz_matrix': np.linalg.inv(compute_matrix_from_pcs_prophoto()),
            'camera_to_rgb_matrix': (np.linalg.inv(compute_matrix_from_pcs_prophoto()), eye),
            'color_channels': 1, 'num_illuminants': 0,
        }
    spec = ColorSpec(
        md.get('color_matrix_1'), md.get('color_matrix_2'),
        md.get('forward_matrix_1'), md.get('forward_matrix_2'),
        md.get('reduction_matrix_1'), md.get('reduction_matrix_2'),
        md.get('camera_calibration_1'), md.get('camera_calibration_2'),
        md.get('analog_balance'),
        md.get('calibration_illuminant_1'), md.get('calibration_illuminant_2'),
        md.get('camera_calibration_signature'), md.get('profile_calibration_signature'),
        md.get('color_matrix_3'), md.get('forward_matrix_3'), md.get('camera_calibration_3'),
        md.get('calibration_illuminant_3'), md.get('illuminant_data') or (None, None, None))
    white = resolve_white_xy(spec, md.get('as_shot_neutral'), md.get('as_shot_white_xy'))
    cw, camera_to_pcs = spec.set_white_xy(white)
    from .derived import compute_matrix_from_pcs_prophoto
    camera_to_rgb = compute_matrix_from_pcs_prophoto() @ camera_to_pcs
    return {
        'scene_white_xy': (float(white[0]), float(white[1])),
        'hue_sat_map_weight': hue_sat_weight(white, md.get('calibration_illuminant_1'), md.get('calibration_illuminant_2'),
                            md.get('illuminant_data')),
        'num_illuminants': spec.num_illuminants,
        'camera_neutral': tuple(float(v) for v in cw),
        'camera_to_xyz_matrix': camera_to_pcs,
        'camera_to_rgb_matrix': (camera_to_pcs, camera_to_rgb),
        'color_channels': spec.channels,
    }
