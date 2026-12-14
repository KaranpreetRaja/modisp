"""Derived metadata: rendering parameters computed from already-extracted tag values (no file access),
following the DNG SDK:

- colour temperature helpers and matrices used by ``color_spec`` (the white point and colour matrices)
- exposure curve parameters (``calculate_exposure_curve_params``)
- ProfileGainTableMap parameters (``calculate_profile_gain_table_map_parms``)
"""

import math
from collections import namedtuple

import numpy as np


# EXIF/DNG LightSource code -> CCT in kelvin
_ILLUMINANT_TO_TEMP = {
    1: 6500.0,   # Daylight
    2: 4000.0,   # Fluorescent (generic)
    3: 2850.0,   # Tungsten (incandescent)
    10: 5500.0,  # Flash
    17: 2850.0,  # StandardLightA
    18: 3150.0,  # StandardLightB
    19: 4150.0,  # StandardLightC
    20: 5500.0,  # D55
    21: 6500.0,  # D65
    22: 7500.0,  # D75
    23: 5000.0,  # D50
    24: 3200.0,  # ISOStudioTungsten
    255: None    # Other: needs IlluminantData
}
# Codes 9 and 11-16 (see the SDK enum below) are not mapped; they give None.
'''
// Values for LightSource tag.

enum
	{
	
	lsUnknown					=  0,
	
	lsDaylight					=  1,
	lsFluorescent				=  2,
	lsTungsten					=  3,
	lsFlash						=  4,
	lsFineWeather				=  9,
	lsCloudyWeather				= 10,
	lsShade						= 11,
	lsDaylightFluorescent		= 12,		// D  5700 - 7100K
	lsDayWhiteFluorescent		= 13,		// N  4600 - 5500K
	lsCoolWhiteFluorescent		= 14,		// W  3800 - 4500K
	lsWhiteFluorescent			= 15,		// WW 3250 - 3800K
	lsWarmWhiteFluorescent		= 16,		// L  2600 - 3250K
	lsStandardLightA			= 17,
	lsStandardLightB			= 18,
	lsStandardLightC			= 19,
	lsD55						= 20,
	lsD65						= 21,
	lsD75						= 22,
	lsD50						= 23,
	lsISOStudioTungsten			= 24,
	
	lsOther						= 255
	
	};
'''


def illuminant_code_to_temperature(code: int) -> float:
    """Approximate CCT in kelvin of an EXIF/DNG LightSource code (None if unmapped)."""
    return _ILLUMINANT_TO_TEMP.get(code, None)


TempEntry = namedtuple('TempEntry', ['r', 'u', 'v', 't'])

# Blackbody locus table (mireds, u, v, slope)
kTempTable = [
    TempEntry(0,    0.18006, 0.26352, -0.24341),
    TempEntry(10,   0.18066, 0.26589, -0.25479),
    TempEntry(20,   0.18133, 0.26846, -0.26876),
    TempEntry(30,   0.18208, 0.27119, -0.28539),
    TempEntry(40,   0.18293, 0.27407, -0.30470),
    TempEntry(50,   0.18388, 0.27709, -0.32675),
    TempEntry(60,   0.18494, 0.28021, -0.35156),
    TempEntry(70,   0.18611, 0.28342, -0.37915),
    TempEntry(80,   0.18740, 0.28668, -0.40955),
    TempEntry(90,   0.18880, 0.28997, -0.44278),
    TempEntry(100,  0.19032, 0.29326, -0.47888),
    TempEntry(125,  0.19462, 0.30141, -0.58204),
    TempEntry(150,  0.19962, 0.30921, -0.70471),
    TempEntry(175,  0.20525, 0.31647, -0.84901),
    TempEntry(200,  0.21142, 0.32312, -1.0182),
    TempEntry(225,  0.21807, 0.32909, -1.2168),
    TempEntry(250,  0.22511, 0.33439, -1.4512),
    TempEntry(275,  0.23247, 0.33904, -1.7298),
    TempEntry(300,  0.24010, 0.34308, -2.0637),
    TempEntry(325,  0.24702, 0.34655, -2.4681),
    TempEntry(350,  0.25591, 0.34951, -2.9641),
    TempEntry(375,  0.26400, 0.35200, -3.5814),
    TempEntry(400,  0.27218, 0.35407, -4.3633),
    TempEntry(425,  0.28039, 0.35577, -5.3762),
    TempEntry(450,  0.28863, 0.35714, -6.7262),
    TempEntry(475,  0.29685, 0.35823, -8.5955),
    TempEntry(500,  0.30505, 0.35907, -11.324),
    TempEntry(525,  0.31320, 0.35968, -15.628),
    TempEntry(550,  0.32129, 0.36011, -23.325),
    TempEntry(575,  0.32931, 0.36038, -40.770),
    TempEntry(600,  0.33724, 0.36051, -116.45),
]
kTintScale = 1.0


def xyz_to_xy(coord: np.ndarray) -> tuple:
    """XYZ to CIE xy."""
    X, Y, Z = coord
    tot = X + Y + Z
    if tot > 0.0:
        return (X / tot, Y / tot)
    # degenerate: D50
    return (0.3457, 0.3585)


def xy_to_uv(x: float, y: float) -> tuple:
    """CIE xy to uniform uv'."""
    denom = (1.5 - x + 6.0 * y)
    u = 2.0 * x / denom
    v = 3.0 * y / denom
    return (u, v)


def xy_to_temp_tint(xy: tuple) -> tuple:
    """CIE xy to (temperature, tint), interpolating the blackbody locus table ``kTempTable``."""
    u, v = xy_to_uv(*xy)
    last_dt = last_du = last_dv = 0.0

    for idx in range(1, len(kTempTable)):
        entry = kTempTable[idx]
        # unit slope vector of the isotherm
        du = 1.0
        dv = entry.t
        norm = math.hypot(du, dv)
        du /= norm
        dv /= norm

        uu = u - entry.u
        vv = v - entry.v

        # signed distance from the isotherm
        dt = -uu * dv + vv * du

        if dt <= 0.0 or idx == len(kTempTable) - 1:
            dt = max(0.0, -dt)

            # interpolation fraction between the previous and this entry
            f = 0.0 if idx == 1 else (dt / (last_dt + dt))

            # interpolate in mireds (reciprocal temperature)
            r1 = kTempTable[idx - 1].r
            r2 = entry.r
            r_interp = r1 * f + r2 * (1.0 - f)
            temperature = 1e6 / r_interp

            u_interp = kTempTable[idx - 1].u * f + entry.u * (1.0 - f)
            v_interp = kTempTable[idx - 1].v * f + entry.v * (1.0 - f)
            uu = u - u_interp
            vv = v - v_interp

            du2 = du * (1.0 - f) + last_du * f
            dv2 = dv * (1.0 - f) + last_dv * f
            norm2 = math.hypot(du2, dv2)
            du2 /= norm2
            dv2 /= norm2

            tint = (uu * du2 + vv * dv2) * kTintScale

            return (temperature, tint)

        last_dt, last_du, last_dv = dt, du, dv

    return (None, None)


def compute_blend_weight(scene_temp: float,
                         temp1: float,
                         temp2: float) -> float:
    """Weight g of the first calibration illuminant, interpolated in inverse CCT (1/T)."""
    # invalid or identical calibration temperatures
    if temp1 is None or temp2 is None or temp1 <= 0.0 or temp2 <= 0.0 or temp1 == temp2:
        return 1.0

    # order so temp1 < temp2; flipped back at the end
    reverse = temp1 > temp2
    if reverse:
        temp1, temp2 = temp2, temp1

    # limited to [0, 1] outside the calibration range
    if scene_temp <= temp1:
        g = 1.0
    elif scene_temp >= temp2:
        g = 0.0
    else:
        inv_s = 1.0 / scene_temp
        inv1 = 1.0 / temp1
        inv2 = 1.0 / temp2
        g = (inv_s - inv2) / (inv1 - inv2)

    return 1.0 - g if reverse else g


def _xy_to_XYZ(xy):
    """xy chromaticity to XYZ with Y=1; x, y are pinned as in the SDK."""
    x, y = xy
    x = np.clip(x, 0.000001, 0.999999)
    y = np.clip(y, 0.000001, 0.999999)

    if x + y > 0.999999:
        scale = 0.999999 / (x + y)
        x *= scale
        y *= scale

    X = x / y
    Y = 1.0
    Z = (1.0 - x - y) / y
    return np.array([X, Y, Z], dtype=np.float64)


def bradford_adaptation_matrix(white1_xy, white2_xy):
    """Bradford chromatic adaptation matrix from white1 to white2 (the SDK's MapWhiteMatrix)."""
    Mb = np.array([
        [0.8951,  0.2664, -0.1614],
        [-0.7502, 1.7135,  0.0367],
        [0.0389, -0.0685,  1.0296]
    ], dtype=np.float64)

    w1 = Mb @ _xy_to_XYZ(white1_xy)
    w2 = Mb @ _xy_to_XYZ(white2_xy)

    w1 = np.maximum(w1, 0.0)
    w2 = np.maximum(w2, 0.0)

    # per-channel scales limited to [0.1, 10] (Pin_real64)
    scales = np.zeros(3, dtype=np.float64)
    for i in range(3):
        if w1[i] > 0.0:
            scale = w2[i] / w1[i]
        else:
            scale = 10.0
        scales[i] = np.clip(scale, 0.1, 10.0)

    A = np.diag(scales)
    return np.linalg.inv(Mb) @ A @ Mb


def compute_matrix_from_pcs_prophoto():
    """ProPhoto RGB's MatrixFromPCS, computed as in the DNG SDK."""
    nominal_matrix_to_pcs = np.array([
        [0.7977, 0.1352, 0.0313],
        [0.2880, 0.7119, 0.0001],
        [0.0000, 0.0000, 0.8249]
    ], dtype=np.float64)

    d50_xy = (0.3457, 0.3585)
    x, y = d50_xy
    pcs_xyz = np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)

    W1 = nominal_matrix_to_pcs @ np.array([1.0, 1.0, 1.0], dtype=np.float64)
    W2 = pcs_xyz

    S = np.diag([W2[0] / W1[0], W2[1] / W1[1], W2[2] / W1[2]])
    matrix_to_pcs = S @ nominal_matrix_to_pcs

    return np.linalg.inv(matrix_to_pcs)


def safe_inv(mat):
    """Inverse, or the pseudo-inverse if the matrix is singular."""
    try:
        return np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(mat)


def normalize_forward_matrix(m):
    """Normalize a forward matrix so camera [1, 1, 1] maps to the D50 PCS white, as the SDK does on load.

        xyz = m @ [1, 1, 1]
        m  <- diag(PCStoXYZ_D50) @ inv(diag(xyz)) @ m

    Some cameras store un-normalized ForwardMatrix tags; the SDK normalizes them on load. Already
    normalized matrices are unchanged.
    """
    if m is None:
        return None
    m = np.array(m, dtype=np.float64).reshape(3, 3)
    xyz = m @ np.ones(3, dtype=np.float64)
    # degenerate row: avoid division by zero
    if np.any(xyz == 0.0):
        return m
    pcs_xyz_d50 = _xy_to_XYZ((0.3457, 0.3585))
    return np.diag(pcs_xyz_d50) @ np.linalg.inv(np.diag(xyz)) @ m


def interp_matrix(m1, m2, g):
    """``g * m1 + (1 - g) * m2`` with g limited to [0, 1]; a missing matrix returns the other."""
    if m1 is None and m2 is None:
        return None
    if m1 is None:
        return m2.copy()
    if m2 is None:
        return m1.copy()
    g = max(0.0, min(1.0, g))
    return g * m1 + (1.0 - g) * m2


# Layout of the 'camera_to_rgb_matrix' pair.
CAMERA_TO_XYZ_INDEX = 0   # fCameraToPCS: camera RGB -> XYZ D50 (the ICC PCS)
CAMERA_TO_RGB_INDEX = 1   # fCameraToRGB: camera RGB -> linear ProPhoto / RIMM RGB


def detect_samples_per_pixel(metadata):
    """Number of raw planes that decides whether the SDK calls DoMergeStage3 (``Stage3Gain = 2^BaselineExposure``).

    The SDK calls it only for a CFA with more than one plane (``IsColorFilterArray() && Planes() > 1``);
    LinearRaw is multi-plane but not a CFA and must not trigger it. WhiteLevel has SamplesPerPixel
    entries (DNG spec), so its length is the plane count, counted only when ``cfa_pattern`` is present.
    Dual-pixel and staggered CFAs give 2, LinearRaw and ordinary Bayer give 1.
    """
    white_level = metadata.get('white_level', [])
    cfa_pattern = metadata.get('cfa_pattern')
    if (cfa_pattern is not None
            and isinstance(white_level, (list, tuple))
            and len(white_level) > 1):
        return len(white_level)

    # fallback: 8 black levels = 2x2 pattern x 2 samples
    black_level = metadata.get('black_level', [])
    if isinstance(black_level, list) and len(black_level) == 8:
        return 2
    return 1


def calculate_exposure_curve_params(metadata, parms):
    """Exposure curve parameters as in the DNG SDK, read from ``metadata`` and written to ``parms`` (may be the same dict).

    Reads the tag ``baseline_exposure`` and writes the render value (tag + profile offset - log2(stage-3
    gain)) as ``render_baseline_exposure``; the ramp internals are written under private names.
    """
    baseline_exp_tag = metadata.get('baseline_exposure', 0.0)
    profile_offset = metadata.get('baseline_exposure_offset', 0.0)
    # The SDK's fParams.Exposure() (Camera Raw "Exposure" slider), 0 in its default render. The camera's
    # exposure compensation (EXIF ExposureBiasValue) is already in the raw and must not be applied again.
    user_exposure = metadata.get('exposure')
    user_exposure = 0.0 if user_exposure is None else user_exposure
    shadow_scale = metadata.get('shadow_scale', 1.0)

    # shadows from ColorimetricReference and DefaultBlackRender
    colorimetric_ref = metadata.get('colorimetric_reference', 0)
    default_black_render = metadata.get('default_black_render')

    if colorimetric_ref != 0:  # IsOutputReferred()
        shadows_param = 0.0
    elif default_black_render == 1:  # defaultBlackRender_None
        shadows_param = 0.0
    else:  # Auto or None
        shadows_param = 5.0

    # Stage3Gain, set by DoMergeStage3 (more than one plane)
    samples_per_pixel = detect_samples_per_pixel(metadata)
    if samples_per_pixel > 1:
        stage3_gain = 2.0 ** baseline_exp_tag
    else:
        stage3_gain = 1.0

    total_baseline_exp = baseline_exp_tag + profile_offset
    baseline_exposure_render = total_baseline_exp - math.log2(stage3_gain)
    total_exposure = user_exposure + baseline_exposure_render

    white_point = 1.0 / (2.0 ** max(0.0, total_exposure))

    black_point = shadows_param * shadow_scale * stage3_gain * 0.001
    black_point = min(black_point, 0.99 * white_point)

    slope = 1.0 / (white_point - black_point) if white_point > black_point else 1.0

    kMaxX = 0.5
    kMaxY = 1.0 / 16.0
    radius = min(kMaxX * black_point, kMaxY / slope) if slope > 0 else 0.0
    qscale = (slope / (4.0 * radius)) if radius > 0.0 else 0.0

    parms['render_baseline_exposure'] = baseline_exposure_render
    parms['shadows'] = shadows_param
    parms['_stage3_gain'] = stage3_gain
    parms['_exposure_ramp_white'] = white_point
    parms['_exposure_ramp_black'] = black_point
    parms['_exposure_ramp_slope'] = slope
    parms['_exposure_ramp_radius'] = radius
    parms['_exposure_ramp_qscale'] = qscale
    parms['total_exposure_ev'] = total_exposure

    return parms


def calculate_profile_gain_table_map_parms(metadata, parms):
    """Write the ProfileGainTableMap rendering parameters into ``parms['profile_gain_table_map']``.

    Reads the parsed tag dict ``metadata['profile_gain_table_map']`` plus crop and exposure fields.
    The map sits over the SDK's Stage3Image bounds (the image before the default crop). Their size needs
    the raw image, so ``active_area_w/h`` stay None and the ProfileGainTableMap stage fills them from
    'original_height'/'original_width'.
    """
    gain_table_map = metadata.get('profile_gain_table_map')
    if gain_table_map is None or (gain_table_map.get('has_gain_table_map') is False):
        parms['profile_gain_table_map'] = {'has_gain_table_map': False}
        return
    if 'map_origin_h' in gain_table_map:
        parms['profile_gain_table_map'] = gain_table_map    # already computed (a second pass)
        return

    default_crop_origin = metadata.get('default_crop_origin')  # [H, V]

    if default_crop_origin:
        crop_origin_h = float(default_crop_origin[0])
        crop_origin_v = float(default_crop_origin[1])
    else:
        crop_origin_h = 0.0
        crop_origin_v = 0.0

    # Stage3Image bounds: origin (0, 0), size filled in by the stage
    active_area_l = 0.0
    active_area_t = 0.0
    active_area_w = None
    active_area_h = None

    map_origin_h = float(gain_table_map['MapOriginH'])
    map_origin_v = float(gain_table_map['MapOriginV'])
    map_spacing_h = float(gain_table_map['MapSpacingH'])
    map_spacing_v = float(gain_table_map['MapSpacingV'])

    points_v = gain_table_map['MapPointsV']
    points_h = gain_table_map['MapPointsH']
    points_n = gain_table_map['MapPointsN']

    gamma = gain_table_map.get('Gamma')
    gamma = 1.0 if gamma is None else float(gamma)

    parms['profile_gain_table_map'] = {
        'has_gain_table_map': True,
        'map_points_v': points_v,
        'map_points_h': points_h,
        'map_points_n': points_n,
        'map_origin_v': map_origin_v,
        'map_origin_h': map_origin_h,
        'map_spacing_v': map_spacing_v,
        'map_spacing_h': map_spacing_h,
        'map_input_weights': gain_table_map['MapInputWeights'].astype(np.float32),
        'gamma': gamma,
        'gain_table': gain_table_map['GainTable'].astype(np.float32),
        'baseline_exposure': float(metadata.get('baseline_exposure', 0.0)),
        'support_overrange': metadata.get('support_overrange', False),
        'active_area_l': active_area_l,
        'active_area_t': active_area_t,
        'active_area_w': active_area_w,
        'active_area_h': active_area_h,
        'crop_origin_h': crop_origin_h,
        'crop_origin_v': crop_origin_v
    }


def compute_dependant_metadata(metadata):
    """Compute every dependent field in place, in dependency order: ProfileGainTableMap parameters,
    color spec outputs, exposure curve.
    """
    calculate_profile_gain_table_map_parms(metadata, metadata)
    from .color_spec import compute_color_spec
    metadata.update(compute_color_spec(metadata))
    calculate_exposure_curve_params(metadata, metadata)
    return metadata
