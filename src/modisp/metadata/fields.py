"""Metadata field registry and dependency tree.

Every field MOD-ISP extracts from a DNG is registered as a FieldSpec:

- ``provides``: the field name(s) one compute call produces (e.g. the exposure curve group)
- ``requires``: prerequisite field names
- ``compute``: a function taking a modisp.metadata.dng.DNGFile and returning ``{field_name: value}``
- ``kind``: ``'tag'`` (a DNG or EXIF tag, named after it in snake case and holding the value the file
  stores), ``'control'`` (a render setting the user sets, present with its neutral value) or
  ``'derived'`` (computed from other fields). A name that starts with ``_`` is private: an internal
  derivation that ``Metadata.keys()`` leaves out.

Requesting one field computes only it and its prerequisites.
"""

import functools
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from . import tag_readers as tr
from . import derived as dv
from .exif.opcodes import parse_opcode_lists


def header_peek_enabled() -> bool:
    """The header-peek fast path (one header read gives shapes and flags, no decode). Off with
    MODISP_OPTIMIZE_RUNTIME=0: each value then comes from its own header read or a full decode."""
    from ..runtime import optimize_runtime
    return optimize_runtime()


FIELD_KINDS = ('tag', 'control', 'derived')


@dataclass(frozen=True)
class FieldSpec:
    """Specification of one metadata computation step."""
    provides: Tuple[str, ...]                       # field names produced
    requires: Tuple[str, ...]                       # prerequisite field names
    compute: Callable[[Any], Dict[str, Any]]        # DNGFile -> {field: value}
    descriptions: Dict[str, str]                    # per provided field
    internal: bool = dataclass_field(default=False)  # left out of dumps and listings
    kind: str = 'tag'                               # 'tag' | 'control' | 'derived'
    shapes: Dict[str, str] = dataclass_field(default_factory=dict)    # per field: shape per image
    sources: Dict[str, str] = dataclass_field(default_factory=dict)   # per field: tag read, or derived-from text


# Provided field name -> FieldSpec (a spec providing several fields appears once per name).
FIELD_REGISTRY: Dict[str, FieldSpec] = {}


def _register(provides, requires=(), *, kind, internal=False, **fields):
    """Decorator registering a compute function for one or more fields.

    Each keyword names a provided field and gives ``(shape, source, description)``: the shape of one
    image's value, the tag it reads (for a derived field: what it is derived from, None to list
    ``requires``; None for a control) and a description.
    """
    provides = tuple(provides) if not isinstance(provides, str) else (provides,)
    if kind not in FIELD_KINDS:
        raise ValueError(f"unknown field kind '{kind}'")
    if set(fields) != set(provides):
        raise ValueError(f"field info for {sorted(set(provides) ^ set(fields))} is missing or extra")

    def decorator(fn):
        spec = FieldSpec(
            provides=provides,
            requires=tuple(requires),
            compute=fn,
            descriptions={n: fields[n][2] for n in provides},
            internal=internal,
            kind=kind,
            shapes={n: fields[n][0] for n in provides},
            sources={n: fields[n][1] for n in provides if fields[n][1]},
        )
        for name in provides:
            if name in FIELD_REGISTRY:
                raise ValueError(f"Metadata field '{name}' registered twice.")
            FIELD_REGISTRY[name] = spec
        return fn

    return decorator


def _tag_field(name, reader, shape, source, description, transform=None):
    """Register a tag field read by ``reader(tags, ifds)``, optionally post-processed."""
    @_register(name, kind='tag', **{name: (shape, source, description)})
    def _compute(dng, _reader=reader, _name=name, _transform=transform):
        value = _reader(dng.tags, dng.ifds)
        if _transform is not None:
            value = _transform(value)
        return {_name: value}
    return _compute


def _first_int(v, absent):
    if v is None:
        return absent
    return int(v[0] if isinstance(v, (list, tuple)) else v)


_tag_field('linearization_table', tr.get_linearization_table, "ragged (L,)", "LinearizationTable (50712)",
           "Linearization lookup table")
_tag_field('black_level', tr.get_black_level, "(k,)", "BlackLevel (50714)",
           "Black level per channel; 0 if absent",
           transform=lambda v: 0 if v is None else v)
_tag_field('white_level', tr.get_white_level, "(k,)", "WhiteLevel (50717)",
           "White level per sample; 2^16 if absent",
           transform=lambda v: 2 ** 16 if v is None else v)
_tag_field('black_level_delta_h', tr.get_black_level_delta_h, "ragged (W,)", "BlackLevelDeltaH (50715)",
           "Per-column black level offsets; None if absent")
_tag_field('black_level_repeat_dim', tr.get_black_level_repeat_dim, "(2,)", "BlackLevelRepeatDim (50713)",
           "BlackLevel repeat pattern (rows, cols); (1, 1) if absent")
_tag_field('black_level_delta_v', tr.get_black_level_delta_v, "ragged (H,)", "BlackLevelDeltaV (50716)",
           "Per-row black level offsets; None if absent")
_tag_field('cfa_pattern', tr.get_cfa_pattern, "(rows * cols,)", "CFAPattern (33422)",
           "Color of each position of the CFA repeat pattern (0 R, 1 G, 2 B)")
_tag_field('cfa_repeat_pattern_dim', tr.get_cfa_repeat_pattern_dim, "(2,)", "CFARepeatPatternDim (33421)",
           "CFA repeat pattern dimensions (rows, cols); (2, 2) if absent",
           transform=lambda v: (2, 2) if v is None else tuple(int(x) for x in v))
_tag_field('cfa_layout', tr.get_cfa_layout, "(1,)", "CFALayout (50711)",
           "CFA layout: 1 rectangular, 2-9 staggered; 1 if absent",
           transform=lambda v: _first_int(v, 1))
_tag_field('cfa_plane_color', tr.get_cfa_plane_color, "(planes,)", "CFAPlaneColor (50710)",
           "CFA plane -> color map; (0, 1, 2) if absent",
           transform=lambda v: (0, 1, 2) if v is None else tuple(int(x) for x in v))
_tag_field('default_scale', tr.get_default_scale, "(2,)", "DefaultScale (50718)",
           "Render scale factors (h, v); (1, 1) if absent",
           transform=lambda v: (1.0, 1.0) if v is None else (float(v[0]), float(v[1])))
_tag_field('as_shot_neutral', tr.get_as_shot_neutral, "(3,)", "AsShotNeutral (50728)",
           "Camera neutral of the capture, as stored; None if absent (the tensor then reads (1, 1, 1))")
_tag_field('analog_balance', tr.get_analog_balance, "(3,)", "AnalogBalance (50727)",
           "Analog balance per channel")
_tag_field('orientation', tr.get_orientation, "(1,) integer", "Orientation (274)",
           "EXIF orientation 1 to 8; 0 if absent",
           transform=lambda v: _first_int(v, 0))
_tag_field('noise_profile', tr.get_noise_profile, "object", "NoiseProfile (51041)",
           "Noise profile coefficients")
_tag_field('hsv_lut_1', tr.get_hsv_lut_1, "object (h, s, v, 3)", "ProfileHueSatMapDims / Data1 (50937 / 50938)",
           "HueSatMap of illuminant 1")
_tag_field('hsv_lut_2', tr.get_hsv_lut_2, "object (h, s, v, 3)", "ProfileHueSatMapDims / Data2 (50937 / 50939)",
           "HueSatMap of illuminant 2")
_tag_field('profile_lut', tr.get_profile_luts, "object (h, s, v, 3)", "ProfileLookTableDims / Data (50981 / 50982)",
           "LookTable of the profile")
_tag_field('active_area', tr.get_active_area, "(4,)", "ActiveArea (50829)",
           "Active pixel area of the sensor (top, left, bottom, right)")
_tag_field('masked_area', tr.get_masked_area, "(4 * k,)", "MaskedAreas (50830)",
           "Masked (optically black) sensor areas")
_tag_field('default_crop_origin', tr.get_default_crop_origin, "(2,)", "DefaultCropOrigin (50719)",
           "Default crop origin (h, v)")
_tag_field('default_crop_size', tr.get_default_crop_size, "(2,)", "DefaultCropSize (50720)",
           "Default crop size (w, h)")
_tag_field('as_shot_white_xy', tr.get_as_shot_white_xy, "(2,)", "AsShotWhiteXY (50729)",
           "As-shot white point xy chromaticity")
_tag_field('baseline_exposure_offset', tr.get_baseline_exposure_offset, "(1,)", "BaselineExposureOffset (51109)",
           "Profile exposure offset in EV")
_tag_field('baseline_exposure', tr.get_baseline_exposure, "(1,)", "BaselineExposure (50730)",
           "Camera exposure offset in EV, rounded to 1/100 as the DNG SDK stores it; 0 if absent")
_tag_field('shadow_scale', tr.get_shadow_scale, "(1,)", "ShadowScale (50739)",
           "Scale of the exposure curve's black point")
_tag_field('raw_to_preview_gain', tr.get_raw_to_preview_gain, "(1,)", "RawToPreviewGain (51112)",
           "Gain from the raw to the preview")
_tag_field('profile_tone_curve', tr.get_profile_tone_curve, "ragged (L, 2)", "ProfileToneCurve (50940)",
           "Tone curve as (x, y) pairs")
_tag_field('exposure_bias', tr.get_exposure_bias, "(1,)", "ExposureBiasValue (37380)",
           "Camera exposure compensation in EV (already in the raw; the render does not apply it)")
_tag_field('exposure_time', tr.get_exposure_time, "(1,)", "ExposureTime (33434)",
           "Shutter speed in seconds")
_tag_field('colorimetric_reference', tr.get_colorimetric_reference, "(1,)", "ColorimetricReference (50879)",
           "0 scene-referred, 1 or 2 output-referred")
_tag_field('default_black_render', tr.get_default_black_render, "(1,)", "DefaultBlackRender (51110)",
           "0 Auto, 1 None")
_tag_field('hue_sat_map_encoding', tr.get_hue_sat_map_encoding, "(1,)", "ProfileHueSatMapEncoding (51107)",
           "0 linear, 1 sRGB; 0 if absent")
_tag_field('look_table_encoding', tr.get_look_table_encoding, "(1,)", "ProfileLookTableEncoding (51108)",
           "0 linear, 1 sRGB; 0 if absent")
_tag_field('camera_calibration_signature', tr.get_camera_calibration_signature, "object",
           "CameraCalibrationSignature (50931)", "None if absent")
_tag_field('profile_calibration_signature', tr.get_profile_calibration_signature, "object",
           "ProfileCalibrationSignature (50932)", "None if absent")


@_register('opcode_lists', kind='tag',
           opcode_lists=("object", "OpcodeList1 / 2 / 3 (51008 / 51009 / 51022)",
                         "Parsed opcode lists keyed by tag number"))
def _compute_opcode_lists(dng):
    return {'opcode_lists': parse_opcode_lists(dng.ifds)}


@_register(('calibration_illuminant_1', 'calibration_illuminant_2'), kind='tag',
           calibration_illuminant_1=("(1,)", "CalibrationIlluminant1 (50778)", "Light source code of illuminant 1"),
           calibration_illuminant_2=("(1,)", "CalibrationIlluminant2 (50779)", "Light source code of illuminant 2"))
def _compute_calibration_illuminants(dng):
    code1, code2 = tr.get_calibration_illuminants(dng.tags, dng.ifds)
    return {'calibration_illuminant_1': code1, 'calibration_illuminant_2': code2}


@_register(('reduction_matrix_1', 'reduction_matrix_2'), kind='tag',
           reduction_matrix_1=("(3 * planes,)", "ReductionMatrix1 (50725)", "Reduction matrix of illuminant 1"),
           reduction_matrix_2=("(3 * planes,)", "ReductionMatrix2 (50726)", "Reduction matrix of illuminant 2"))
def _compute_reduction_matrices(dng):
    mat1, mat2 = tr.get_reduction_matrices(dng.tags, dng.ifds)
    return {'reduction_matrix_1': mat1, 'reduction_matrix_2': mat2}


@_register(('forward_matrix_1', 'forward_matrix_2'), kind='tag',
           forward_matrix_1=("(9,)", "ForwardMatrix1 (50964)", "Camera -> XYZ D50 under illuminant 1"),
           forward_matrix_2=("(9,)", "ForwardMatrix2 (50965)", "Camera -> XYZ D50 under illuminant 2"))
def _compute_forward_matrices(dng):
    fm1, fm2 = tr.get_forward_matrices(dng.tags, dng.ifds)
    return {'forward_matrix_1': fm1, 'forward_matrix_2': fm2}


@_register(('color_matrix_1', 'color_matrix_2'), kind='tag',
           color_matrix_1=("(3 * planes,)", "ColorMatrix1 (50721)", "XYZ -> camera under illuminant 1; None if absent"),
           color_matrix_2=("(3 * planes,)", "ColorMatrix2 (50722)", "XYZ -> camera under illuminant 2; None if absent"))
def _compute_color_matrices(dng):
    cm1, cm2 = tr.get_color_matrices(dng.tags, dng.ifds)
    return {'color_matrix_1': cm1, 'color_matrix_2': cm2}


@_register(('camera_calibration_1', 'camera_calibration_2'), kind='tag',
           camera_calibration_1=("(planes * planes,)", "CameraCalibration1 (50723)",
                                 "Per-camera calibration of illuminant 1"),
           camera_calibration_2=("(planes * planes,)", "CameraCalibration2 (50724)",
                                 "Per-camera calibration of illuminant 2"))
def _compute_calibration_matrices(dng):
    cc1, cc2 = tr.get_calibration_matrices(dng.tags, dng.ifds)
    return {'camera_calibration_1': cc1, 'camera_calibration_2': cc2}


def calibrated_color_matrices(cm1, cm2, cc1, cc2):
    """ColorMatrixN pre-multiplied by CameraCalibrationN when the file has both, as flat lists;
    [1] * 9 for a missing ColorMatrix."""
    # ColorMatrix is (ColorPlanes, 3), CameraCalibration (ColorPlanes, ColorPlanes); 4 planes for
    # CMYG / RGBE sensors (Canon G1, Sony F828)
    def _as(raw, square):
        if raw is None:
            return None
        flat = list(np.asarray(raw, dtype=object).reshape(-1))     # a file list, or a matrix set by the user
        n = len(flat)
        shape = (int(round(n ** 0.5)),) * 2 if square else (n // 3, 3)
        return tr.safe_convert_to_float_array(flat, shape)

    out = []
    for cm_raw, cc_raw in ((cm1, cc1), (cm2, cc2)):
        cm, cc = _as(cm_raw, False), _as(cc_raw, True)
        value = (cc @ cm).flatten().tolist() if cm is not None and cc is not None else cm_raw
        out.append(value if value is not None else [1] * 9)
    return out


@_register(('calibrated_color_matrix_1', 'calibrated_color_matrix_2'), kind='derived',
           requires=('color_matrix_1', 'color_matrix_2', 'camera_calibration_1', 'camera_calibration_2'),
           calibrated_color_matrix_1=("(3 * planes,)", "`color_matrix_1`, `camera_calibration_1`",
                                      "CameraCalibration1 @ ColorMatrix1 (ColorMatrix1 without a CameraCalibration1); "
                                      "not read by the render, which applies the calibration itself"),
           calibrated_color_matrix_2=("(3 * planes,)", "`color_matrix_2`, `camera_calibration_2`",
                                      "CameraCalibration2 @ ColorMatrix2 (ColorMatrix2 without a CameraCalibration2); "
                                      "not read by the render, which applies the calibration itself"))
def _compute_calibrated_color_matrices(dng):
    cm1, cm2 = calibrated_color_matrices(dng.get('color_matrix_1'), dng.get('color_matrix_2'),
                                         dng.get('camera_calibration_1'), dng.get('camera_calibration_2'))
    return {'calibrated_color_matrix_1': cm1, 'calibrated_color_matrix_2': cm2}


@_register('_default_shadows', kind='derived',
           _default_shadows=("(1,)", None, "Shadows of the DNG SDK's default render (constant 5.0)"))
def _compute_default_shadows(dng):
    return {'_default_shadows': 5.0}


@_register('support_overrange', kind='control',
           support_overrange=("(1,)", None, "Render setting: allow values outside [0, 1] (default False)"))
def _compute_support_overrange(dng):
    return {'support_overrange': False}


@_register('exposure', kind='control',
           exposure=("(1,)", None, "Exposure in EV, the DNG SDK's Exposure slider: moves the exposure ramp and the "
                                   "tone table (default 0)"))
def _compute_exposure(dng):
    return {'exposure': 0.0}


@_register('scene_gain', kind='control',
           scene_gain=("(1,)", None, "Linear gain on the scene light k > 0: the image as if the sensor had received "
                                     "k times the light, with the white-balance clip point scaled by min(1, 1/k) "
                                     "(default 1)"))
def _compute_scene_gain(dng):
    return {'scene_gain': 1.0}


@_register('rgb_tables', kind='tag',
           rgb_tables=("object", "RGBTables (52543)",
                       "RGBTables of the default profile plus the semantic masks its tables name, or None if absent "
                       "(the common case: one tag lookup, no mask is decoded)"))
def _compute_rgb_tables(dng):
    rgb = tr.get_rgb_tables(dng.tags, dng.ifds, image_path=dng.path)
    if rgb is None:
        return {'rgb_tables': None}
    from .dng_raw import read_semantic_masks
    names = [t['name'] for t in rgb['tables'] if t['name']]
    try:
        rgb['masks'] = read_semantic_masks(dng.path, names) if names else {}
    except Exception:
        rgb['masks'] = {}
    return {'rgb_tables': rgb}


@_register('_profile_gain_table_map_raw', kind='tag', internal=True,
           _profile_gain_table_map_raw=("object", "ProfileGainTableMap2 / ProfileGainTableMap (52544 / 52525)",
                                        "Parsed tag, or None if absent; 'profile_gain_table_map' is the form "
                                        "the render reads"))
def _compute_profile_gain_table_map_raw(dng):
    pg2 = tr.get_profile_gain_table_map2(dng.tags, dng.ifds, image_path=dng.path)
    if pg2 is not None:
        return {'_profile_gain_table_map_raw': pg2}
    pg = tr.get_profile_gain_table_map(dng.tags, dng.ifds, image_path=dng.path)
    return {'_profile_gain_table_map_raw': pg}


@_register(('original_height', 'original_width'), kind='derived',
           original_height=("(1,)", "the raw image", "Height of the visible raw image in pixels"),
           original_width=("(1,)", "the raw image", "Width of the visible raw image in pixels"))
def _compute_original_size(dng):
    # read with tifffile and imagecodecs so that LinearRaw DNGs still report a size
    from .dng_raw import read_raw_visible

    if header_peek_enabled():
        # common compressions: the size follows from the page header, no decode
        shape = dng.raw_info()['visible_shape']
        if shape is not None:
            return {'original_height': shape[0], 'original_width': shape[1]}

    height = None
    width = None
    try:
        raw_image = read_raw_visible(dng.path)
    except Exception:
        raw_image = None

    if raw_image is not None and hasattr(raw_image, 'shape') and len(raw_image.shape) >= 2:
        height = int(raw_image.shape[0])
        width = int(raw_image.shape[1])

    return {'original_height': height, 'original_width': width}


@_register(('_stage1_height', '_stage1_width'), kind='derived',
           _stage1_height=("(1,)", None, "Height of the full raw page (reference stage-1 image, before the "
                                         "ActiveArea crop)"),
           _stage1_width=("(1,)", None, "Width of the full raw page (reference stage-1 image, before the "
                                        "ActiveArea crop)"))
def _compute_stage1_size(dng):
    # header read only; OpcodeList1 geometry is relative to the uncropped raw
    from .dng_raw import peek_raw_shape
    shape = dng.raw_info()['shape'] if header_peek_enabled() else peek_raw_shape(dng.path)
    return {'_stage1_height': shape[0] if shape else None,
            '_stage1_width': shape[1] if shape else None}


@_register('raw_is_float', kind='derived',
           raw_is_float=("(1,)", "the raw image", "True for floating-point raws (SampleFormat 3, e.g. HDRMerge); the reference "
                                       "implementation then keeps stages 2-3 in float32 instead of uint16"))
def _compute_raw_is_float(dng):
    from .dng_raw import peek_raw_is_float
    return {'raw_is_float': dng.raw_info()['is_float'] if header_peek_enabled() else peek_raw_is_float(dng.path)}


@_register('raw_is_enhanced', kind='derived',
           raw_is_enhanced=("(1,)", "the raw image", "True when the DNG carries an enhanced image (NewSubFileType 16), which the "
                                          "reference implementation renders as a float stage-3 image in place of the "
                                          "raw"))
def _compute_raw_is_enhanced(dng):
    from .dng_raw import peek_raw_is_enhanced
    return {'raw_is_enhanced': dng.raw_info()['is_enhanced'] if header_peek_enabled()
            else peek_raw_is_enhanced(dng.path)}


@_register('_stage1_halo', requires=('opcode_lists',), kind='derived',
           _stage1_halo=("object", None, "2-pixel (6 with bad rectangles) stage-1 raw ring around the ActiveArea, "
                                         "only for DNGs whose OpcodeList1 has a bad-pixel opcode (decodes the raw)"))
def _compute_stage1_halo(dng):
    # only OpcodeList1 bad-pixel opcodes read outside the ActiveArea, so only those DNGs decode again
    l1 = (dng.get('opcode_lists') or {}).get(51008) or {}
    if not (4 in l1 or 5 in l1):
        return {'_stage1_halo': None}
    from .dng_raw import read_stage1_halo
    # bad-rectangle repair reads 4 pixels out, from points repaired from 2 pixels further: 6
    rects = any(getattr(o, 'data', None) and o.data.get('bad_rects') for o in l1.get(5, ()))
    try:
        return {'_stage1_halo': read_stage1_halo(dng.path, pad=6 if rects else 2)}
    except Exception:
        return {'_stage1_halo': None}


@_register('_stage1_frame', requires=('opcode_lists',), kind='derived',
           _stage1_frame=("object", None, "The whole stage-1 raw page (uint16 codes, or float32 for float raws; "
                                          "(H, W) or (H, W, planes)), only for DNGs whose OpcodeList1 has a "
                                          "TrimBounds or a warp (decodes the raw)"))
def _compute_stage1_frame(dng):
    # a TrimBounds in OpcodeList1 moves the raw page's origin and a warp there reads the whole
    # page, so that list runs on the page
    l1 = (dng.get('opcode_lists') or {}).get(51008) or {}
    if not any(k in l1 for k in (1, 2, 6, 14)):
        return {'_stage1_frame': None}
    from .dng_raw import read_stage1_frame
    try:
        return {'_stage1_frame': read_stage1_frame(dng.path)}
    except Exception:
        return {'_stage1_frame': None}


@_register(('pixel_aspect_ratio', '_pixel_aspect_ratio_stage2'), kind='derived',
           requires=('default_scale', 'cfa_layout'),
           pixel_aspect_ratio=("object (float)", None,
                               "Pixel aspect ratio of the radial opcodes in OpcodeList3: "
                               "(DefaultScaleH / RawToFullScaleH) / (DefaultScaleV / RawToFullScaleV)"),
           _pixel_aspect_ratio_stage2=("object (float)", None,
                                       "Pixel aspect ratio for OpcodeList1/2, before demosaic sets "
                                       "RawToFullScale: DefaultScaleH / DefaultScaleV"))
def _compute_pixel_aspect_ratio(dng):
    # The radial opcodes (WarpRectilinear, FixVignetteRadial) measure radius in square-pixel units.
    # RawToFullScale is the stage 3 / stage 2 size ratio (the staggered-CFA doubling: rows for
    # CFALayout 2/3, columns for 4/5). It is 1 until the demosaic, so OpcodeList1/2 see DefaultScale only.
    ds = dng.get('default_scale')
    try:
        dsh, dsv = float(ds[0]), float(ds[1])
    except (TypeError, ValueError, IndexError):
        dsh = dsv = 1.0
    if dsh <= 0 or dsv <= 0:
        dsh = dsv = 1.0
    layout = dng.get('cfa_layout')
    try:
        layout = int(layout[0] if isinstance(layout, (list, tuple)) else layout)
    except (TypeError, ValueError, IndexError):
        layout = 1
    r2f_v, r2f_h = (2.0, 1.0) if layout in (2, 3) else (1.0, 2.0) if layout in (4, 5) else (1.0, 1.0)
    return {'pixel_aspect_ratio': (dsh / r2f_h) / (dsv / r2f_v),
            '_pixel_aspect_ratio_stage2': dsh / dsv}


@_register('profile_gain_table_map', kind='tag',
           requires=('_profile_gain_table_map_raw', 'default_crop_origin',
                     'default_crop_size', 'baseline_exposure', 'support_overrange'),
           profile_gain_table_map=("object", "ProfileGainTableMap2 / ProfileGainTableMap (52544 / 52525)",
                                   "The gain table map with the render parameters it needs (map origin and "
                                   "spacing, input weights, gamma)"))
def _compute_profile_gain_table_map(dng):
    meta = {
        'profile_gain_table_map': dng.get('_profile_gain_table_map_raw'),
        'default_crop_origin': dng.get('default_crop_origin'),
        'default_crop_size': dng.get('default_crop_size'),
        'baseline_exposure': dng.get('baseline_exposure'),
        'support_overrange': dng.get('support_overrange'),
    }
    parms = {}
    dv.calculate_profile_gain_table_map_parms(meta, parms)
    return {'profile_gain_table_map': parms['profile_gain_table_map']}


@_register(('color_matrix_3', 'forward_matrix_3', 'camera_calibration_3',
            'calibration_illuminant_3', 'illuminant_data'), kind='tag',
           color_matrix_3=("(3 * planes,)", "ColorMatrix3 (52531)", "XYZ -> camera under illuminant 3; None if absent"),
           forward_matrix_3=("(9,)", "ForwardMatrix3 (52532)", "None if absent"),
           camera_calibration_3=("(planes * planes,)", "CameraCalibration3 (52530)", "None if absent"),
           calibration_illuminant_3=("(1,)", "CalibrationIlluminant3 (52529)", "None if absent"),
           illuminant_data=("object", "IlluminantData1 / 2 / 3 (52533 / 52534 / 52535)",
                            "(xy1, xy2, xy3) white points for CalibrationIlluminant == Other (255); None per light "
                            "when absent"))
def _compute_triple_illuminant(dng):
    from .exif.parser import get_tag_values_from_ifds as gv
    import struct
    with open(dng.path, 'rb') as f:
        order = '<' if f.read(1) == b'I' else '>'

    def illuminant(tag):
        v = gv(tag, dng.ifds)
        if v is None:
            return None
        raw = bytes(v) if isinstance(v, (bytes, bytearray)) else b''.join(
            x if isinstance(x, (bytes, bytearray)) else bytes([int(x)]) for x in v)
        if len(raw) < 2:
            return None
        kind = struct.unpack(order + 'H', raw[:2])[0]
        if kind == 0 and len(raw) >= 18:            # x-y type: two RATIONALs
            xn, xd, yn, yd = struct.unpack(order + 'IIII', raw[2:18])
            return (xn / xd, yn / yd) if xd and yd else None
        raise NotImplementedError(
            f"IlluminantData spectrum type ({kind}) in {dng.path} is not supported "
            f"(needs the CIE 1931 2-degree observer table); only x-y data is.")

    code3 = gv(52529, dng.ifds)
    return {
        'color_matrix_3': gv(52531, dng.ifds),
        'forward_matrix_3': gv(52532, dng.ifds),
        'camera_calibration_3': gv(52530, dng.ifds),
        'calibration_illuminant_3': code3,
        'illuminant_data': (illuminant(52533), illuminant(52534), illuminant(52535)),
    }


_WHITE_POINT_REQUIRES = (
    'as_shot_neutral', 'as_shot_white_xy',
    'calibration_illuminant_1', 'calibration_illuminant_2',
    'color_matrix_1', 'color_matrix_2',
    'forward_matrix_1', 'forward_matrix_2',
    'reduction_matrix_1', 'reduction_matrix_2',
    'camera_calibration_1', 'camera_calibration_2', 'analog_balance',
    'camera_calibration_signature', 'profile_calibration_signature',
    'color_matrix_3', 'forward_matrix_3', 'camera_calibration_3',
    'calibration_illuminant_3', 'illuminant_data',
)


@_register(('hue_sat_map_weight', 'scene_white_xy', 'camera_neutral', 'camera_to_rgb_matrix', 'camera_to_xyz_matrix',
            'color_channels', 'num_illuminants'), kind='derived',
           requires=_WHITE_POINT_REQUIRES,
           hue_sat_map_weight=("(1,)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "Weight of hsv_lut_1 in the HueSatMap blend "
                                             "(hsv_lut_1 * w + hsv_lut_2 * (1 - w))"),
           scene_white_xy=("(2,)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "Scene white point xy: solved from AsShotNeutral, else AsShotWhiteXY, "
                                         "else D55"),
           camera_neutral=("(planes,)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "Camera white, the white-balance clip point (the reference "
                                              "implementation's fCameraWhite)"),
           camera_to_rgb_matrix=("(2, 3, planes)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "(camera -> XYZ D50, camera -> linear ProPhoto RGB)"),
           camera_to_xyz_matrix=("(3, planes)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "Camera RGB -> XYZ D50 (the first matrix of "
                                                      "camera_to_rgb_matrix)"),
           color_channels=("(1,)", "`color_matrix_1`", "Number of camera color channels (rows of ColorMatrix1)"),
           num_illuminants=("(1,)", "the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...)", "Calibration illuminants the color computation used (1, 2 or 3)"))
def _compute_color_spec(dng):
    from .color_spec import compute_color_spec
    return compute_color_spec({key: dng.get(key) for key in _WHITE_POINT_REQUIRES})


@_register('cfa_samples_per_pixel', kind='derived', requires=('white_level', 'cfa_pattern', 'black_level'),
           cfa_samples_per_pixel=("(1,)", None, "Planes of a CFA raw (>1 for sensors that store more than one sample per "
                                                "pixel; the reference implementation demosaics plane 0 only); 1 for "
                                                "single-plane CFA and LinearRaw"))
def _compute_cfa_samples_per_pixel(dng):
    meta = {k: dng.get(k) for k in ('white_level', 'cfa_pattern', 'black_level')}
    return {'cfa_samples_per_pixel': dv.detect_samples_per_pixel(meta)}


_EXPOSURE_CURVE_PROVIDES = (
    'render_baseline_exposure', 'shadows', '_stage3_gain',
    '_exposure_ramp_white', '_exposure_ramp_black', '_exposure_ramp_slope', '_exposure_ramp_radius',
    '_exposure_ramp_qscale', 'total_exposure_ev',
)

_EXPOSURE_CURVE_REQUIRES = (
    'exposure', 'baseline_exposure', 'baseline_exposure_offset', 'shadow_scale', 'support_overrange',
    'colorimetric_reference', 'default_black_render', 'black_level', 'white_level', 'cfa_pattern',
)


@_register(_EXPOSURE_CURVE_PROVIDES, kind='derived', requires=_EXPOSURE_CURVE_REQUIRES,
           render_baseline_exposure=("(1,)", "`baseline_exposure`, `baseline_exposure_offset`", "Baseline exposure the render applies (EV): BaselineExposure + "
                                                   "BaselineExposureOffset - log2(stage-3 gain)"),
           shadows=("(1,)", "`colorimetric_reference`, `default_black_render`", "Shadows of the exposure curve, from ColorimetricReference and DefaultBlackRender "
                                  "(5 or 0)"),
           _stage3_gain=("(1,)", None, "Stage-3 merge gain (2^BaselineExposure for multi-plane raws, else 1)"),
           _exposure_ramp_white=("(1,)", None, "Exposure ramp white point"),
           _exposure_ramp_black=("(1,)", None, "Exposure ramp black point"),
           _exposure_ramp_slope=("(1,)", None, "Exposure ramp slope"),
           _exposure_ramp_radius=("(1,)", None, "Exposure ramp shadow toe radius"),
           _exposure_ramp_qscale=("(1,)", None, "Exposure ramp shadow toe quadratic scale"),
           total_exposure_ev=("(1,)", "`exposure`, `baseline_exposure`, `baseline_exposure_offset`", "exposure + render_baseline_exposure (EV)"))
def _compute_exposure_curve_params(dng):
    meta = {k: dng.get(k) for k in _EXPOSURE_CURVE_REQUIRES}
    parms = {}
    dv.calculate_exposure_curve_params(meta, parms)
    return {name: parms[name] for name in _EXPOSURE_CURVE_PROVIDES}


# Key order of a full dump
DUMP_FIELD_ORDER: Tuple[str, ...] = (
    'original_height', 'original_width',
    'linearization_table', 'black_level', 'white_level', 'cfa_pattern',
    'as_shot_neutral', 'analog_balance',
    'color_matrix_1', 'color_matrix_2',
    'camera_calibration_1', 'camera_calibration_2',
    'forward_matrix_1', 'forward_matrix_2',
    'orientation', 'noise_profile',
    'hsv_lut_1', 'hsv_lut_2', 'profile_lut',
    'active_area', 'masked_area',
    'default_crop_origin', 'default_crop_size',
    'calibration_illuminant_1', 'calibration_illuminant_2',
    'reduction_matrix_1', 'reduction_matrix_2',
    'as_shot_white_xy',
    'baseline_exposure_offset', 'baseline_exposure',
    'shadow_scale', 'raw_to_preview_gain',
    'profile_tone_curve', 'exposure_bias',
    'support_overrange', 'exposure', 'scene_gain',
    'exposure_time', 'colorimetric_reference', 'default_black_render',
    'profile_gain_table_map', 'rgb_tables', 'opcode_lists',
    'scene_white_xy', 'hue_sat_map_weight', 'camera_neutral', 'camera_to_rgb_matrix', 'camera_to_xyz_matrix',
    'calibrated_color_matrix_1', 'calibrated_color_matrix_2',
    'render_baseline_exposure', 'shadows', 'total_exposure_ev',
)


EXPENSIVE_FIELDS: Tuple[str, ...] = (
)


def field_kind(name: str) -> str:
    """'tag', 'control', 'derived' or 'private' for a registered field; 'user' for any other name
    (a free-form field), 'cache' for an unregistered name starting with '_' (a stage cache)."""
    spec = FIELD_REGISTRY.get(name)
    if spec is None:
        return 'cache' if name.startswith('_') else 'user'
    return 'private' if name.startswith('_') else spec.kind


@functools.lru_cache(maxsize=1)
def field_order() -> Dict[str, int]:
    """Position of each registered field: dump order, tags and controls before derived fields."""
    kinds = {'tag': 0, 'control': 1, 'derived': 2}
    names = dumpable_field_names(include_internal=True)
    ranked = sorted(range(len(names)), key=lambda i: (kinds.get(field_kind(names[i]), 3), i))
    return {names[i]: rank for rank, i in enumerate(ranked)}


def dumpable_field_names(include_internal: bool = False) -> List[str]:
    """Every field a full ``DNGFile.dump()`` would compute, in dump order."""
    names: List[str] = []
    seen = set()
    ordered = list(DUMP_FIELD_ORDER) + [n for n in FIELD_REGISTRY if n not in DUMP_FIELD_ORDER]
    for name in ordered:
        spec = FIELD_REGISTRY.get(name)
        if spec is None or name in seen:
            continue
        if spec.internal and not include_internal:
            continue
        seen.add(name)
        names.append(name)
    return names


def dump_keys_excluding_unused_expensive(needed: Sequence[str]) -> List[str]:
    """Full dump field list minus the expensive fields ``needed`` does not name.

    Not just ``needed``: several stages read keys they do not declare (linearization_table,
    camera_neutral, black_level, ...), so extracting only the declared set would change the render.
    """
    keep = set(needed)
    # a spec's fields are kept or dropped together
    for name in list(keep):
        spec = FIELD_REGISTRY.get(name)
        if spec is not None:
            keep.update(spec.provides)
    return [name for name in dumpable_field_names()
            if name in keep or name not in EXPENSIVE_FIELDS]


def available_metadata_fields(include_internal: bool = False) -> Dict[str, str]:
    """Every extractable metadata field as ``{name: description}``; computes nothing."""
    return {name: FIELD_REGISTRY[name].descriptions.get(name, "")
            for name in dumpable_field_names(include_internal)}


def field_dependencies(name: str) -> Tuple[str, ...]:
    """Direct prerequisites of a field (empty tuple for tag fields)."""
    spec = FIELD_REGISTRY.get(name)
    if spec is None:
        raise KeyError(f"Unknown metadata field: '{name}'. "
                       f"See available_metadata_fields() for options.")
    return spec.requires


def resolve_requirements(names: Sequence[str]) -> List[str]:
    """The dependency closure of ``names`` in computation order (prerequisites first)."""
    order: List[str] = []
    visited = set()
    visiting = set()

    def visit(name: str):
        if name in visited:
            return
        if name in visiting:
            raise RuntimeError(f"Circular metadata field dependency involving '{name}'")
        spec = FIELD_REGISTRY.get(name)
        if spec is None:
            raise KeyError(f"Unknown metadata field: '{name}'. "
                           f"See available_metadata_fields() for options.")
        visiting.add(name)
        for dep in spec.requires:
            visit(dep)
        visiting.discard(name)
        for provided in spec.provides:
            if provided not in visited:
                visited.add(provided)
                order.append(provided)

    for name in names:
        visit(name)
    return order


def field_reference_table() -> str:
    """Markdown table of every public field, generated from the registry.

    One row per public field: tags and controls first, then derived fields. Shapes are per image
    (``Metadata`` adds the batch dimension N in front).
    """
    from .learnable import LEARNABLE_FIELDS
    rows = {'tag': [], 'control': [], 'derived': []}
    for name in dumpable_field_names():
        kind = field_kind(name)
        if kind == 'private':
            continue
        spec = FIELD_REGISTRY[name]
        if kind == 'tag':
            source = spec.sources.get(name, "")
        elif kind == 'control':
            source = "user control"
        else:
            deps = spec.sources.get(name) or ", ".join(f"`{d}`" for d in spec.requires if not d.startswith('_'))
            source = "derived from " + deps
        rows[kind].append(f"| `{name}` | {kind} | {spec.shapes.get(name, '')} | {source} | "
                          f"{'yes' if name in LEARNABLE_FIELDS else 'no'} |")
    head = ["| Field | Kind | Shape | Source | Learnable |", "|---|---|---|---|---|"]
    return "\n".join(head + rows['tag'] + rows['control'] + rows['derived']) + "\n"
