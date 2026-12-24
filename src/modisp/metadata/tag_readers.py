"""Tag-level DNG/EXIF readers.

Each reader takes two already-parsed structures:

- ``tags``: name-keyed dict from ``exifread.process_file``
- ``ifds``: tag-number-keyed IFDs from ``modisp.metadata.exif.parse_exif``, the fallback for
  tags exifread does not expose
"""

from fractions import Fraction
import struct

import numpy as np

from .exif.parser import parse_exif, get_tag_values_from_ifds
from .exif.opcodes import _find_raw_ifd


def get_tag_values_from_ifd0(tag_num, ifds):
    """Values of ``tag_num`` in IFD 0 only (the first IFD parsed), or None."""
    if not ifds:
        return None
    ifd0 = next(iter(ifds.values()))
    return ifd0.tags[tag_num].values if tag_num in ifd0.tags else None


def get_values(tags, possible_keys):
    """Values of the last matching key in ``tags``, or None.

    A rational with a zero denominator reads as 0 (as in the DNG SDK); exifread keeps n/0.
    """
    values = None
    for key in possible_keys:
        if key in tags.keys():
            values = tags[key].values
    if isinstance(values, (list, bytes, bytearray)) and len(values) == 0:
        # exifread lists some large tags with no values; the caller's IFD scan reads them.
        values = None
    if isinstance(values, list) and any(getattr(v, 'denominator', 1) == 0 for v in values):
        values = [Fraction(0) if getattr(v, 'denominator', 1) == 0 else v for v in values]
    return values


def get_raw_tag_values(tags, ifds, possible_keys, tag_num):
    """Values of a raw-IFD tag, read from the IFD the pixels and opcodes come from.

    The main raw IFD (``_find_raw_ifd``) wins, so a reduced-resolution IFD or IFD0 that carries its
    own copy of the tag cannot supply values for the main raw. Without a raw IFD, or when it lacks
    the tag, falls back to the IFD0 exifread value, then the first IFD that has the tag. A rational
    with a zero denominator reads as 0, as in ``get_values``.
    """
    raw_ifd = _find_raw_ifd(ifds) if ifds else None
    tag = raw_ifd.tags.get(tag_num) if raw_ifd is not None else None
    if tag is not None and len(tag.values) > 0:
        values = tag.values
        if isinstance(values, list) and tag.zero_den:
            values = [Fraction(0) if i in tag.zero_den else v for i, v in enumerate(values)]
        return values
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(tag_num, ifds)
    return vals


def safe_convert_to_float_array(data, shape):
    """Metadata values (Fractions, 'num/den' strings) as a float64 array of ``shape``."""
    if data is None:
        return None
    values = []
    for val in data:
        if isinstance(val, str) and '/' in val:
            num, den = val.split('/', 1)
            values.append(float(num) / float(den) if float(den) != 0 else 0.0)
        elif hasattr(val, 'numerator') and hasattr(val, 'denominator'):
            values.append(float(val))
        else:
            values.append(float(val))
    return np.array(values, dtype=np.float64).reshape(shape)


def get_linearization_table(tags, ifds):
    # LinearizationTable (50712) is in the raw SubIFD, which the flat exifread dict
    # does not expose, so scan the IFDs. When it is in IFD0,
    # exifread lists the tag with no values, which must not hide the table.
    possible_keys = ['Image Tag 0xC618', 'Image Tag 50712', 'LinearizationTable', 'Image LinearizationTable']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50712)
    return vals


def _sdk_round_blacks(vals, signed):
    """Round black levels / deltas to 1/256, as the DNG SDK stores them (Set_real64 (x, 256)).

    BlackLevel is unsigned (<= 0 -> 0, half-up); the deltas are signed (half away from zero).
    The SDK only lowers the denominator for |x| >= 7.68e6, impossible for 16-bit data.
    Integer values are returned untouched.
    """
    if vals is None:
        return None
    out = []
    for v in vals:
        x = float(v) if not isinstance(v, str) else (
            float(v.split('/')[0]) / float(v.split('/')[1]) if '/' in v else float(v))
        if x == int(x):
            out.append(v)
            continue
        if signed:
            r = int(x * 256 + 0.5) if x > 0 else int(x * 256 - 0.5)
        else:
            r = int(x * 256 + 0.5) if x > 0 else 0
        out.append(r / 256.0)
    return out


def get_black_level(tags, ifds):
    possible_keys = ['Image Tag 0xC61A', 'Image Tag 50714', 'BlackLevel', 'Image BlackLevel']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50714)
    return _sdk_round_blacks(vals, signed=False)


def get_white_level(tags, ifds):
    possible_keys = ['Image Tag 0xC61D', 'Image Tag 50717', 'WhiteLevel', 'Image WhiteLevel']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50717)
    return vals


def get_black_level_repeat_dim(tags, ifds):
    """BlackLevelRepeatDim (DNG tag 50713): (rows, cols) of the BlackLevel pattern; default (1, 1)."""
    possible_keys = ['Image Tag 0xC619', 'Image Tag 50713', 'BlackLevelRepeatDim',
                     'Image BlackLevelRepeatDim']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50713)
    if vals is None or len(vals) < 2:
        return [1, 1]
    return [int(vals[0]), int(vals[1])]


def get_black_level_delta_h(tags, ifds):
    """BlackLevelDeltaH (50715): one SRATIONAL black offset per ActiveArea column (raw SubIFD)."""
    possible_keys = ['Image Tag 0xC61B', 'Image Tag 50715', 'BlackLevelDeltaH',
                     'Image BlackLevelDeltaH']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50715)
    return _sdk_round_blacks(vals, signed=True)


def get_black_level_delta_v(tags, ifds):
    """BlackLevelDeltaV (50716): one SRATIONAL black offset per ActiveArea row (raw SubIFD)."""
    possible_keys = ['Image Tag 0xC61C', 'Image Tag 50716', 'BlackLevelDeltaV',
                     'Image BlackLevelDeltaV']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50716)
    return _sdk_round_blacks(vals, signed=True)


def get_cfa_pattern(tags, ifds):
    possible_keys = ['CFAPattern', 'Image CFAPattern']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 33422)
    return vals


def get_cfa_repeat_pattern_dim(tags, ifds):
    """CFARepeatPatternDim (33421): (rows, cols) of the CFA repeat, (2, 2) for Bayer (raw SubIFD)."""
    possible_keys = ['CFARepeatPatternDim', 'Image CFARepeatPatternDim']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 33421)
    return vals


def get_cfa_layout(tags, ifds):
    """CFALayout (50711): 1 = rectangular, 2-9 = staggered. Absent means 1.

    Layouts 2/3 offset even columns by 1/2 row (doubling the row count on interpolation);
    4/5 offset even rows by 1/2 column.
    """
    possible_keys = ['Image Tag 50711', 'CFALayout', 'Image CFALayout']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50711)
    return vals


def get_cfa_plane_color(tags, ifds):
    """CFAPlaneColor (50710): raw plane to color (0=R, 1=G, 2=B); (0, 1, 2) when absent."""
    possible_keys = ['Image Tag 50710', 'CFAPlaneColor', 'Image CFAPlaneColor']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50710)
    return vals


def get_default_crop_origin(tags, ifds):
    possible_keys = [
        'Image Tag 0xC61F', 'Image Tag 50719',
        'DefaultCropOrigin', 'Image DefaultCropOrigin'
    ]
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50719)
    return vals  # [DefaultCropOriginH, DefaultCropOriginV]


def get_default_crop_size(tags, ifds):
    possible_keys = [
        'Image Tag 0xC620', 'Image Tag 50720',
        'DefaultCropSize', 'Image DefaultCropSize'
    ]
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50720)
    return vals  # [DefaultCropSizeH, DefaultCropSizeV]


def get_default_scale(tags, ifds):
    """DefaultScale (50718): (h, v) scale factors, (1, 1) for square pixels (raw SubIFD).

    Staggered CFAs report non-unit values (e.g. (0.71, 1.42)); the DNG SDK applies them as a
    bicubic resize between the demosaiced/cropped image and the final size.
    """
    possible_keys = ['Image Tag 0xC61E', 'Image Tag 50718', 'DefaultScale',
                     'Image DefaultScale']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50718)
    return vals  # [DefaultScaleH, DefaultScaleV]


def get_exposure_time(tags, ifds):
    """EXIF ExposureTime (33434), shutter speed in seconds."""
    possible_keys = ['EXIF ExposureTime', 'ExposureTime', 'Image ExposureTime']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(33434, ifds)
    if vals:
        try:
            # a ratio string like '1/250' or a tuple
            v = vals[0]
            if isinstance(v, str) and '/' in v:
                num, den = v.split('/')
                return float(num) / float(den)
            elif isinstance(v, (list, tuple)) and len(v) == 2:
                return float(v[0]) / float(v[1])
            else:
                return float(v)
        except Exception:
            pass
    return None


def get_baseline_exposure_offset(tags, ifds):
    """BaselineExposureOffset (51109, RATIONAL, EV)."""
    possible_keys = ['BaselineExposureOffset', 'Image Tag 0xC7A5', 'Image BaselineExposureOffset']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(51109, ifds)
    return float(vals[0]) if vals else 0.0


def get_baseline_exposure(tags, ifds):
    """BaselineExposure (50730, SRATIONAL, EV)."""
    possible_keys = ['BaselineExposure', 'Image Tag 0xC62A', 'Image BaselineExposure']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(50730, ifds)
    if not vals:
        return 0.0
    # The DNG SDK re-quantizes this to a rational over 100 when storing it on the negative,
    # i.e. round(x * 100) / 100, and every consumer (exposure ramp, tone shoulder, Stage3Gain,
    # ProfileGainTableMap weight) sees the rounded value.
    t = float(vals[0]) * 100.0
    return int(t + 0.5 if t > 0.0 else t - 0.5) / 100.0


def get_exposure_bias(tags, ifds):
    """EXIF ExposureBiasValue (37380), the user's exposure compensation (not a DNG tag)."""
    possible_keys = ['EXIF ExposureBiasValue', 'ExposureBiasValue', 'Image ExposureBiasValue']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(37380, ifds)
    return float(vals[0]) if vals else 0.0


def get_shadow_scale(tags, ifds):
    """ShadowScale (50739, RATIONAL)."""
    possible_keys = ['ShadowScale', 'Image Tag 0xC633', 'Image ShadowScale']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(50739, ifds)
    s = float(vals[0]) if vals else 1.0
    # The DNG SDK only accepts 0 < s <= 1; anything else leaves the default of 1.
    return s if 0.0 < s <= 1.0 else 1.0


def get_raw_to_preview_gain(tags, ifds):
    """RawToPreviewGain (51112, DOUBLE)."""
    possible_keys = ['RawToPreviewGain', 'Image Tag 0xC7A8', 'Image RawToPreviewGain']
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(51112, ifds)
    return float(vals[0]) if vals else 1.0


def get_colorimetric_reference(tags, ifds):
    """ColorimetricReference (50879, SHORT): 0 scene-referred, 1 output-referred (ICC perceptual),
    2 output-referred HDR.
    """
    possible_keys = [
        'ColorimetricReference',
        'Image ColorimetricReference',
        'Image Tag 0xC6BF',
        '50879'
    ]
    vals = get_values(tags, possible_keys)
    if vals is None:
        vals = get_tag_values_from_ifds(50879, ifds)
    return int(vals[0]) if vals else 0


def get_default_black_render(tags, ifds):
    """DefaultBlackRender (51110, LONG): 0 Auto (subtract black), 1 None."""
    possible_keys = [
        'DefaultBlackRender',
        'Image DefaultBlackRender',
        'Image Tag 0xC7A6',
        '51110'
    ]
    vals = get_values(tags, possible_keys)
    if vals is None:
        # Profile tag: the DNG SDK reads it from IFD 0 (or a camera-profile IFD) only and
        # ignores a copy in the raw SubIFD, so don't scan every IFD.
        vals = get_tag_values_from_ifd0(51110, ifds)
    return int(vals[0]) if vals else 0


def get_as_shot_neutral(tags, ifds):
    possible_keys = ['Image Tag 0xC628', 'Image Tag 50728', 'AsShotNeutral', 'Image AsShotNeutral']
    return get_values(tags, possible_keys)


def get_calibration_illuminants(tags, ifds):
    keys1 = ['Image Tag 0xC65A', 'Image Tag 50778',
             'CalibrationIlluminant1', 'Image CalibrationIlluminant1']
    keys2 = ['Image Tag 0xC65B', 'Image Tag 50779',
             'CalibrationIlluminant2', 'Image CalibrationIlluminant2']
    code1 = get_values(tags, keys1) or get_tag_values_from_ifds(50778, ifds)
    code2 = get_values(tags, keys2) or get_tag_values_from_ifds(50779, ifds)
    return code1, code2


def get_profile_tone_curve(tags, ifds):
    """ProfileToneCurve (50940) as a list of (x, y) floats in ascending x, or None."""
    possible_keys = [
        "ProfileToneCurve",
        "Image Tag 0xC6FC",
        "Image ProfileToneCurve"
    ]
    vals = get_values(tags, possible_keys)
    if not vals:
        # exifread returns an empty list for large FLOAT curves.
        vals = get_tag_values_from_ifds(50940, ifds)

    if not vals:
        return None

    def to_float(v):
        if isinstance(v, (tuple, list)) and len(v) == 1:
            v = v[0]
        # (num, den) tuple
        if isinstance(v, (tuple, list)) and len(v) == 2 and \
           all(isinstance(c, (int, float)) for c in v):
            num, den = v
            return float(num) / float(den) if den != 0 else 0.0
        if hasattr(v, "numerator") and hasattr(v, "denominator"):
            return float(v)
        # "num/den" string
        if isinstance(v, str) and "/" in v:
            num, den = v.split("/", 1)
            return float(num) / float(den) if float(den) != 0 else 0.0
        return float(v)

    curve = []
    if all(isinstance(v, (tuple, list)) and len(v) == 2 for v in vals):
        for x_raw, y_raw in vals:
            curve.append((to_float(x_raw), to_float(y_raw)))
    else:
        # flat [x0, y0, x1, y1, ...]
        it = iter(vals)
        for x_raw, y_raw in zip(it, it):
            curve.append((to_float(x_raw), to_float(y_raw)))

    return curve


def get_reduction_matrices(tags, ifds):
    keys1 = ['Image Tag 0xC625', 'Image Tag 50725',
             'ReductionMatrix1', 'Image ReductionMatrix1']
    keys2 = ['Image Tag 0xC626', 'Image Tag 50726',
             'ReductionMatrix2', 'Image ReductionMatrix2']
    mat1 = get_values(tags, keys1) or get_tag_values_from_ifds(50725, ifds)
    mat2 = get_values(tags, keys2) or get_tag_values_from_ifds(50726, ifds)
    return mat1, mat2


def get_as_shot_white_xy(tags, ifds):
    keys = ['Image Tag 0xC629', 'Image Tag 50729',
            'AsShotWhiteXY', 'Image AsShotWhiteXY']
    vals = get_values(tags, keys)
    if vals is None:
        vals = get_tag_values_from_ifds(50729, ifds)
    return vals


def get_active_area(tags, ifds):
    possible_keys = ['Image Tag 0xC68D', 'Image Tag 50829', 'ActiveArea', 'Image ActiveArea']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50829)
    return vals


def get_masked_area(tags, ifds):
    possible_keys = ['Image Tag 0xC68E', 'Image Tag 50830', 'MaskedAreas', 'Image MaskedAreas']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 50830)
    return vals


def get_color_matrices(tags, ifds):
    possible_keys_1 = ['Image Tag 0xC621', 'Image Tag 50721', 'ColorMatrix1', 'Image ColorMatrix1']
    color_matrix_1 = get_values(tags, possible_keys_1)
    possible_keys_2 = ['Image Tag 0xC622', 'Image Tag 50722', 'ColorMatrix2', 'Image ColorMatrix2']
    color_matrix_2 = get_values(tags, possible_keys_2)
    return color_matrix_1, color_matrix_2


def get_forward_matrices(tags, ifds):
    possible_keys_1 = ['Image Tag 0xC714', 'Image Tag 50964', 'ForwardMatrix1', 'Image ForwardMatrix1']
    forward_matrix_1 = get_values(tags, possible_keys_1)
    possible_keys_2 = ['Image Tag 0xC715', 'Image Tag 50965', 'ForwardMatrix2', 'Image ForwardMatrix2']
    forward_matrix_2 = get_values(tags, possible_keys_2)
    return forward_matrix_1, forward_matrix_2


def get_calibration_matrices(tags, ifds):
    possible_keys_1 = ['Image Tag 0xC623', 'Image Tag 50723', 'CameraCalibration1', 'Image CameraCalibration1']
    camera_calibration_1 = get_values(tags, possible_keys_1)
    possible_keys_2 = ['Image Tag 0xC624', 'Image Tag 50724', 'CameraCalibration2', 'Image CameraCalibration2']
    camera_calibration_2 = get_values(tags, possible_keys_2)
    return camera_calibration_1, camera_calibration_2


def get_analog_balance(tags, ifds):
    possible_keys_1 = ['Image Tag 0xC627', 'Image Tag 50727', 'AnalogBalance', 'Image AnalogBalance']
    return get_values(tags, possible_keys_1)


def _ascii_tag(tags, ifds, keys, tag_num):
    vals = get_values(tags, keys)
    if vals is None:
        vals = get_tag_values_from_ifds(tag_num, ifds)
    if vals is None:
        return None
    if isinstance(vals, str):
        return vals.split('\x00')[0]
    raw = b''.join(v if isinstance(v, (bytes, bytearray)) else bytes([int(v)]) for v in vals)
    return raw.split(b'\x00')[0].decode('latin-1')


def get_hue_sat_map_encoding(tags, ifds):
    """ProfileHueSatMapEncoding (51107; 0 linear, 1 sRGB); profile tag, IFD 0 only."""
    vals = get_tag_values_from_ifd0(51107, ifds)
    return int(vals[0]) if vals else 0


def get_look_table_encoding(tags, ifds):
    """ProfileLookTableEncoding (51108; 0 linear, 1 sRGB); profile tag, IFD 0 only."""
    vals = get_tag_values_from_ifd0(51108, ifds)
    return int(vals[0]) if vals else 0


def get_camera_calibration_signature(tags, ifds):
    """CameraCalibrationSignature (50931); None if absent."""
    return _ascii_tag(tags, ifds, ['Image Tag 0xC6F3', 'Image Tag 50931', 'CameraCalibrationSignature'], 50931)


def get_profile_calibration_signature(tags, ifds):
    """ProfileCalibrationSignature (50932); None if absent."""
    return _ascii_tag(tags, ifds, ['Image Tag 0xC6F4', 'Image Tag 50932', 'ProfileCalibrationSignature'], 50932)


def get_orientation(tags, ifds):
    possible_tags = ['Orientation', 'Image Orientation']
    return get_values(tags, possible_tags)


def get_noise_profile(tags, ifds):
    possible_keys = ['Image Tag 0xC761', 'Image Tag 51041', 'NoiseProfile', 'Image NoiseProfile']
    vals = get_raw_tag_values(tags, ifds, possible_keys, 51041)
    return vals


def sdk_hue_sat_table(data, hues, sats, vals):
    """A ProfileHueSatMap / ProfileLookTable as the DNG SDK loads it.

    Shape is (hues, sats, vals, 3) in raw tag order (value outermost, then hue, then saturation).
    Do not transpose it: lut_utils indexes it v-major, like the SDK.

    Load rules (ReadHueSatMap):
      - if the tag holds hues*(sats-1)*vals entries, the zero-saturation column is omitted
        (skipSat0) and filled from the first saturation column;
      - every zero-saturation entry gets a value scale of exactly 1.0, whatever the file says.
    """
    hues, sats, vals = int(hues), int(sats), int(vals)
    flat = np.asarray([float(v) for v in data], dtype=np.float32)
    full = hues * sats * vals * 3
    skip_sat0 = sats > 1 and flat.size == hues * (sats - 1) * vals * 3
    if skip_sat0:
        part = flat.reshape(vals, hues, sats - 1, 3)
        table = np.zeros((vals, hues, sats, 3), dtype=np.float32)
        table[:, :, 1:] = part
        table[:, :, 0] = part[:, :, 0]          # hue shift / sat scale copied from sat 1
    elif flat.size == full:
        table = flat.reshape(vals, hues, sats, 3).copy()
    else:
        return None
    table[:, :, 0, 2] = np.float32(1.0)          # zero-saturation value scale forced to 1
    return np.ascontiguousarray(table).reshape(hues, sats, vals, 3)


def _get_hsv_lut(tags, ifds, data_tag_num):
    """ProfileHueSatMapData1 (50938) / Data2 (50939), sized by ProfileHueSatMapDims (50937).

    Returns an (h, s, v, 3) table in DNG memory order (see sdk_hue_sat_table).
    """
    dims = None
    for key in ('Image Tag 0xC6F9', 'Image Tag 50937',
                'ProfileHueSatMapDims', 'Image ProfileHueSatMapDims'):
        tag = tags.get(key)
        if tag:
            dims = list(tag.values)
            break
    if dims is None:
        raw = get_tag_values_from_ifds(50937, ifds)
        if raw:
            dims = list(raw)
    if not dims:
        return None
    hDiv, sDiv, vDiv = dims

    data = None
    raw = get_tag_values_from_ifds(data_tag_num, ifds)
    if raw:
        data = list(raw)
    if not data:
        return None

    # Not transposed to a semantic (h, s, v) array: lut_utils indexes v-major, so a
    # transpose would mix hue and value for tables with vals > 1.
    return sdk_hue_sat_table(data, hDiv, sDiv, vDiv)


def get_hsv_lut_1(tags, ifds):
    return _get_hsv_lut(tags, ifds, 50938)


def get_hsv_lut_2(tags, ifds):
    return _get_hsv_lut(tags, ifds, 50939)


def get_profile_luts(tags, ifds):
    possible_keys_1 = ['Image Tag 0xC725', 'Image Tag 50981', 'ProfileLookTableDims', 'Image ProfileLookTableDims']
    profile_dims = get_values(tags, possible_keys_1)
    if profile_dims is None:
        profile_dims = get_tag_values_from_ifds(50981, ifds)
    profile_lut = get_tag_values_from_ifds(50982, ifds)

    if profile_dims is not None and profile_lut is not None:
        h, s_, v = (int(x) for x in list(profile_dims)[:3])
        profile_lut = sdk_hue_sat_table(profile_lut, h, s_, v)

    return profile_lut


def get_raw_bytes_from_file(image_path, tag_id, ifds=None):
    """Raw bytes of a binary (UNDEFINED) tag read straight from the file, or None.

    Args:
        image_path: DNG path.
        tag_id: TIFF tag number.
        ifds: parsed ``{offset: IFD}``; pass it when available, re-parsing the EXIF tree is
            the expensive part.
    """
    try:
        ifds_dict = ifds if isinstance(ifds, dict) else parse_exif(image_path, verbose=False)

        with open(image_path, 'rb') as fid:
            fid.seek(0)
            b0 = fid.read(1)
            endian = 1 if b0 == b'M' else -1
            endian_sign = "<" if endian == -1 else ">"

            for offset, ifd in ifds_dict.items():
                if tag_id in ifd.tags:
                    tag = ifd.tags[tag_id]

                    if tag.data_format == 7:  # UNDEFINED
                        total_bytes = tag.num_values

                        if total_bytes > 4:
                            # payload stored at an offset
                            tag_offset = tag.offset + 8  # skip tag number (2) + format (2) + count (4)
                            fid.seek(tag_offset)
                            data_offset = struct.unpack(endian_sign + "I", fid.read(4))[0]
                            fid.seek(data_offset)
                            raw_data = fid.read(total_bytes)
                        else:
                            # payload stored inline
                            tag_offset = tag.offset + 8
                            fid.seek(tag_offset)
                            raw_data = fid.read(4)[:total_bytes]

                        return raw_data
        return None

    except Exception:
        return None


def get_tag_raw_bytes(tag_id, tags, ifds):
    """Raw bytes of ``tag_id`` from the exifread ``tags``, else from the IFDs, or None."""
    key_names = [f'Image Tag 0x{tag_id:X}', str(tag_id)]
    for k in key_names:
        entry = tags.get(k)
        if entry is not None and hasattr(entry, 'values'):
            raw = entry.values
            if isinstance(raw, (bytes, bytearray)):
                return raw
            try:
                if hasattr(raw, '__iter__') and not isinstance(raw, str):
                    if all(isinstance(x, int) and 0 <= x <= 255 for x in raw):
                        return bytes(raw)
            except Exception:
                pass

    ifd_list = list(ifds.values()) if isinstance(ifds, dict) else ifds
    for ifd in ifd_list:
        if hasattr(ifd, 'tags') and isinstance(ifd.tags, dict):
            if tag_id in ifd.tags:
                entry = ifd.tags[tag_id]

                if hasattr(entry, 'values') and entry.values:
                    values = entry.values
                    if isinstance(values, (bytes, bytearray)):
                        return values
                    elif isinstance(values, list):
                        try:
                            if all(isinstance(x, int) and 0 <= x <= 255 for x in values):
                                return bytes(values)
                        except Exception:
                            pass

                for attr_name in ['raw', 'data', '_raw']:
                    raw = getattr(entry, attr_name, None)
                    if raw is not None:
                        if isinstance(raw, (bytes, bytearray)):
                            return raw
                        try:
                            if hasattr(raw, '__iter__') and not isinstance(raw, str):
                                if all(isinstance(x, int) and 0 <= x <= 255 for x in raw):
                                    return bytes(raw)
                        except Exception:
                            pass

    return None


def _file_byte_order(image_path):
    """struct byte-order prefix of a TIFF/DNG file ('<' for II, '>' for MM)."""
    if image_path is None:
        return '<'
    with open(image_path, 'rb') as f:
        return '>' if f.read(1) == b'M' else '<'


def get_profile_gain_table_map(tags, ifds, image_path=None):
    """ProfileGainTableMap (52525, raw IFD) as a dict, or None if absent."""
    raw = get_tag_raw_bytes(52525, tags, ifds)

    # exifread can return empty bytes for this large UNDEFINED tag.
    if not raw and image_path is not None:
        raw = get_raw_bytes_from_file(image_path, 52525, ifds=ifds)

    if raw is None:
        return None

    # The payload is in the file's byte order (big-endian for 'MM' files), as in the SDK.
    bo = _file_byte_order(image_path)

    try:
        offset = 0
        mpv, mph = struct.unpack_from(bo + 'II', raw, offset)
        offset += 8
        msv, msh = struct.unpack_from(bo + 'dd', raw, offset)
        offset += 16
        mov, moh = struct.unpack_from(bo + 'dd', raw, offset)
        offset += 16
        mpn, = struct.unpack_from(bo + 'I', raw, offset)
        offset += 4
        miw = struct.unpack_from(bo + '5f', raw, offset)
        offset += 20

        count = mpv * mph * mpn
        fmt = bo + '{}f'.format(count)
        gains_flat = struct.unpack_from(fmt, raw, offset)
        gains = np.array(gains_flat, dtype=np.float32).reshape((mpv, mph, mpn))

        return {
            'MapPointsV': mpv,
            'MapPointsH': mph,
            'MapPointsN': mpn,
            'MapSpacingV': msv,
            'MapSpacingH': msh,
            'MapOriginV': mov,
            'MapOriginH': moh,
            'MapInputWeights': np.array(miw, dtype=np.float32),
            'DataType': None,
            'Gamma': None,
            'GainMin': None,
            'GainMax': None,
            'GainTable': gains
        }

    except Exception:
        return None


def get_profile_gain_table_map2(tags, ifds, image_path=None):
    """ProfileGainTableMap2 (52544, IFD0 or camera profile IFD) as a dict, or None if absent."""
    raw = get_tag_raw_bytes(52544, tags, ifds)

    # exifread can return empty bytes for this large UNDEFINED tag.
    if not raw and image_path is not None:
        raw = get_raw_bytes_from_file(image_path, 52544, ifds=ifds)

    if raw is None:
        return None

    # The payload is in the file's byte order (big-endian for 'MM' files), as in the SDK.
    bo = _file_byte_order(image_path)

    try:
        offset = 0
        mpv, mph = struct.unpack_from(bo + 'II', raw, offset)
        offset += 8
        msv, msh = struct.unpack_from(bo + 'dd', raw, offset)
        offset += 16
        mov, moh = struct.unpack_from(bo + 'dd', raw, offset)
        offset += 16
        mpn, = struct.unpack_from(bo + 'I', raw, offset)
        offset += 4
        miw = struct.unpack_from(bo + '5f', raw, offset)
        offset += 20
        dtype_raw, = struct.unpack_from(bo + 'I', raw, offset)
        offset += 4
        gamma, = struct.unpack_from(bo + 'f', raw, offset)
        offset += 4
        gain_min, = struct.unpack_from(bo + 'f', raw, offset)
        offset += 4
        gain_max, = struct.unpack_from(bo + 'f', raw, offset)
        offset += 4

        count = mpv * mph * mpn
        if dtype_raw == 0:
            fmt = bo + '{}B'.format(count)
        elif dtype_raw == 1:
            fmt = bo + '{}H'.format(count)
        elif dtype_raw == 2:
            fmt = bo + '{}e'.format(count)
        else:
            fmt = bo + '{}f'.format(count)

        gains_flat = struct.unpack_from(fmt, raw, offset)
        gains = np.array(gains_flat, dtype=np.float32)
        if dtype_raw in (0, 1):
            max_int = 255.0 if dtype_raw == 0 else 65535.0
            gains = gain_min + (gains / max_int) * (gain_max - gain_min)
        gains = gains.reshape((mpv, mph, mpn))

        return {
            'MapPointsV': mpv,
            'MapPointsH': mph,
            'MapPointsN': mpn,
            'MapSpacingV': msv,
            'MapSpacingH': msh,
            'MapOriginV': mov,
            'MapOriginH': moh,
            'MapInputWeights': np.array(miw, dtype=np.float32),
            'DataType': dtype_raw,
            'Gamma': gamma,
            'GainMin': gain_min,
            'GainMax': gain_max,
            'GainTable': gains
        }

    except Exception:
        return None


# ColorPrimaries / GammaEncoding tag values -> names. The tag's numbering is not the
# enum order (primaries: 2 is Display P3, 4 is ProPhoto).
RGB_TABLE_PRIMARIES = {0: 'srgb', 1: 'adobe', 2: 'p3', 3: 'rec2020', 4: 'prophoto'}
RGB_TABLE_GAMMAS = {0: 'linear', 1: 'srgb', 2: 'gamma_1_8', 3: 'gamma_2_2', 4: 'rec2020'}


def parse_rgb_tables(raw, byte_order='<', is_draft=False):
    """Parse an RGBTables payload as the DNG SDK does.

    Returns None for an empty tag (NumTables 0, a no-op) and raises ValueError for anything
    the SDK rejects (ThrowBadFormat). Samples are uint16, shape (d, d, d, 3) with R outermost;
    u8 entries are scaled by 257, float entries become round(65535 * v) cast to uint16. The
    header is read in the file's byte order, the samples in host order (little endian), as in
    the SDK.
    """
    raw = bytes(raw)
    pos = 0

    def need(n):
        if pos + n > len(raw):
            raise ValueError("Truncated RGBTables tag")

    need(4)
    num, = struct.unpack_from(byte_order + 'I', raw, pos)
    pos += 4
    if num == 0:
        return None
    if num > 20:
        raise ValueError("RGBTables: numTables too large")
    method = 0
    if not is_draft:
        need(4)
        method, = struct.unpack_from(byte_order + 'I', raw, pos)
        pos += 4
        if method not in (0, 1):
            raise ValueError("RGBTables: invalid composite method")
    tables = []
    for _ in range(num):
        need(2)
        name_len, = struct.unpack_from(byte_order + 'H', raw, pos)
        pos += 2
        need(name_len)
        name = raw[pos:pos + name_len].split(b'\0')[0].decode('utf-8', 'replace')
        pos += name_len
        need(5)
        divisions, pixel_type, gamma, primaries, gamut = raw[pos:pos + 5]
        pos += 5
        if not 2 <= divisions <= 32:
            raise ValueError("Invalid Divisions in RGBTables")
        if pixel_type > 2:
            raise ValueError("Invalid PixelType in RGBTables")
        if gamma not in RGB_TABLE_GAMMAS or primaries not in RGB_TABLE_PRIMARIES or gamut not in (0, 1):
            raise ValueError("Unsupported GammaEncoding / ColorPrimaries / GamutExtension in RGBTables")
        count = divisions ** 3 * 3
        size = (1, 2, 4)[pixel_type]
        need(count * size)
        block = raw[pos:pos + count * size]
        pos += count * size
        if pixel_type == 0:
            samples = np.frombuffer(block, np.uint8).astype(np.uint16) * np.uint16(257)
        elif pixel_type == 1:
            samples = np.frombuffer(block, '<u2').astype(np.uint16)
        else:
            v = (np.frombuffer(block, '<f4').astype(np.float32) * np.float32(65535.0)).astype(np.float64)
            # round half away from zero (real64), then the SDK's implicit int32 -> uint16 wrap
            r = np.where(v > 0, np.trunc(v + 0.5), np.trunc(v - 0.5))
            samples = r.astype(np.int64).astype(np.uint16)
        tables.append({
            'name': name,
            'divisions': int(divisions),
            'gamma': RGB_TABLE_GAMMAS[gamma],
            'primaries': RGB_TABLE_PRIMARIES[primaries],
            'gamut_extend': bool(gamut),
            'samples': samples.reshape(divisions, divisions, divisions, 3),
        })
    if sum(1 for t in tables if not t['name']) > 1:
        raise ValueError("Only one table in RGBTables can have empty semantic name")
    return {'sequential': method == 1, 'tables': tables}


def get_rgb_tables(tags, ifds, image_path=None):
    """RGBTables of the default (IFD 0) camera profile, or None.

    The SDK renders with the profile built from IFD 0's tags; copies in ExtraCameraProfiles
    (e.g. an HDR variant) are not used. A malformed tag gives None here, where the SDK would
    reject the file.
    """
    for code, draft in ((52543, False), (52539, True)):
        raw = get_tag_values_from_ifd0(code, ifds)
        if raw is not None and not isinstance(raw, (bytes, bytearray)):
            raw = None
        if raw is None or len(raw) == 0:
            continue
        try:
            return parse_rgb_tables(raw, _file_byte_order(image_path), is_draft=draft)
        except (ValueError, struct.error):
            return None
    return None
