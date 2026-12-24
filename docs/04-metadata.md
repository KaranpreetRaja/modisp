# Metadata

This page is for reading and changing the values a render uses. Every stage reads its parameters from a
`modisp.Metadata`: black and white levels, the CFA pattern, the camera neutral, the color matrices, the profile
tables, the opcode lists and so on. To fit metadata by gradient descent, see [05-gradients.md](05-gradients.md).

## Read metadata

`read_metadata` takes one path or a list of paths and returns one `Metadata` that holds all of them.

```python
import modisp

meta = modisp.read_metadata("photo.dng")
print(meta)
# Metadata(batch_size=1, fields=57, derived=18)

print(meta["as_shot_neutral"], meta["black_level"], meta["orientation"])
# tensors with the batch dimension first: (1, 3), (1, 4) on a Bayer DNG, (1, 1)
```

`load_raw` returns the raw image together with the same metadata, and `pipe(raw, meta)` equals rendering the path.
Like `read_metadata`, it takes a list of paths too, and then returns a list of tensors (the sizes may differ) and
one `Metadata` for all files.

`load_raw(path)` gives a float32 raw divided by 65535. `values="stored"` gives the uint16 integers and
`values="linear"` the linearized raw, and with `"linear"` you must use the `meta` that comes back
([01-rendering.md](01-rendering.md#render-from-a-raw-tensor)).

A pipeline whose stages read no metadata accepts `{}` without a word. `None` also runs, with one warning
(`no metadata given; pass {} if the pipeline needs none`). A required field that is missing still raises
`MissingMetadataError`.

`"as_shot_neutral" in meta` tests for a field. `meta[name]` raises `KeyError` for a missing field, and
`meta.get(name, default=None)` returns `default` instead, as a dict does.

`meta.keys()` lists the fields: the DNG tags and the user controls.

- A tag field is named after its DNG tag in snake case and holds the value as the file stores it (`color_matrix_1`
  is the ColorMatrix1 tag, `baseline_exposure` the BaselineExposure tag).
- The user controls are always present with their neutral value: `exposure` (EV, like the exposure slider of the DNG
  SDK, 0) and `scene_gain` (a linear gain on the scene light, 1).
- `meta.keys(derived=True)` adds the fields the library derives from them by the rules of the DNG specification, such
  as `camera_to_xyz_matrix`, `camera_neutral`, `render_baseline_exposure`, `total_exposure_ev` and
  `calibrated_color_matrix_1`. Setting a field recomputes the derived fields that depend on it. Setting or learning
  `camera_to_rgb_matrix` (the pair) sets `camera_to_xyz_matrix` to its XYZ half, which `StandardPipeline` reads.

Names that start with an underscore are left out of `keys()`. Some are internal steps of a derivation
(`_stage3_gain`, `_exposure_ramp_slope`, ...). Others are caches that stages fill in during a call, and are not part
of the file's metadata. `meta[name]` reads both.

Every field is in the [field reference](#field-reference) at the end of this page.

## Edit fields

`meta.replace(**fields)` returns a copy with the fields set, and `meta[name] = value` sets one in place. Both
recompute the fields derived from the one you set, so changing `as_shot_neutral` also updates the white-balance
matrix and the clip point.

```python
raw, meta = modisp.load_raw("photo.dng")

warmer = meta.replace(as_shot_neutral=[0.40, 1.0, 0.65])
brighter = meta.replace(exposure=1.0)            # +1 EV, like the exposure slider of the DNG SDK
srgb = modisp(raw, warmer)
```

`scene_gain` changes the exposure as if the sensor had received more or less light. It is a linear gain on the scene
light, applied after demosaicing. The white-point clip scales with it, so clipped highlights stay neutral when the
image is darkened.

```python
darker = meta.replace(scene_gain=0.5)             # one stop less light
srgb = modisp(raw, darker)
```

A field that no stage reads can carry data for your own stages. It needs no declaration
([02-pipelines.md](02-pipelines.md#write-a-custom-stage) shows a stage that reads one):

```python
tagged = meta.replace(brightness=1.2)
print(tagged["brightness"])
# tensor([[1.2000]])
```

A plain dictionary of fields is also accepted by `pipe(raw, fields)`, for example the result of `dng.dump()`
([below](#read-single-fields)). The dictionary is used as it is: derived fields are not recomputed from the source
fields in it. Use `replace` to edit values.

To override a field for every render of a pipeline, use `pipe.set_metadata`
([02-pipelines.md](02-pipelines.md#set-metadata-on-a-pipeline-or-a-stage)).

`meta.learnable(...)` leaves `meta` alone and returns a `LearnableMetadata` module
([05-gradients.md](05-gradients.md#fit-metadata-to-a-target-image)). Its live view `fit.metadata` reads the learnable
fields from the parameters of the module.

- `fit.metadata[name] = value` writes into the parameter.
- `replace` leaves the parameter alone. In the copy, that field is a plain value, and the other learnable fields
  still read the parameters of the module.
- `get` and `[]` always return the same current value.

## Use a batch of metadata

A batch of images from different cameras shares one `Metadata`. Fields with the same shape in every image are
stacked into one tensor. A field whose shape differs between images (for example `black_level`, when the cameras
have different numbers of black levels) is kept as a list, and a `MetadataWarning` says so.

```python
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    metas = modisp.read_metadata(["im1.dng", "im2.dng", "photo.dng"])

print(metas.batch_size, metas["as_shot_neutral"].shape)
# 3 torch.Size([3, 3])
print(metas["baseline_exposure"][1])                   # value of image 1
print(metas.per_image("black_level"))                  # one entry per image, whatever the layout
# [[2047.0, 2047.0, 2047.0, 2047.0], [0.0], [0.0]]

second = metas.select([1])                             # a new Metadata with image 1 only
both = modisp.Metadata.stack([meta, second])           # batch_size 2
cpu = metas.to("cpu")                                  # moves every tensor and every value it holds
```

`select`, `stack`, `to` and `replace` return new objects and leave the original unchanged.

- `select` raises `IndexError` for an index outside the batch. A value added with `add(key, value, shared=True)` has
  no batch dimension, and `select` leaves it as it is. Other values are indexed along their first dimension.
- `to("mps")` stores float64 values as float32, because MPS has no float64.
- `replace` and `meta[key] = value` raise `ValueError` when a value does not have the size of the field.

A value can be given for a batch in one of four ways:

```python
import torch

metas = modisp.read_metadata(["im1.dng", "im2.dng"])      # warns about black_level, as above

a = metas.replace(exposure=0.5)                              # one value for every image
b = metas.replace(exposure=torch.tensor([[0.0], [1.0]]))     # one value per image, shaped (N, 1)
c = metas.replace(as_shot_neutral=[[0.4, 1.0, 0.6],          # one row per image
                                   [0.5, 1.0, 0.5]])
d = metas.replace(exposure=[0.0, 1.0])                       # one scalar per image
```

Pass the edited metadata to a render, and the stages see the new values:

```python
out = modisp(["im1.dng", "im2.dng"], b)      # a list: one (3, h, w) tensor per file
# im1 renders with exposure 0 and im2 with +1 EV
```

## Read single fields

`modisp.metadata.DNGFile` reads a file lazily. It computes only the fields you ask for and what they depend on, and
returns Python objects instead of tensors.

```python
from modisp.metadata import DNGFile

dng = DNGFile("photo.dng")
print(dng.get("white_level"), dng.get("cfa_pattern"))
# for example [4095] [0, 1, 1, 2]

fields = DNGFile.available_fields()        # {name: description}, computes nothing
print(len(fields), fields["noise_profile"])
# 87 Noise profile coefficients

print(DNGFile.field_dependencies("camera_neutral")[:3])
# ('as_shot_neutral', 'as_shot_white_xy', 'calibration_illuminant_1')

values = dng.dump()                        # every field, as a dict
```

`dng.get(name, default)` returns `default` instead of raising `KeyError` when `name` is not a field, like
`Metadata.get`.

## Read opcode lists

`opcode_lists` holds the DNG opcodes of each image. For one image it is a dictionary from the list tag (51008, 51009
and 51022 for OpcodeList1, 2 and 3) to a dictionary from opcode id to the opcodes of that id, in file order.

```python
raw, meta = modisp.load_raw("phone.dng")
lists = meta.per_image("opcode_lists")[0]

for tag, by_id in lists.items():
    for opcode_id, ops in by_id.items():
        print(tag, opcode_id, len(ops))
# 51009 9 4      four GainMap opcodes in OpcodeList2
# 51022 1 1      one WarpRectilinear opcode in OpcodeList3

op = lists[51022][1][0]
print(op.optional, op.min_version, op.data["coefficient_sets"][0])
# True (1, 3, 0, 0) {'kr0': 1.0, 'kr1': 0.0, ...}
```

Each `Opcode` has `id`, `data` (the parsed parameters), `optional` and `min_version`. Opcodes the library cannot
parse or does not support are skipped with an `OpcodeWarning`.

To render without the opcodes of one list, leave out the stage that applies it:

```python
crop = modisp.Crop(1000, 1000, 128, 128)
with_gain = modisp(raw, meta, crop=crop)
no_gain = modisp(raw, meta, crop=crop, exclude=["post_linearization_operations"])
```

The parameters of `GainMap`, `WarpRectilinear` and `FixVignetteRadial` opcodes can be learned as the fields
`"gain_map"`, `"warp_rectilinear"` and `"fix_vignette_radial"` ([05-gradients.md](05-gradients.md)). You can also edit them
without an optimizer: write the values into the parameters and freeze.

```python
fit = meta.learnable("gain_map")
print(fit.params["gain_map"].shape)                  # (N, K, rows, cols, planes): the gains of the K GainMaps
with torch.no_grad():
    fit.params["gain_map"].fill_(1.0)                # flat gains
flat = fit.freeze()                                  # a plain Metadata; meta is unchanged
```

## Field reference

The table lists every field and is generated from the field registry, so it matches the code. Shapes are per image, and a `Metadata` puts the batch dimension `N` in front.

- `(k,)` means the length depends on the file (for example one black level per CFA position).
- `planes` is the number of color planes (3, or 4 for CMYG sensors).
- `object` fields are kept as a Python list with one entry per image.
- Learnable fields can be fitted by gradient descent ([05-gradients.md](05-gradients.md)).

<!-- field-table:start (generated by tools/field_table.py, do not edit) -->
| Field | Kind | Shape | Source | Learnable |
|---|---|---|---|---|
| `linearization_table` | tag | ragged (L,) | LinearizationTable (50712) | no |
| `black_level` | tag | (k,) | BlackLevel (50714) | no |
| `white_level` | tag | (k,) | WhiteLevel (50717) | no |
| `cfa_pattern` | tag | (rows * cols,) | CFAPattern (33422) | no |
| `as_shot_neutral` | tag | (3,) | AsShotNeutral (50728) | yes |
| `analog_balance` | tag | (3,) | AnalogBalance (50727) | yes |
| `color_matrix_1` | tag | (3 * planes,) | ColorMatrix1 (50721) | yes |
| `color_matrix_2` | tag | (3 * planes,) | ColorMatrix2 (50722) | yes |
| `camera_calibration_1` | tag | (planes * planes,) | CameraCalibration1 (50723) | yes |
| `camera_calibration_2` | tag | (planes * planes,) | CameraCalibration2 (50724) | yes |
| `forward_matrix_1` | tag | (9,) | ForwardMatrix1 (50964) | yes |
| `forward_matrix_2` | tag | (9,) | ForwardMatrix2 (50965) | yes |
| `orientation` | tag | (1,) integer | Orientation (274) | no |
| `noise_profile` | tag | object | NoiseProfile (51041) | no |
| `hsv_lut_1` | tag | object (h, s, v, 3) | ProfileHueSatMapDims / Data1 (50937 / 50938) | yes |
| `hsv_lut_2` | tag | object (h, s, v, 3) | ProfileHueSatMapDims / Data2 (50937 / 50939) | yes |
| `profile_lut` | tag | object (h, s, v, 3) | ProfileLookTableDims / Data (50981 / 50982) | yes |
| `active_area` | tag | (4,) | ActiveArea (50829) | no |
| `masked_area` | tag | (4 * k,) | MaskedAreas (50830) | no |
| `default_crop_origin` | tag | (2,) | DefaultCropOrigin (50719) | no |
| `default_crop_size` | tag | (2,) | DefaultCropSize (50720) | no |
| `calibration_illuminant_1` | tag | (1,) | CalibrationIlluminant1 (50778) | no |
| `calibration_illuminant_2` | tag | (1,) | CalibrationIlluminant2 (50779) | no |
| `reduction_matrix_1` | tag | (3 * planes,) | ReductionMatrix1 (50725) | yes |
| `reduction_matrix_2` | tag | (3 * planes,) | ReductionMatrix2 (50726) | yes |
| `as_shot_white_xy` | tag | (2,) | AsShotWhiteXY (50729) | yes |
| `baseline_exposure_offset` | tag | (1,) | BaselineExposureOffset (51109) | yes |
| `baseline_exposure` | tag | (1,) | BaselineExposure (50730) | yes |
| `shadow_scale` | tag | (1,) | ShadowScale (50739) | yes |
| `raw_to_preview_gain` | tag | (1,) | RawToPreviewGain (51112) | no |
| `profile_tone_curve` | tag | ragged (L, 2) | ProfileToneCurve (50940) | yes |
| `exposure_bias` | tag | (1,) | ExposureBiasValue (37380) | no |
| `exposure_time` | tag | (1,) | ExposureTime (33434) | no |
| `colorimetric_reference` | tag | (1,) | ColorimetricReference (50879) | no |
| `default_black_render` | tag | (1,) | DefaultBlackRender (51110) | no |
| `profile_gain_table_map` | tag | object | ProfileGainTableMap2 / ProfileGainTableMap (52544 / 52525) | yes |
| `rgb_tables` | tag | object | RGBTables (52543) | no |
| `opcode_lists` | tag | object | OpcodeList1 / 2 / 3 (51008 / 51009 / 51022) | no |
| `black_level_delta_h` | tag | ragged (W,) | BlackLevelDeltaH (50715) | no |
| `black_level_repeat_dim` | tag | (2,) | BlackLevelRepeatDim (50713) | no |
| `black_level_delta_v` | tag | ragged (H,) | BlackLevelDeltaV (50716) | no |
| `cfa_repeat_pattern_dim` | tag | (2,) | CFARepeatPatternDim (33421) | no |
| `cfa_layout` | tag | (1,) | CFALayout (50711) | no |
| `cfa_plane_color` | tag | (planes,) | CFAPlaneColor (50710) | no |
| `default_scale` | tag | (2,) | DefaultScale (50718) | no |
| `hue_sat_map_encoding` | tag | (1,) | ProfileHueSatMapEncoding (51107) | no |
| `look_table_encoding` | tag | (1,) | ProfileLookTableEncoding (51108) | no |
| `camera_calibration_signature` | tag | object | CameraCalibrationSignature (50931) | no |
| `profile_calibration_signature` | tag | object | ProfileCalibrationSignature (50932) | no |
| `color_matrix_3` | tag | (3 * planes,) | ColorMatrix3 (52531) | yes |
| `forward_matrix_3` | tag | (9,) | ForwardMatrix3 (52532) | yes |
| `camera_calibration_3` | tag | (planes * planes,) | CameraCalibration3 (52530) | yes |
| `calibration_illuminant_3` | tag | (1,) | CalibrationIlluminant3 (52529) | no |
| `illuminant_data` | tag | object | IlluminantData1 / 2 / 3 (52533 / 52534 / 52535) | no |
| `support_overrange` | control | (1,) | user control | no |
| `exposure` | control | (1,) | user control | yes |
| `scene_gain` | control | (1,) | user control | no |
| `original_height` | derived | (1,) | derived from the raw image | no |
| `original_width` | derived | (1,) | derived from the raw image | no |
| `scene_white_xy` | derived | (2,) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | no |
| `hue_sat_map_weight` | derived | (1,) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | yes |
| `camera_neutral` | derived | (planes,) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | yes |
| `camera_to_rgb_matrix` | derived | (2, 3, planes) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | yes |
| `camera_to_xyz_matrix` | derived | (3, planes) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | yes |
| `calibrated_color_matrix_1` | derived | (3 * planes,) | derived from `color_matrix_1`, `camera_calibration_1` | no |
| `calibrated_color_matrix_2` | derived | (3 * planes,) | derived from `color_matrix_2`, `camera_calibration_2` | no |
| `render_baseline_exposure` | derived | (1,) | derived from `baseline_exposure`, `baseline_exposure_offset` | yes |
| `shadows` | derived | (1,) | derived from `colorimetric_reference`, `default_black_render` | yes |
| `total_exposure_ev` | derived | (1,) | derived from `exposure`, `baseline_exposure`, `baseline_exposure_offset` | no |
| `raw_is_float` | derived | (1,) | derived from the raw image | no |
| `raw_is_enhanced` | derived | (1,) | derived from the raw image | no |
| `pixel_aspect_ratio` | derived | object (float) | derived from `default_scale`, `cfa_layout` | no |
| `color_channels` | derived | (1,) | derived from `color_matrix_1` | no |
| `num_illuminants` | derived | (1,) | derived from the colour tags (`as_shot_neutral` or `as_shot_white_xy`, `color_matrix_N`, `forward_matrix_N`, `camera_calibration_N`, `analog_balance`, ...) | no |
| `cfa_samples_per_pixel` | derived | (1,) | derived from `white_level`, `cfa_pattern`, `black_level` | no |
<!-- field-table:end -->

`default_crop_origin` and `default_crop_size` are in DNG tag order. A file without the DefaultCrop tags reads
`[0, 0]` and is not cropped (the full image is rendered). `orientation` is an integer tensor.
