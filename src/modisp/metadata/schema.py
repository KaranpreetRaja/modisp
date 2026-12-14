"""Schema of the metadata fields the pipeline reads and the encoder packs."""


from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MetadataFieldSchema:
    """Schema of one metadata field."""
    dtype: str # 'float32', 'int32', 'bool', etc.
    shape: Optional[Tuple[int, ...]] # none if variable-length
    variable_length: bool = False # packed as a ragged tensor (values + lengths) instead of a fixed-size one
    max_length: Optional[int] = None # only for variable_length
    default_value: Any = None # used when the field is missing
    required: bool = False 
    description: str = ""
    is_2d_curve: bool = False # variable_length data is (x, y) pairs, like tone curves
    keep_as_object: bool = False # kept as-is (dicts, complex structures)

class MetadataSchema:
    """Field schemas for all pipeline metadata."""

    DEFAULT_SCHEMA = {
        'black_level': MetadataFieldSchema(
            dtype='float32', shape=(4,), default_value=[0, 0, 0, 0],
            description="Black level per channel"
        ),
        'white_level': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[16383],
            description="White level"
        ),
        'iso': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[100],
            description="ISO sensitivity"
        ),
        'exposure_time': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[1/60],
            description="Exposure time in seconds"
        ),
        'calibrated_color_matrix_1': MetadataFieldSchema(
            dtype='float32', shape=(3, 3), default_value=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            description="CameraCalibration1 @ ColorMatrix1"
        ),
        'calibrated_color_matrix_2': MetadataFieldSchema(
            dtype='float32', shape=(3, 3), default_value=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            description="CameraCalibration2 @ ColorMatrix2"
        ),
        'forward_matrix_1': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Forward matrix for illuminant 1"
        ),
        'forward_matrix_2': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Forward matrix for illuminant 2"
        ),

        # Variable-length fields
        'profile_tone_curve': MetadataFieldSchema(
            # The DNG spec puts no limit on the point count (Light L16 ships 1025); padding
            # is to the batch maximum, so a large cap costs nothing for ordinary curves.
            dtype='float32', shape=None, variable_length=True, max_length=65536,
            is_2d_curve=True,
            default_value=None,
            description="Tone mapping curve points as (input, output) pairs"
        ),
        'linearization_table': MetadataFieldSchema(
            dtype='float32', shape=None, variable_length=True,
            max_length=65536, default_value=None,
            description="Linearization lookup table (DNG 50712), applied by "
                        "the Linearization module before black/white scaling"
        ),
        'raw_is_float': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="1 for floating-point raws (SampleFormat 3), else 0"
        ),
        'raw_is_enhanced': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="1 when the rendered image is a DNG enhanced image (NewSubFileType 16), else 0"
        ),
        'black_level_repeat_dim': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=[1, 1],
            description="BlackLevel repeat pattern (rows, cols) (DNG tag 50713)"
        ),
        # Per-row / per-column black level offsets: one entry per ActiveArea row / column, so ragged.
        'black_level_delta_v': MetadataFieldSchema(
            dtype='float32', shape=None, variable_length=True,
            max_length=65536, default_value=None,
            description="Per-row black level offsets (DNG tag 50716)"
        ),
        'black_level_delta_h': MetadataFieldSchema(
            dtype='float32', shape=None, variable_length=True,
            max_length=65536, default_value=None,
            description="Per-column black level offsets (DNG tag 50715)"
        ),

        'as_shot_neutral': MetadataFieldSchema(
            dtype='float32', shape=(3,), default_value=[1.0, 1.0, 1.0],
            description="AsShotNeutral (camera neutral of the capture); (1, 1, 1) when the file has none"
        ),
        'analog_balance': MetadataFieldSchema(
            dtype='float32', shape=(3,), default_value=[1.0, 1.0, 1.0],
            description="Analog balance per channel"
        ),

        'calibration_illuminant_1': MetadataFieldSchema(
            dtype='int32', shape=(1,), default_value=[21],
            description="Calibration illuminant 1"
        ),
        'calibration_illuminant_2': MetadataFieldSchema(
            dtype='int32', shape=(1,), default_value=[17],
            description="Calibration illuminant 2"
        ),

        'baseline_exposure': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="BaselineExposure tag in EV"
        ),
        'render_baseline_exposure': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="Baseline exposure the render applies (EV)"
        ),
        'baseline_exposure_offset': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="Baseline exposure offset in EV"
        ),

        'cfa_pattern': MetadataFieldSchema(
            dtype='int32', shape=(4,), default_value=[0, 1, 1, 2], # RGGB
            description="CFA (Color Filter Array) pattern"
        ),
        'cfa_plane_color': MetadataFieldSchema(
            dtype='int32', shape=(3,), default_value=[0, 1, 2],
            description="CFA plane→color mapping (tag 50710): [R=0, G=1, B=2]"
        ),
        'cfa_repeat_pattern_dim': MetadataFieldSchema(
            dtype='int32', shape=(2,), default_value=[2, 2],
            description="CFA repeat pattern dimensions (rows, cols) (tag 33421); (2,2) for standard Bayer"
        ),
        'cfa_layout': MetadataFieldSchema(
            dtype='int32', shape=(1,), default_value=[1],
            description="CFA layout (tag 50711): 1=rectangular Bayer, 2-9=staggered"
        ),
        # Python floats (float64): the warp's 1/32-pixel position bins need more than float32.
        'pixel_aspect_ratio': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True, default_value=1.0,
            description="PixelAspectRatio for OpcodeList3 radial opcodes"
        ),
        '_pixel_aspect_ratio_stage2': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True, default_value=1.0,
            description="PixelAspectRatio for OpcodeList1/2 radial opcodes"
        ),
        'default_scale': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=[1.0, 1.0],
            description="Render scale factors (h, v) (tag 50718); (1,1) for square-pixel sensors"
        ),
        'camera_neutral': MetadataFieldSchema(
            dtype='float32', shape=(3,), default_value=[1.0, 1.0, 1.0],
            description="Camera neutral / white-balance clip point (fCameraWhite); derived from AsShotNeutral or AsShotWhiteXY"
        ),

        'active_area': MetadataFieldSchema(
            dtype='int32', shape=(4,), default_value=None,
            description="Active pixel area of the sensor"
        ),

        # stored as an integer tensor (the encoder honours 'int64')
        'orientation': MetadataFieldSchema(
            dtype='int64', shape=(1,), default_value=[0],
            description="EXIF orientation, 1 to 8 (0 when absent)"
        ),
        'default_crop_origin': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=[0.0, 0.0],
            description="Default crop origin"
        ),
        'default_crop_size': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=None,
            description="Default crop size"
        ),


        'profile_gain_table_map': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True,
            default_value=None,
            description="Profile gain table map (complex structure)"
        ),
        'rgb_tables': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True,
            default_value=None,
            description="RGBTables of the default profile and the semantic masks they name (complex structure)"
        ),
        'opcode_lists': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True,
            default_value=None,
            description="Opcode lists (complex structure)"
        ),
        '_stage1_halo': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True,
            default_value=None,
            description="2-pixel stage-1 raw ring around the ActiveArea (dict of uint16 arrays) "
                        "for OpcodeList1 bad-pixel opcodes; None when not needed"
        ),
        '_stage1_frame': MetadataFieldSchema(
            dtype='object', shape=None, keep_as_object=True,
            default_value=None,
            description="Whole stage-1 raw page (uint16 array) for an OpcodeList1 TrimBounds; "
                        "None when not needed"
        ),
        'hsv_lut_1': MetadataFieldSchema(
            dtype='float32', shape=None, keep_as_object=True,
            default_value=None,
            description="HSV LUT for illuminant 1"
        ),
        'hsv_lut_2': MetadataFieldSchema(
            dtype='float32', shape=None, keep_as_object=True,
            default_value=None,
            description="HSV LUT for illuminant 2"
        ),
        'profile_lut': MetadataFieldSchema(
            dtype='float32', shape=None, keep_as_object=True,
            default_value=None,
            description="Profile LUT"
        ),
        'noise_profile': MetadataFieldSchema(
            dtype='float32', shape=None, keep_as_object=True,
            default_value=None,
            description="Noise profile"
        ),
        'shadow_scale': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[1.0],
            description="Shadow scale"
        ),
        '_default_shadows': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="Shadows of the default render"
        ),
        'raw_to_preview_gain': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[1.0],
            description="Raw to preview gain"
        ),
        'exposure_bias': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=[0.0],
            description="Exposure bias"
        ),
        'colorimetric_reference': MetadataFieldSchema(
            dtype='int32', shape=(1,), default_value=[0],
            description="Colorimetric reference"
        ),
        'default_black_render': MetadataFieldSchema(
            dtype='int32', shape=(1,), default_value=[0],
            description="Default black render"
        ),
        'support_overrange': MetadataFieldSchema(
            dtype='bool', shape=(1,), default_value=[False],
            description="Support overrange flag"
        ),
        'camera_calibration_1': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Camera calibration matrix 1"
        ),
        'camera_calibration_2': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Camera calibration matrix 2"
        ),
        'reduction_matrix_1': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Reduction matrix 1"
        ),
        'reduction_matrix_2': MetadataFieldSchema(
            dtype='float32', shape=(9,), default_value=None,
            description="Reduction matrix 2"
        ),
        'masked_area': MetadataFieldSchema(
            dtype='int32', shape=None, default_value=None,
            description="Masked area"
        ),
        'as_shot_white_xy': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=None,
            description="As shot white XY"
        ),

        'scene_white_xy': MetadataFieldSchema(
            dtype='float32', shape=(2,), default_value=None,
            description="Scene white point xy chromaticity"
        ),
        'exposure': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure in EV (the DNG SDK's Exposure slider), 0 by default"
        ),
        'scene_gain': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Linear gain k on the scene light, a clip-aware raw gain: scales the white-balance "
                        "clip level by min(1, 1/k) and the exposure ramp by k. 1 by default"
        ),
        'total_exposure_ev': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="exposure + render_baseline_exposure (EV)"
        ),
        'original_width': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Original image width in pixels"
        ),
        'original_height': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Original image height in pixels"
        ),
        '_stage1_width': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Full raw page width (reference stage-1 image, before the ActiveArea crop)"
        ),
        '_stage1_height': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Full raw page height (reference stage-1 image, before the ActiveArea crop)"
        ),
        '_exposure_ramp_black': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure ramp black point"
        ),
        '_exposure_ramp_white': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure ramp white point"
        ),
        '_exposure_ramp_slope': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure ramp slope"
        ),
        '_exposure_ramp_radius': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure ramp shadow toe radius"
        ),
        '_exposure_ramp_qscale': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Exposure ramp shadow toe quadratic scale"
        ),
        'hue_sat_map_weight': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Weight of hsv_lut_1 in the HueSatMap blend"
        ),
        'shadows': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Shadows adjustment value"
        ),
        'cfa_samples_per_pixel': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Planes of a CFA raw (>1 -> reference DoMergeStage3: demosaic plane 0)"
        ),
        '_stage3_gain': MetadataFieldSchema(
            dtype='float32', shape=(1,), default_value=None,
            description="Stage-3 merge gain"
        ),
        'camera_to_rgb_matrix': MetadataFieldSchema(
            dtype='float32', shape=(2, 3, 3), default_value=None,
            description="Camera to RGB color space matrices for two illuminants"
        ),
        'camera_to_xyz_matrix': MetadataFieldSchema(
            dtype='float32', shape=(3, 3), default_value=None,
            description="Camera RGB -> XYZ D50 (ICC PCS) matrix; the fCameraToPCS "
                        "half of 'camera_to_rgb_matrix', under its own name"
        ),
    }

    def __init__(self, schema_dict: Optional[Dict[str, MetadataFieldSchema]] = None):
        if schema_dict is None:
            self.schema = self.DEFAULT_SCHEMA.copy()
        else:
            self.schema = schema_dict
    
    def add_field(self, field_name: str, field_schema: MetadataFieldSchema):
        self.schema[field_name] = field_schema
    
    def get_field(self, field_name: str) -> Optional[MetadataFieldSchema]:
        return self.schema.get(field_name, None)
    
    def validate(self, metadata: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Check required fields; returns (ok, error messages)."""
        errors = []
        for field_name, field_schema in self.schema.items():
            if field_schema.required and field_name not in metadata:
                errors.append(f"Missing required field: {field_name}")

        return (len(errors) == 0, errors)

