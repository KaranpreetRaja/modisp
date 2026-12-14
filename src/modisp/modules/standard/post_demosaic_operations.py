"""OpcodeList3 (DNG tag 51022): opcodes applied to the demosaiced (stage-3) RGB image.

Only opcodes present in the list run, in list order (e.g. FixVignetteRadial, WarpRectilinear,
GainMap, or GainMap, WarpRectilinear); see OpcodeListOperations._ordered_ops. WarpRectilinear
handles all three warps (WarpRectilinear, WarpFisheye, WarpRectilinear2).
"""

from .opcodes.base import OpcodeListOperations
from .opcodes.warp_rectilinear import WarpRectilinear
from .opcodes.radial_vignette_correction import RadialVignetteCorrection
from .opcodes.gain_map import GainMap
from .opcodes.map_table import MapTable
from .opcodes.map_polynomial import MapPolynomial
from .opcodes.delta_scale import DeltaScalePerRowColumn
from .opcodes.trim_bounds import TrimBounds


class PostDemosaicOperations(OpcodeListOperations):
    needs_position = True
    in_space = "camera_rgb"
    out_space = "camera_rgb"
    LIST_TAG = 51022
    SUBMODULE_CLASSES = [WarpRectilinear, RadialVignetteCorrection, GainMap, MapTable, MapPolynomial,
                         DeltaScalePerRowColumn, TrimBounds]

    def _warp(self) -> WarpRectilinear:
        return next(op for op in self.ops if isinstance(op, WarpRectilinear))

    def preprocess_metadata(self, metadata, image_shape) -> None:
        # Only the warp has parameters worth caching, and only this list has a warp.
        self._warp().preprocess_metadata(metadata, image_shape)

    def input_rect(self, rect, metadata, i, ctx):
        if self.is_identity(metadata):
            return rect
        if self._crop_info(metadata, ctx)['tracked']:
            # TrimBounds, several warps, or warps in different orders: step by step.
            return super().input_rect(rect, metadata, i, ctx)
        # Only the warp the DNG SDK applies counts: skipped opcodes (a warp after an optional
        # WarpRectilinear2, which is newer than the SDK) need no margin.
        shared = ctx.shared.setdefault('opcode_list3', {})
        if 'view' not in shared:
            shared['view'] = self.applied_view(metadata, (ctx.full_height * ctx.scale[0],
                                                          ctx.full_width * ctx.scale[1]))
        return self._warp().input_rect(rect, shared['view'], i, ctx)
