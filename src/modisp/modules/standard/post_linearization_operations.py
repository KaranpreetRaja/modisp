"""OpcodeList2 (DNG tag 51009): opcodes applied to the linearized (stage-2) image, before demosaic.

For a CFA sensor the image is still a single-plane mosaic here. Only opcodes present in the list run.

FixVignetteRadial usually lives in OpcodeList3, but some writers put it here (for example X-Trans
mosaics). The DNG SDK applies the same per-pixel gain to
every plane, so the 1-plane case is the same math as RGB.

TrimBounds here crops the mosaic before demosaic; the CFA pattern is not re-phased, as in the DNG
SDK. The SDK also applies warps here (no list check): each mosaic plane is warped like an RGB
plane, CFA colors mixed, centered on the stage-2 image. WarpRectilinear is last in
SUBMODULE_CLASSES so the other sub-modules keep their indices (and state_dict keys).
"""

from .opcodes.base import OpcodeListOperations
from .opcodes.fix_bad_pixels_constant import FixBadPixelsConstant
from .opcodes.fix_bad_pixels_list import FixBadPixelsList
from .opcodes.map_polynomial import MapPolynomial
from .opcodes.gain_map import GainMap
from .opcodes.radial_vignette_correction import RadialVignetteCorrection
from .opcodes.map_table import MapTable
from .opcodes.delta_scale import DeltaScalePerRowColumn
from .opcodes.trim_bounds import TrimBounds
from .opcodes.warp_rectilinear import WarpRectilinear


class PostLinearizationOperations(OpcodeListOperations):
    needs_position = True
    in_space = "linear_raw"
    out_space = "linear_raw"
    LIST_TAG = 51009
    SUBMODULE_CLASSES = [FixBadPixelsConstant, FixBadPixelsList, MapTable, MapPolynomial, GainMap,
                         RadialVignetteCorrection, DeltaScalePerRowColumn, TrimBounds,
                         WarpRectilinear]
