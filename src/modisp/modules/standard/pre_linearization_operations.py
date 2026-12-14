"""OpcodeList1 (DNG tag 51008): opcodes applied to the raw (stage-1) image, before linearization.

Only opcodes present in the list run, in list order (see opcodes/base.py). The raw input is
already ActiveArea-cropped, so position-dependent opcodes add the ActiveArea origin back.
A list with a TrimBounds runs on the whole raw page, since TrimBounds moves the page origin. So
does a list with a warp: the DNG SDK applies warps in any list (no per-list check), warping the raw
page with CFA colors mixed, centered on the page. WarpRectilinear is last in SUBMODULE_CLASSES so
the other sub-modules keep their indices (and state_dict keys).
"""

from .linearization import Linearization, values_are_linear
from .opcodes.base import OpcodeListOperations
from .opcodes.fix_bad_pixels_constant import FixBadPixelsConstant
from .opcodes.fix_bad_pixels_list import FixBadPixelsList
from .opcodes.map_polynomial import MapPolynomial
from .opcodes.radial_vignette_correction import RadialVignetteCorrection
from .opcodes.map_table import MapTable
from .opcodes.delta_scale import DeltaScalePerRowColumn
from .opcodes.trim_bounds import TrimBounds
from .opcodes.gain_map import GainMap
from .opcodes.warp_rectilinear import WarpRectilinear


class PreLinearizationOperations(OpcodeListOperations):
    needs_position = True
    in_space = "raw"
    out_space = "raw"
    LIST_TAG = 51008
    SUBMODULE_CLASSES = [FixBadPixelsConstant, FixBadPixelsList, MapTable, MapPolynomial,
                         RadialVignetteCorrection, DeltaScalePerRowColumn, TrimBounds, GainMap,
                         WarpRectilinear]

    def _forward(self, x, metadata):
        if values_are_linear(metadata):
            return x    # load_raw(values="linear"): linearization (and this list) already applied
        if not x.is_floating_point():
            x = Linearization._stored_to_scaled(x)
        return super()._forward(x, metadata)
