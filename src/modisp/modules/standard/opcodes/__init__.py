"""DNG opcode sub-modules and the opcode-list parent-module machinery.

Each file implements one DNG opcode. ``OpcodeListOperations`` and its per-list parents
(``modisp/modules/standard/pre_linearization_operations.py`` etc.) apply the opcodes present in an
opcode list, scoped to that list's tag. See ``base.py``.
"""

from .base import (
    OpcodeListOperations,
    scope_opcode_lists,
)
from .warp_rectilinear import WarpRectilinear
from .radial_vignette_correction import RadialVignetteCorrection
from .gain_map import GainMap
from .map_polynomial import MapPolynomial
from .fix_bad_pixels_constant import FixBadPixelsConstant
from .fix_bad_pixels_list import FixBadPixelsList
from .map_table import MapTable
from .delta_scale import DeltaScalePerRowColumn
from .trim_bounds import TrimBounds

__all__ = [
    'OpcodeListOperations',
    'scope_opcode_lists',
    'WarpRectilinear',
    'RadialVignetteCorrection',
    'GainMap',
    'MapPolynomial',
    'FixBadPixelsConstant',
    'FixBadPixelsList',
    'MapTable',
    'DeltaScalePerRowColumn',
    'TrimBounds',
]
