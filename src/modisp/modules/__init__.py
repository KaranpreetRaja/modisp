"""ISP stage modules and the name registry used for lookup.

Usage:
    import modisp

    DemosaicClass = modisp.stage_class('demosaic')
    modisp.register_stage('my_module', MyModuleClass)
    print(modisp.list_stages())
"""

import difflib
from typing import Dict, List, Optional, Type

from ..errors import UnknownStageError

from .standard.linearization import Linearization
from .standard.camera_to_xyz import (
    CameraToXYZ,
    XYZToProPhoto,
    WhiteBalanceColorTransform,
)
from .standard.profile_gain_table_map import ProfileGainTableMap
from .standard.tone_map import ToneMap
from .standard.hue_sat_map import HueSatMap
from .standard.profile_lut import ProfileLookTable
from .standard.rgb_tables import RGBTables
from .standard.exposure_curve import ExposureCurve
from .standard.gamma_correction import GammaCorrection
from .standard.demosaic import Demosaic
from .standard.color_space_transform import ColorSpaceTransform
from .standard.default_crop import DefaultCrop
from .standard.orientation_flip import Orientation

from .standard.opcodes import (
    GainMap,
    WarpRectilinear,
    RadialVignetteCorrection,
    MapPolynomial,
)
from .standard.pre_linearization_operations import PreLinearizationOperations
from .standard.post_linearization_operations import PostLinearizationOperations
from .standard.post_demosaic_operations import PostDemosaicOperations

from .supplemental import BilateralDenoise, UnsharpMask, GaussianBlur, SUPPLEMENTAL_REGISTRY
from .supplemental import Saturation, Vibrance, HighlightRecovery, LocalContrast


REGISTRY: Dict[str, Type] = {
    'linearization': Linearization,
    'demosaic': Demosaic,
    # Stage 7: white balance + camera -> XYZ D50 (unclipped); also the last colour stage of XYZPipeline.
    'camera_to_xyz': CameraToXYZ,
    # Stage 8: XYZ D50 -> linear ProPhoto, clipped.
    'xyz_to_prophoto': XYZToProPhoto,
    'gain_map': GainMap,
    'profile_gain_table_map': ProfileGainTableMap,
    'tone_map': ToneMap,
    'rgb_tables': RGBTables,
    'hue_sat_map': HueSatMap,
    'profile_lut': ProfileLookTable,
    'warp_rectilinear': WarpRectilinear,
    'exposure_curve': ExposureCurve,
    'gamma_correction': GammaCorrection,
    'radial_vignette_correction': RadialVignetteCorrection,
    'map_polynomial': MapPolynomial,
    # Stage 15: ProPhoto -> the output space (sRGB, P3, ProPhoto, linear, Lab).
    'color_space_transform': ColorSpaceTransform,
    'default_crop': DefaultCrop,
    'orientation_flip': Orientation,
    'pre_linearization_operations': PreLinearizationOperations,
    'post_linearization_operations': PostLinearizationOperations,
    'post_demosaic_operations': PostDemosaicOperations,
    **SUPPLEMENTAL_REGISTRY,
}


# Alias -> canonical stage name, accepted wherever a stage name is.
STAGE_ALIASES: Dict[str, str] = {
    'opcode_list_1': 'pre_linearization_operations',
    'opcode_list_2': 'post_linearization_operations',
    'opcode_list_3': 'post_demosaic_operations',
    'gain_table_map': 'profile_gain_table_map',
    'look_table': 'profile_lut',
    'final_color_space_transform': 'color_space_transform',
    'gamma': 'gamma_correction',
    'orientation': 'orientation_flip',
    'white_balance': 'camera_to_xyz',
}

def canonical_stage_name(name: str) -> str:
    """The canonical spelling of a stage name; dotted paths are resolved segment by segment."""
    if '.' in name:
        return '.'.join(STAGE_ALIASES.get(part, part) for part in name.split('.'))
    return STAGE_ALIASES.get(name, name)


def _suggest(name: str) -> str:
    close = difflib.get_close_matches(name, list(REGISTRY) + list(STAGE_ALIASES), n=1, cutoff=0.6)
    return f" (did you mean '{close[0]}'?)" if close else ""


def stage_class(name: str) -> Type:
    """The class registered under ``name`` (aliases accepted).

    Raises UnknownStageError (a KeyError) with a close-match suggestion when there is none.

    Example:
        >>> DemosaicClass = stage_class('demosaic')
        >>> module = DemosaicClass(trainable=False)
    """
    cls = REGISTRY.get(name)
    if cls is None and isinstance(name, str):
        cls = REGISTRY.get(STAGE_ALIASES.get(name, name))
    if cls is None:
        raise UnknownStageError(f"Unknown stage '{name}'{_suggest(str(name))}. modisp.list_stages() lists the "
                                "names; modisp.register_stage(name, cls) adds your own.")
    return cls


def registered_name(module_class: Type) -> Optional[str]:
    """Canonical registry name of a module class, or None when it is not registered."""
    for name, cls in REGISTRY.items():
        if cls is module_class:
            return canonical_stage_name(name)
    return None


def register_stage(name: str, cls: Type, *, overwrite: bool = False) -> None:
    """Register a stage class under ``name``, so pipelines accept the name.

    Built-in names, aliases and names already registered are refused unless ``overwrite=True``;
    replacing a built-in changes every pipeline built afterwards.

    Example:
        >>> class Brightness(modisp.Stage):
        ...     required_metadata = ["brightness"]
        ...     def forward(self, x, meta):
        ...         return x * meta["brightness"]
        >>> register_stage('brightness', Brightness)
    """
    if not isinstance(name, str) or not name or '.' in name:
        raise ValueError(f"Stage names are non-empty strings without '.', got {name!r}")
    if not isinstance(cls, type):
        raise TypeError(f"register_stage takes a class, got {type(cls).__name__}")
    if not overwrite and (name in REGISTRY or name in STAGE_ALIASES):
        kind = "a built-in stage" if name in _BUILTIN or name in STAGE_ALIASES else "already registered"
        raise ValueError(f"'{name}' is {kind}; pass overwrite=True to replace it")
    REGISTRY[name] = cls


def list_stages(optional: Optional[bool] = None) -> List[str]:
    """Canonical stage names (no aliases). ``optional=True`` lists only the optional stages, ``False`` the rest."""
    names = list(REGISTRY)
    if optional is None:
        return names
    return [n for n in names if (n in SUPPLEMENTAL_REGISTRY) == bool(optional)]


# Names present at import: the built-ins that register_stage protects.
_BUILTIN = frozenset(REGISTRY)


__all__ = [
    "Linearization",
    "CameraToXYZ",
    "XYZToProPhoto",
    "WhiteBalanceColorTransform",
    "GainMap",
    "ProfileGainTableMap",
    "ToneMap",
    "HueSatMap",
    "ProfileLookTable",
    "RGBTables",
    "RadialVignetteCorrection",
    "WarpRectilinear",
    "ExposureCurve",
    "GammaCorrection",
    "Demosaic",
    "ColorSpaceTransform",
    "DefaultCrop",
    "Orientation",
    "BilateralDenoise",
    "UnsharpMask",
    "GaussianBlur",
    "Saturation",
    "Vibrance",
    "HighlightRecovery",
    "LocalContrast",

    "REGISTRY",
    "STAGE_ALIASES",
    "canonical_stage_name",
    "registered_name",
    "stage_class",
    "register_stage",
    "list_stages",
    "UnknownStageError",
]
