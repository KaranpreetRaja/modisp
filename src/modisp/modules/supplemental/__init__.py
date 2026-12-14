"""Optional supplemental stages (denoise, sharpen, blur, color and tone editing).

Each is an ordinary stage and drops into any pipeline::

    pipe = StandardPipeline()
    pipe.insert_after("demosaic", BilateralDenoise())
    pipe.insert_after("tone_map", UnsharpMask())
    pipe.insert_after("demosaic", GaussianBlur(1.0))

Editing stages (3-channel ProPhoto; go between ``xyz_to_prophoto`` and ``color_space_transform``)::

    pipe.insert_after("tone_map", Saturation(1.2))
    pipe.insert_after("tone_map", Vibrance(0.5))
    pipe.insert("tone_map", HighlightRecovery(strength=1.0))
    pipe.insert_after("tone_map", LocalContrast(amount=0.5))

Every stage has ``describe()`` (name, group, spaces, channels, params with default/min/max/step);
``DESCRIPTORS`` / ``describe_all()`` collect them. ``in_channels`` / ``out_channels`` are class
attributes (None = any).

Registry names (``modisp.stage_class``): "bilateral_denoise", "unsharp_mask", "gaussian_blur",
"saturation", "vibrance", "highlight_recovery" and "local_contrast".
"""

from .denoise import BilateralDenoise
from .sharpen import UnsharpMask
from .filters import GaussianBlur
from .color import Saturation, Vibrance
from .tone import HighlightRecovery, LocalContrast

SUPPLEMENTAL_REGISTRY = {
    'bilateral_denoise': BilateralDenoise,
    'unsharp_mask': UnsharpMask,
    'gaussian_blur': GaussianBlur,
    'saturation': Saturation,
    'vibrance': Vibrance,
    'highlight_recovery': HighlightRecovery,
    'local_contrast': LocalContrast,
}

# Descriptors (see ``_describe.py``) keyed by the undotted registry name.
DESCRIPTORS = {name: cls.describe() for name, cls in SUPPLEMENTAL_REGISTRY.items()}


def describe_all():
    """All descriptors as a list, in registry order."""
    return list(DESCRIPTORS.values())


__all__ = ['BilateralDenoise', 'UnsharpMask', 'GaussianBlur', 'Saturation', 'Vibrance',
           'HighlightRecovery', 'LocalContrast', 'SUPPLEMENTAL_REGISTRY', 'DESCRIPTORS', 'describe_all']
