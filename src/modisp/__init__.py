"""MOD-ISP: a modular, differentiable ISP for raw DNG images.

A short guide for AI coding assistants is in llms.txt next to this file.

    import modisp
    srgb = modisp("img.dng")                     # same as modisp.render
    srgb, inter = modisp("img.dng", return_intermediates=True)   # shorthand for pipe.trace

    pipe = modisp.StandardPipeline()
    pipe.replace("tone_map", MyToneNet())         # stages are named; any nn.Module can be a stage
    srgb = modisp.StandardPipeline(raw, meta)     # shorthand for StandardPipeline()(raw, meta)

Static analyzers do not see that the package is callable; ``modisp.render(...)`` is the same call.
"""

import sys as _sys

from . import warnings                                      # noqa: F401  (modisp.warnings: classes + helpers)
from .errors import (CropError, MissingMetadataError, ModispDeviceError, ModispError, ModispMemoryError,
                     UnknownStageError)
from .warnings import (CropPlanningWarning, FallbackWarning, MetadataWarning, ModispWarning, OpcodeWarning,
                       CropFallbackWarning, PerformanceHint, StageCompatibilityWarning)
from .core import Crop, Pipeline, Stage, TileSet, load_tiles, tile_dng
from .core.schedule import SoftnessSchedule
from .core.stages import StageDict, StageOutputs
from .runtime import graph_needed
from .runtime.options import options
from .pipelines import StandardPipeline, XYZPipeline
from .modules import list_stages, register_stage, stage_class
from .metadata.batch import Metadata
from .metadata.learnable import LEARNABLE_FIELDS
from .api import _CallableModule, linearize, load_raw, read_metadata, render, save
from . import debug                                         # noqa: F401  (modisp.debug: trace viewers)

__version__ = "0.1.1"

__all__ = [
    "render",
    "load_raw",
    "read_metadata",
    "linearize",
    "save",
    "Pipeline",
    "SoftnessSchedule",
    "StandardPipeline",
    "XYZPipeline",
    "Stage",
    "StageDict",
    "StageOutputs",
    "Metadata",
    "LEARNABLE_FIELDS",
    "Crop",
    "ModispWarning",
    "StageCompatibilityWarning",
    "CropPlanningWarning",
    "CropFallbackWarning",
    "PerformanceHint",
    "FallbackWarning",
    "MetadataWarning",
    "OpcodeWarning",
    "ModispError",
    "ModispMemoryError",
    "ModispDeviceError",
    "UnknownStageError",
    "MissingMetadataError",
    "CropError",
    "TileSet",
    "tile_dng",
    "load_tiles",
    "graph_needed",
    "options",
    "list_stages",
    "register_stage",
    "stage_class",
    "__version__",
]

def __getattr__(name):
    """``modisp.data`` imports on first use, so ``import modisp`` stays fast."""
    if name == "data":
        import importlib
        return importlib.import_module(".data", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Make modisp(...) call render. The module object stays, so imports and reload still work.
_sys.modules[__name__].__class__ = _CallableModule
