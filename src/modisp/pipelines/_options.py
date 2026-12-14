"""Constructor options shared by StandardPipeline and XYZPipeline: ``spec`` and ``demosaic``."""

import functools
import inspect
from typing import Any, Optional, Sequence

from ..core.base import Pipeline

SUPPORTED_SPECS = ("1.7.1",)
DEFAULT_SPEC = SUPPORTED_SPECS[-1]


def check_spec(spec: str) -> str:
    """``spec`` if it is a supported DNG SDK version, else a ValueError listing the supported ones."""
    if spec not in SUPPORTED_SPECS:
        raise ValueError(f"Unsupported spec {spec!r}; supported specs: {', '.join(SUPPORTED_SPECS)}")
    return spec


def with_demosaic(modules: Optional[Sequence[Any]], default: Sequence[Any], demosaic: Optional[str]):
    """``modules`` (or the class default) with the demosaic algorithm passed to the 'demosaic' stage.

    Stages given as instances or as (name, kwargs) pairs are left alone.
    """
    if demosaic is None:
        return modules
    return [("demosaic", {"algorithm": demosaic}) if isinstance(m, str) and m == "demosaic" else m
            for m in (default if modules is None else modules)]


def pipeline_options(init=None, *, exclude: Sequence[str] = ()):
    """Give ``init`` the base signature plus ``demosaic`` and ``spec``, so call options are still split correctly.

    Use as ``@pipeline_options`` or ``@pipeline_options(exclude=("output_space",))``; the excluded base
    parameters are left out of the signature (for options the pipeline refuses).
    """
    def apply(fn):
        base = inspect.signature(Pipeline.__init__)
        extra = [inspect.Parameter("demosaic", inspect.Parameter.KEYWORD_ONLY, default=None),
                 inspect.Parameter("spec", inspect.Parameter.KEYWORD_ONLY, default=DEFAULT_SPEC)]
        kept = [p for p in base.parameters.values() if p.name not in exclude]
        fn.__signature__ = base.replace(parameters=kept + extra)
        return fn
    return apply if init is None else apply(init)
