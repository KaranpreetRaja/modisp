"""Renders a raw DNG to linear, scene-referred CIE XYZ (D50) instead of display-referred sRGB.

Same stages as StandardPipeline up to camera_to_xyz, then orientation_flip. It stops there because the
later stages work in ProPhoto and make the render display-referred.
"""

from typing import Any, Optional, Sequence

from ..core.base import Pipeline
from ._options import DEFAULT_SPEC, check_spec, pipeline_options, with_demosaic


class XYZPipeline(Pipeline):
    """Pipeline producing linear, scene-referred CIE XYZ (D50).

    Input:  raw (N, 1, H, W), or a DNG path.
    Output: (N, 3, H, W), channels (X, Y, Z), in display orientation (orientations 5-8 swap H and W).

    Scene white maps to the D50 white point (0.9642, 1.0, 0.8252), so Y = 1.0 is diffuse white.
    Values are not clipped to [0, 1]: saturated colours can give X, Y or Z above 1 (the white-point
    clip bounds the camera channels, not the matrix output). The result equals StandardPipeline's
    ``camera_to_xyz`` intermediate after ``orientation_flip``.

    Writing the output straight to an 8-bit PNG looks dark, since there is no tone curve or gamma.

    Example usage:
        pipeline = XYZPipeline()
        xyz = pipeline("image.dng")            # (1, 3, H, W) linear XYZ D50

        # Batch of DNGs
        xyz = pipeline(["a.dng", "b.dng"])

        # To view it, convert to sRGB
        import torch
        M = torch.tensor([[ 3.1338561, -1.6168667, -0.4906146],
                          [-0.9787684,  1.9161415,  0.0334540],
                          [ 0.0719453, -0.2289914,  1.4052427]])  # XYZ D50 -> linear sRGB
        rgb = torch.einsum('nchw,oc->nohw', xyz, M).clip(0, 1)
    """

    @pipeline_options(exclude=("output_space",))
    def __init__(self, *, demosaic: Optional[str] = None, spec: str = DEFAULT_SPEC,
                 modules: Optional[Sequence[Any]] = None, **kwargs):
        """Options as in StandardPipeline (demosaic, spec), except output_space: the output is always XYZ D50.
        """
        if "output_space" in kwargs:
            raise TypeError("XYZPipeline always outputs XYZ D50 and takes no output_space; "
                            "use StandardPipeline(output_space=...) for other spaces")
        check_spec(spec)
        super().__init__(modules=with_demosaic(modules, self.MODULES, demosaic), **kwargs)
        self.spec = spec
        self.demosaic = demosaic

    # Same as StandardPipeline up to camera_to_xyz.
    MODULES = [
        "pre_linearization_operations",
        "linearization",
        "post_linearization_operations",
        "demosaic",
        "post_demosaic_operations",
        "default_crop",
        ("camera_to_xyz", {"defer_gain": False}),   # camera RGB -> XYZ D50, white balance included
        "orientation_flip",               # EXIF orientation; must run last
    ]


def create_xyz_pipeline(**kwargs) -> XYZPipeline:
    """Build an XYZPipeline from ``kwargs`` (``mode``, ``softness``, ...)."""
    return XYZPipeline(**kwargs)
