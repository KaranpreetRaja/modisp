"""The default 17-stage ISP pipeline, in the DNG SDK processing order.

1. pre_linearization_operations - OpcodeList1
2. linearization - black/white levels, linearization table -> [0, 1]
3. post_linearization_operations - OpcodeList2 (gain maps, MapPolynomial, ...)
4. demosaic - CFA -> camera RGB
5. post_demosaic_operations - OpcodeList3 (warp, vignette, ...)
6. default_crop
7. camera_to_xyz - white-point clip, camera RGB -> XYZ D50
8. xyz_to_prophoto - XYZ D50 -> linear ProPhoto, clip
9. hue_sat_map - ProfileHueSatMap
10. profile_gain_table_map
11. exposure_curve
12. profile_lut - ProfileLookTable
13. tone_map - profile tone curve
14. rgb_tables - DNG 1.6 RGBTables, each through its semantic mask
15. color_space_transform - ProPhoto -> output space (sRGB default, P3, ProPhoto, linear, Lab)
16. gamma_correction - the output space's transfer function
17. orientation_flip - EXIF/DNG orientation (tag 274)
"""

from typing import Any, Optional, Sequence

from ..core.base import Pipeline
from ._options import DEFAULT_SPEC, check_spec, pipeline_options, with_demosaic


class StandardPipeline(Pipeline):
    """Raw sensor data to display-referred output, end to end differentiable.

    Input: raw (N, 1, H, W) in [0, 1], or DNG paths.
    Output: (N, 3, H, W) in [0, 1], in display orientation (EXIF orientations 5-8 swap H and W).

    Example usage:
        pipeline = StandardPipeline()
        srgb = pipeline("image1.dng")                             # (1, 3, H, W)
        results = pipeline(["image1.dng", "image2.dng"])          # a list of (3, h, w) tensors

        # Every stage's output: tr["demosaic"], ..., tr.output; saved as PNGs
        tr = pipeline.trace("image1.dng")
        modisp.debug.save_stages(tr, "./intermediates")

        # With tensors and metadata
        output = pipeline(tensor_batch, metadata_batch)

        # Training: the class call uses a cached default instance; gradients reach restore_net
        raw, meta = modisp.load_raw("image.dng")
        srgb = StandardPipeline(restore_net(raw), meta)

        # Stages by name; any nn.Module can be inserted
        pipeline.replace("tone_map", MyToneNet())
        out, inter = pipeline("image.dng", return_intermediates=True)   # inter["demosaic"], ...
    """

    @pipeline_options
    def __init__(self, *, demosaic: Optional[str] = None, spec: str = DEFAULT_SPEC,
                 modules: Optional[Sequence[Any]] = None, **kwargs):
        """Options as in ``Pipeline``, plus:

        Args:
            demosaic: "ahd" or "bilinear". None (default) is AHD on 2x2 Bayer CFAs and the generic path on
                other CFAs. "bilinear" is the DNG SDK's interpolation (needed for SDK-exact output). An
                explicit "ahd" on a non-Bayer file warns once and uses the generic path.
            spec: DNG SDK version the pipeline follows; "1.7.1" is the only one so far (else ValueError).
                It does not choose the demosaic algorithm.
        """
        check_spec(spec)
        super().__init__(modules=with_demosaic(modules, self.MODULES, demosaic), **kwargs)
        self.spec = spec
        self.demosaic = demosaic

    MODULES = [
        "pre_linearization_operations",
        "linearization",
        "post_linearization_operations",
        "demosaic",
        "post_demosaic_operations",
        "default_crop",
        "camera_to_xyz",  # camera RGB -> XYZ D50, with the white balance
        "xyz_to_prophoto",
        "hue_sat_map",
        "profile_gain_table_map",
        "exposure_curve",
        "profile_lut",
        "tone_map",
        "rgb_tables",                     # RGBTables (DNG 1.6): masked color tables
        "color_space_transform",
        "gamma_correction",
        "orientation_flip",               # EXIF orientation; must run last
    ]


def create_standard_pipeline(**kwargs) -> StandardPipeline:
    """Build a StandardPipeline from ``kwargs``."""
    return StandardPipeline(**kwargs)
