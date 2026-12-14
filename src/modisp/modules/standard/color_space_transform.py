"""Stage 15: linear ProPhoto (the working space) -> the output space.

The output space comes from the registry in ``modisp.color`` (``output_space``): sRGB and Display P3 (their
transfer curve follows in stage 16), ProPhoto (identity), the linear variants, and CIELAB (D50 white).
RGB outputs are clipped to [0, 1] after the matrix, as the reference renderer does. The matrices are built
from the spaces' primaries in float64, the reference way (see ``modisp.color.spaces``), then cast to float32.

Input is linear ProPhoto RGB (N, 3, H, W); output is linear RGB in [0, 1] in the chosen space, or CIELAB
(L in [0, 100]).
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Union

from ...core.base import Stage, DISPLAY_SPACES
from ..kernels.differentiable_ops import bounded
from ...metadata.batch import Metadata
from ...metadata.color_spec import PCS_XYZ
from ...color.spaces import get_output_space, prophoto_to

_LAB_EPS = (6.0 / 29.0) ** 3
_LAB_SLOPE = 1.0 / (3.0 * (6.0 / 29.0) ** 2)


def xyz_to_lab(xyz: torch.Tensor, white=PCS_XYZ) -> torch.Tensor:
    """CIE 1976 L*a*b* from XYZ, (N, 3, H, W). Differentiable (finite gradient at 0)."""
    w = torch.tensor([float(v) for v in white], device=xyz.device, dtype=xyz.dtype).view(1, 3, 1, 1)
    t = xyz / w
    cube = torch.pow(bounded(t, _LAB_EPS), 1.0 / 3.0)
    f = torch.where(t > _LAB_EPS, cube, t * _LAB_SLOPE + 4.0 / 29.0)
    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    return torch.cat([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


class ColorSpaceTransform(Stage):
    """Stage 15: linear ProPhoto -> the output space selected by ``output_space``.

    Spaces are in ``modisp.color.OUTPUT_SPACES`` ("srgb" default, "p3", "prophoto", "linear_srgb",
    "linear_p3", "linear_prophoto", "lab"). No transfer function here; stage 16 applies it.
    """
    receptive_field = 0
    in_space = "prophoto"
    out_space = "display_linear"
    # output[..., i, j] depends only on input[..., i, j]: may run in row strips (Pipeline.tile_rows).
    pointwise = True

    required_metadata = []

    def __init__(self, trainable: bool = False, **kwargs):
        """
        Args:
            trainable: If True, the matrix is a learnable nn.Parameter (default: fixed buffer).
            **kwargs: Passed to Stage; ``output_space`` selects the output space.
        """
        super().__init__(trainable, **kwargs)
        self.space = get_output_space(self.output_space)
        m = prophoto_to(self.output_space)
        matrix = torch.eye(3) if m is None else torch.tensor(m, dtype=torch.float64).to(torch.float32)
        self._identity = m is None
        if self.trainable:
            self.transform_matrix = nn.Parameter(matrix)
            self._identity = False
        else:
            self.register_buffer('transform_matrix', matrix)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        return self._apply_transform(x)

    def _apply_transform(self, x: torch.Tensor) -> torch.Tensor:
        """Matrix (one plane per output channel), then the clip or the Lab encoding."""
        if self._identity:
            out = x
        else:
            m = self.transform_matrix.to(device=x.device, dtype=x.dtype)
            a, b, c = x[:, 0], x[:, 1], x[:, 2]
            out = torch.stack([m[0, 0] * a + m[0, 1] * b + m[0, 2] * c,
                               m[1, 0] * a + m[1, 1] * b + m[1, 2] * c,
                               m[2, 0] * a + m[2, 1] * b + m[2, 2] * c], dim=1)
        if self.space.encoding == "lab":
            return xyz_to_lab(out)
        return self._clip(out)

    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Transform one ProPhoto image: (H, W, 3), (3, H, W) or (1, 3, H, W) tensor, or (H, W, 3) array.

        Returns a (3, H, W) tensor in the output space.
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()

        if image.dim() == 2:
            raise ValueError("Expected 3-channel image, got 2D tensor")
        elif image.dim() == 3:
            if image.shape[0] == 3:
                image = image.unsqueeze(0)        # (3,H,W) -> (1,3,H,W)
            elif image.shape[2] == 3:
                image = image.permute(2, 0, 1).unsqueeze(0)  # (H,W,3) -> (1,3,H,W)
            else:
                raise ValueError(f"Expected 3 channels, got shape {image.shape}")

        result = self._apply_transform(image)
        return result.squeeze(0)  # (3, H, W)

    def extra_repr(self) -> str:
        return f'output_space={self.output_space}, trainable={self.trainable}'


def create_final_cst_module(
    output_space: str = "srgb",
    trainable: bool = False,
) -> ColorSpaceTransform:
    """Create a ColorSpaceTransform."""
    return ColorSpaceTransform(trainable=trainable, output_space=output_space)
