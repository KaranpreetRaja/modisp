"""Stage 16: the output space's transfer function (sRGB curve by default, ProPhoto's 1.8 gamma, none for
the linear spaces and CIELAB).

The sRGB curve is piecewise:
    y = 12.92 * x                    for x < 0.0031308
    y = 1.055 * x^(1/2.4) - 0.055    for x >= 0.0031308

Takes linear RGB in [0, 1] and returns encoded RGB in [0, 1], both (N, 3, H, W).
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Union

from ...core.base import Stage
from ...metadata.batch import Metadata
from ..kernels.differentiable_ops import bounded, ste_clamp


class GammaCorrection(Stage):
    """Transfer-function encoding of the output space (IEC 61966-2-1 sRGB curve by default).

    The linear toe avoids the infinite slope of a pure power law at 0. Uses no metadata: the same curve
    applies to every image.
    """
    receptive_field = 0
    in_space = "display_linear"
    out_space = "display"
    # output[..., i, j] depends only on input[..., i, j]: may run in row strips (Pipeline.tile_rows).
    pointwise = True

    required_metadata = []
    
    def __init__(self, trainable: bool = False, **kwargs):
        """
        Args:
            trainable: If True the sRGB curve parameters are learnable (default: fixed buffers).
        """
        super().__init__(trainable, **kwargs)
        
        # sRGB parameters (IEC 61966-2-1). Linear segment: y = linear_coeff * x; power segment:
        # y = power_coeff * x^(1/gamma) - power_offset. The threshold makes the curve C1.
        linear_threshold = 0.0031308
        linear_coeff = 12.92
        power_coeff = 1.055
        power_offset = 0.055
        gamma_value = 2.4
        
        if self.trainable:
            self.linear_threshold = nn.Parameter(torch.tensor(linear_threshold))
            self.linear_coeff = nn.Parameter(torch.tensor(linear_coeff))
            self.power_coeff = nn.Parameter(torch.tensor(power_coeff))
            self.power_offset = nn.Parameter(torch.tensor(power_offset))
            self.gamma_value = nn.Parameter(torch.tensor(gamma_value))
        else:
            self.register_buffer('linear_threshold', torch.tensor(linear_threshold))
            self.register_buffer('linear_coeff', torch.tensor(linear_coeff))
            self.register_buffer('power_coeff', torch.tensor(power_coeff))
            self.register_buffer('power_offset', torch.tensor(power_offset))
            self.register_buffer('gamma_value', torch.tensor(gamma_value))
    
    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Encode linear ``x`` (N, 3, H, W) in [0, 1] with the output space's transfer function."""
        transfer = self.transfer
        if transfer == "srgb":
            return self._apply_srgb_gamma(x)
        if transfer == "gamma_1_8":
            return self._apply_gamma_1_8(x)
        return x  # "linear" and "lab": no transfer function

    @property
    def transfer(self) -> str:
        """Transfer function of the output space (see modisp.color.OUTPUT_SPACES)."""
        from ...color.spaces import get_output_space
        return get_output_space(self.output_space).transfer

    def _apply_gamma_1_8(self, x: torch.Tensor) -> torch.Tensor:
        """ProPhoto (ROMM) encoding: a spline toe of slope 32 up to x1, then x^(1/1.8) (reference constants)."""
        x1, y1, s0, s1 = 8.2118790552e-4, 0.019310851, 32.0, 13.064306598

        def encode(x, clip_out):
            B = x / x1
            C = (x1 - x) / x1
            toe = (s0 * x1 * B) * (C * C) + ((y1 * (2.0 - B + C) - (s1 * x1 * C)) * (B * B))
            power = torch.exp(torch.log(bounded(x, x1)) * (1.0 / 1.8))
            return clip_out(torch.where(x <= x1, toe, power))

        if self.leaky:
            # Soft mode: encode the clipped input and add eps * (x - clip(x)).
            return self._wrap_leaky(lambda c: encode(c, lambda r: bounded(r, 0.0, 1.0)), x)
        return encode(self._clip(x), self._clip)

    def _apply_srgb_gamma(self, x: torch.Tensor) -> torch.Tensor:
        """sRGB-encode ``x`` (input and output clipped to [0, 1])."""
        linear_coeff = self.linear_coeff.to(x.device)
        power_coeff = self.power_coeff.to(x.device)
        power_offset = self.power_offset.to(x.device)
        gamma_value = self.gamma_value.to(x.device)
        linear_threshold = self.linear_threshold.to(x.device)

        def encode(x, clip_out):
            return self._srgb_encode(x, clip_out, linear_coeff, power_coeff, power_offset, gamma_value, linear_threshold)

        if self.leaky:
            # Soft mode: as above.
            return self._wrap_leaky(lambda c: encode(c, lambda r: bounded(r, 0.0, 1.0)), x)
        return encode(self._clip(x), self._clip)

    @staticmethod
    def _srgb_encode(x, clip_out, linear_coeff, power_coeff, power_offset, gamma_value, linear_threshold):
        """The sRGB encode of an in-range x, with the output clip ``clip_out``."""
        # Both branches are computed for all pixels (cheaper on GPU than branching).
        linear_output = linear_coeff * x

        # x is limited to >= threshold for the power branch: x^(1/2.4) has an infinite derivative at 0 (NaN
        # gradients). The output is unaffected, since torch.where takes the linear branch below threshold.
        power_exponent = 1.0 / gamma_value
        x_safe = bounded(x, linear_threshold)
        # exp(log) instead of pow: faster, same to 1e-7.
        power_output = power_coeff * torch.exp(torch.log(x_safe) * power_exponent) - power_offset

        result = torch.where(x < linear_threshold, linear_output, power_output)
        return clip_out(result)
    
    def _single_image_forward(
        self,
        image: Union[torch.Tensor, np.ndarray],
        metadata: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Encode one linear image with the output space's transfer function (testing, debugging).

        Args:
            image: (H, W, 3), (3, H, W) or (1, 3, H, W) tensor, or (H, W, 3) array.
            metadata: Unused.

        Returns:
            (3, H, W) tensor in [0, 1].
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        else:
            image = image.float()

        if image.dim() == 2:
            raise ValueError("Expected 3-channel image, got 2D tensor")
        elif image.dim() == 3:
            if image.shape[0] == 3:
                # (3, H, W) -> (1, 3, H, W)
                image = image.unsqueeze(0)
            elif image.shape[2] == 3:
                # (H, W, 3) -> (1, 3, H, W)
                image = image.permute(2, 0, 1).unsqueeze(0)
            else:
                raise ValueError(f"Expected 3 channels, got shape {image.shape}")

        result = self._forward(image, metadata)

        return result.squeeze(0)  # (3, H, W)

    def extra_repr(self) -> str:
        return (f'trainable={self.trainable}, '
                f'threshold={self.linear_threshold.item():.7f}, '
                f'gamma={self.gamma_value.item():.1f}')


def create_gamma_correction_module(trainable: bool = False) -> GammaCorrection:
    """Factory function to create a GammaCorrection module."""
    return GammaCorrection(trainable=trainable)
