"""Exposure curve stage: a per-channel ramp with a quadratic shadow toe (DNG SDK exposure ramp).

Parameters, per image:
    total_exposure = exposure + render_baseline_exposure
    white  = 1 / 2**max(0, total_exposure)
    black  = min(shadows * shadow_scale * stage3_gain * 0.001, 0.99 * white)
    slope  = 1 / (white - black) if white > black else 1
    radius = min(0.5 * black, (1/16) / slope) if slope > 0 else 0

Curve per channel (input clipped to [0, 1]): 0 up to black - radius, a quadratic toe
qScale * (x - (black - radius))**2 with qScale = slope / (4 * radius) up to black + radius
(tangent to the ramp there), then the linear ramp (x - black) * slope, clipped to 1.

An optional scene_gain k (see modisp.modules.kernels.scene_gain) evaluates the ramp at k * x:
black /= k, white /= k, slope *= k, radius /= k.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Union
import warnings
from ...warnings import MetadataWarning, warn as _warn

from ...core.base import Stage
from ...metadata.batch import Metadata
from ..kernels.differentiable_ops import bounded
from ..kernels.scene_gain import get_scene_gain


class ExposureCurve(Stage):
    """Exposure ramp with shadow toe on (N, 3, H, W) ProPhoto RGB; see the module docstring."""
    receptive_field = 0
    in_space = "prophoto"
    out_space = "prophoto"
    # Per-pixel, so the pipeline may run it in row strips (see Pipeline.tile_rows).
    pointwise = True

    required_metadata = [
        'exposure',
        'render_baseline_exposure', 
        'shadows',
        'shadow_scale',
        '_stage3_gain',
        'support_overrange'
    ]
    optional_metadata = ['scene_gain']
    
    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)

        # toe radius limits (kMaxX, kMaxY in the SDK)
        self.k_max_x = 0.5
        self.k_max_y = 1.0 / 16.0
    
    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add ``_ec_black``, ``_ec_white``, ``_ec_slope``, ``_ec_radius`` and ``_ec_support_overrange``, each (N,) or (1,) if uniform."""
        if '_ec_black' in metadata:
            return

        N = image_shape[0]
        device = metadata.device
        dtype = torch.float32

        keys = ['exposure', 'render_baseline_exposure', 'shadows', 'shadow_scale', '_stage3_gain', 'support_overrange']
        all_uniform = all(metadata.is_uniform(k) for k in keys if k in metadata)
        extract_n = 1 if all_uniform else N

        exposure = self._extract_batched_scalar(metadata, 'exposure', extract_n, device, dtype, default=0.0)
        baseline_exposure = self._extract_batched_scalar(metadata, 'render_baseline_exposure', extract_n, device, dtype, default=0.0)
        shadows = self._extract_batched_scalar(metadata, 'shadows', extract_n, device, dtype, default=5.0)
        shadow_scale = self._extract_batched_scalar(metadata, 'shadow_scale', extract_n, device, dtype, default=1.0)
        stage3_gain = self._extract_batched_scalar(metadata, '_stage3_gain', extract_n, device, dtype, default=1.0)
        support_overrange = self._extract_batched_bool(metadata, 'support_overrange', extract_n, device, default=False)

        black, white, slope, radius = self._calculate_curve_parameters(
            exposure, baseline_exposure, shadows, shadow_scale, stage3_gain, device
        )

        metadata.add('_ec_black', black, uniform=all_uniform)
        metadata.add('_ec_white', white, uniform=all_uniform)
        metadata.add('_ec_slope', slope, uniform=all_uniform)
        metadata.add('_ec_radius', radius, uniform=all_uniform)
        metadata.add('_ec_support_overrange', support_overrange, uniform=all_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply the exposure curve to an (N, 3, H, W) batch."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        if x.shape[1] != 3:
            raise ValueError(f"Input tensor must have 3 channels (RGB), got {x.shape[1]} channels")

        if '_ec_black' in metadata:
            black = metadata.get('_ec_black').to(dtype=dtype)
            white = metadata.get('_ec_white').to(dtype=dtype)
            slope = metadata.get('_ec_slope').to(dtype=dtype)
            radius = metadata.get('_ec_radius').to(dtype=dtype)
            support_overrange = metadata.get('_ec_support_overrange')
        else:
            exposure = self._extract_batched_scalar(metadata, 'exposure', batch_size, device, dtype, default=0.0)
            baseline_exposure = self._extract_batched_scalar(metadata, 'render_baseline_exposure', batch_size, device, dtype, default=0.0)
            shadows = self._extract_batched_scalar(metadata, 'shadows', batch_size, device, dtype, default=5.0)
            shadow_scale = self._extract_batched_scalar(metadata, 'shadow_scale', batch_size, device, dtype, default=1.0)
            stage3_gain = self._extract_batched_scalar(metadata, '_stage3_gain', batch_size, device, dtype, default=1.0)
            support_overrange = self._extract_batched_bool(metadata, 'support_overrange', batch_size, device, default=False)
            black, white, slope, radius = self._calculate_curve_parameters(
                exposure, baseline_exposure, shadows, shadow_scale, stage3_gain, device
            )

        # scene_gain k: evaluating the ramp at k * x is exactly black, white, radius / k and slope * k (toe included).
        gain = get_scene_gain(metadata, device, dtype)
        if gain is not None:
            black, white, slope, radius = black / gain, white / gain, slope * gain, radius / gain

        return self._apply_batched_exposure_curve(x, black, white, slope, radius, support_overrange)
    
    def _extract_batched_scalar(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        default: float
    ) -> torch.Tensor:
        """One scalar per image from a metadata field, shape (N,); ``default`` where missing."""
        try:
            values_list = metadata.per_image(key)
        except KeyError:
            return torch.full((batch_size,), default, dtype=dtype, device=device)

        result = torch.full((batch_size,), default, dtype=torch.float32, device=device)

        # Per image, since entries may be tensors, numbers, arrays or lists.
        for i in range(batch_size):
            if i >= len(values_list):
                continue

            val = values_list[i]

            if val is None:
                continue
            elif isinstance(val, torch.Tensor):
                result[i] = val.flatten()[0].to(dtype=torch.float32)
            elif isinstance(val, (int, float)):
                result[i] = float(val)
            elif hasattr(val, '__array__'):
                import numpy as np
                arr = np.asarray(val, dtype=np.float32).flatten()
                if len(arr) > 0:
                    result[i] = float(arr[0])
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                result[i] = float(val[0])
            else:
                _warn("exposure_curve", f"{key} of image {i} has unrecognized type {type(val)}; using the default",
                      "pass a number or a sequence.", MetadataWarning)

        return result.to(dtype=dtype)

    def _extract_batched_bool(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int,
        device: torch.device,
        default: bool
    ) -> torch.Tensor:
        """One bool per image from a metadata field, shape (N,); ``default`` where missing."""
        try:
            values_list = metadata.per_image(key)
        except KeyError:
            return torch.full((batch_size,), default, dtype=torch.bool, device=device)

        result = torch.full((batch_size,), default, dtype=torch.bool, device=device)

        for i in range(batch_size):
            if i >= len(values_list):
                continue

            val = values_list[i]

            if val is None:
                continue
            elif isinstance(val, torch.Tensor):
                result[i] = val.flatten()[0].bool()
            elif isinstance(val, bool):
                result[i] = val
            elif isinstance(val, (int, float)):
                result[i] = bool(val)
            elif hasattr(val, '__array__'):
                import numpy as np
                arr = np.asarray(val).flatten()
                if len(arr) > 0:
                    result[i] = bool(arr[0])
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                result[i] = bool(val[0])
            else:
                _warn("exposure_curve", f"{key} of image {i} has unrecognized type {type(val)}; using the default",
                      "pass a bool or a sequence.", MetadataWarning)

        return result

    def _calculate_curve_parameters(
        self,
        exposure: torch.Tensor,
        baseline_exposure: torch.Tensor,
        shadows: torch.Tensor,
        shadow_scale: torch.Tensor,
        stage3_gain: torch.Tensor,
        device: torch.device
    ) -> tuple:
        """(black, white, slope, radius), each (N,), from the per-image (N,) inputs (formulas in the module docstring)."""
        total_exposure = exposure + baseline_exposure

        # Only positive total exposure lowers the white point; negative exposure is handled by the tone function.
        white = 1.0 / torch.pow(2.0, bounded(total_exposure, 0.0))

        black = shadows * shadow_scale * stage3_gain * 0.001

        # black stays below 0.99 * white so the slope is finite and the ramp monotone
        black = torch.minimum(black, 0.99 * white)

        # Safe denominator: torch.where evaluates both branches, so 1/(white-black) must be finite
        # even at white == black, or the backward pass gives NaN (NaN * 0).
        safe_denom = torch.where(white > black, white - black, torch.ones_like(white))
        slope = torch.where(
            white > black,
            1.0 / safe_denom,
            torch.ones_like(white)
        )

        k_max_x = torch.tensor(self.k_max_x, device=device, dtype=white.dtype)
        k_max_y = torch.tensor(self.k_max_y, device=device, dtype=white.dtype)
        
        safe_slope = torch.where(slope > 0, slope, torch.ones_like(slope))
        radius = torch.where(
            slope > 0,
            torch.minimum(k_max_x * black, k_max_y / safe_slope),
            torch.zeros_like(black)
        )
        
        return black, white, slope, radius
    
    def _apply_batched_exposure_curve(
        self,
        x: torch.Tensor,
        black: torch.Tensor,
        white: torch.Tensor,
        slope: torch.Tensor,
        radius: torch.Tensor,
        support_overrange: torch.Tensor
    ) -> torch.Tensor:
        """Apply the curve to all channels; black, white, slope, radius are (N,), x is (N, C, H, W).

        The SDK clips input and output only without SupportOverrange. The curve clips both itself,
        so the output is in [0, 1] whatever ``support_overrange`` says (kept for the signature).
        """
        # (N,) -> (N, 1, 1, 1)
        view = (-1, 1, 1, 1)
        return self._apply_curve_vectorized(x, black.view(view), white.view(view), slope.view(view), radius.view(view))

    def _apply_curve_vectorized(
        self,
        channel: torch.Tensor,
        black: torch.Tensor,
        white: torch.Tensor,
        slope: torch.Tensor,
        radius: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the curve on ``channel`` (N, C, H, W); parameters broadcast to it (see the module docstring)."""
        # Input clip; its gradient follows the mode.
        x = self._clip(channel)

        # The ramp is evaluated everywhere and clipped at the end instead of assigning the regions
        # by mask, which would give zero gradient for x <= black and x >= white.
        yi = (x - black) * slope

        # Shadow toe: see the module docstring.
        has_radius = radius > 0
        safe_radius = torch.where(has_radius, radius, torch.ones_like(radius))
        qscale = torch.where(
            has_radius, slope / (4.0 * safe_radius), torch.zeros_like(slope)
        )
        toe_arg = bounded(x - (black - radius), 0.0)
        toe = qscale * toe_arg * toe_arg
        in_toe = has_radius & (x < (black + radius))
        yi = torch.where(in_toe, toe, yi)

        if self.leaky:
            # Soft mode: below black - radius the curve continues with slope eps.
            flat = has_radius & (x < (black - radius))
            yi = torch.where(flat, x - (black - radius), yi)

        # Final clip to [0, 1]; its gradient follows the mode.
        y = self._clip(yi)

        return y

    def extra_repr(self) -> str:
        return (f'trainable={self.trainable}, '
                f'k_max_x={self.k_max_x}, '
                f'k_max_y={self.k_max_y}')


def create_exposure_curve_module(trainable: bool = False) -> ExposureCurve:
    """Create an ExposureCurve module."""
    return ExposureCurve(trainable=trainable)