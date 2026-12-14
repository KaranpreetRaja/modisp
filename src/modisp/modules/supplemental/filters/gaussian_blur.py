"""Supplemental stage: separable Gaussian blur on (N, C, H, W), any C, any space.

    pipeline.insert_after("demosaic", GaussianBlur(1.0))
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .._spatial import SpatialStage, default_radius, gaussian_kernel1d, separable_blur
from .._describe import Describable, param


class GaussianBlur(SpatialStage, Describable):
    """Separable Gaussian blur of every channel, reflect padding at the borders.

    Args:
        sigma: Standard deviation in pixels (``nn.Parameter``).
        radius: Kernel half-width in pixels, fixed at construction (window is 2*radius+1).
            Default ``ceil(3 * sigma)``.
        trainable: Whether ``sigma`` receives gradient updates.

    Receptive field: ``radius``.

    Differentiable in the input and in ``sigma`` (``|sigma|`` floored at 1e-4); as sigma -> 0 the
    stage becomes the identity. ``radius`` is structural and gets no gradient.
    """

    registry_name = 'gaussian_blur'
    group = 'filters'
    in_channels = None
    PARAMS = [param('sigma', 1.0, 0.0, 10.0, 0.1)]

    def __init__(self, sigma: float = 1.0, radius: Optional[int] = None, trainable: bool = False,
                 **kwargs):
        super().__init__(trainable, **kwargs)
        self.radius = default_radius(sigma) if radius is None else int(radius)
        if self.radius < 0:
            raise ValueError(f"radius must be >= 0, got {radius}")
        if trainable and self.radius == 0:
            raise ValueError(f"trainable=True with sigma={sigma} gives radius 0, a window that "
                             "never changes, so sigma gets no gradient; pass radius=... (at least 1)")
        self.receptive_field = self.radius
        self.sigma = nn.Parameter(torch.tensor(float(sigma)))
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        """Blur ``x`` (N, C, H, W)."""
        if self.radius == 0:
            return x
        return separable_blur(x, gaussian_kernel1d(self.sigma, self.radius, x.dtype, x.device))

    def is_identity(self, metadata) -> bool:
        return self.radius == 0

    def extra_repr(self) -> str:
        return f"sigma={float(self.sigma):.4g}, radius={self.radius}, trainable={self.trainable}"
