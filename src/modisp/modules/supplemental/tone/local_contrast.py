"""Editing stage: local contrast (clarity), 3-channel ProPhoto in and out.

    pipeline.insert_after("tone_map", LocalContrast(amount=0.5, sigma=20))

Valid between ``xyz_to_prophoto`` and ``color_space_transform``, typically after ``tone_map``.
Spatial stage with ``receptive_field = ceil(3 * sigma)`` (see ``SpatialStage``).
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .._color import luminance
from ...kernels.differentiable_ops import bounded
from .._describe import Describable, param
from .._spatial import SpatialStage, default_radius, gaussian_kernel1d, separable_blur


class LocalContrast(SpatialStage, Describable):
    """Clarity: unsharp mask with a large radius on log luminance, applied as a gain on all channels.

        L = log(Y + eps);  detail = L - GaussianBlur(L, sigma);  out = x * exp(amount * detail)

    Log luminance makes the boost proportional (no halos going negative in shadows); the common
    gain keeps chroma ratios. The large default ``sigma`` (20 px) targets mid-scale contrast; use
    UnsharpMask for fine detail.

    Args:
        amount: 0.0 identity, > 0 more local contrast, < 0 flatter. ``nn.Parameter``.
        sigma: Blur standard deviation in pixels. ``nn.Parameter``.
        radius: Window half-width in pixels, fixed at construction. Default ``ceil(3 * sigma)``.
        trainable: Whether ``amount`` and ``sigma`` receive gradient updates.

    Receptive field: ``radius``.
    """
    registry_name = 'local_contrast'
    group = 'tone'
    in_space = "prophoto"
    in_channels = 3
    out_channels = 3
    PARAMS = [param('amount', 0.0, -1.0, 2.0, 0.01), param('sigma', 20.0, 2.0, 100.0, 1.0)]

    def __init__(self, amount: float = 0.0, sigma: float = 20.0, radius: Optional[int] = None,
                 trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        self.radius = default_radius(sigma) if radius is None else int(radius)
        self.receptive_field = self.radius
        self.amount = nn.Parameter(torch.tensor(float(amount)))
        self.sigma = nn.Parameter(torch.tensor(float(sigma)))
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        y = luminance(x)
        L = torch.log(bounded(y, 0.0) + 1e-4)
        detail = L - separable_blur(L, gaussian_kernel1d(self.sigma, self.radius, x.dtype, x.device))
        return x * torch.exp(self.amount.to(x) * detail)

    def is_identity(self, metadata) -> bool:
        return float(self.amount) == 0.0 and not self.amount.requires_grad

    def extra_repr(self) -> str:
        return (f"amount={float(self.amount):.4g}, sigma={float(self.sigma):.4g}, radius={self.radius}, "
                f"trainable={self.trainable}")
