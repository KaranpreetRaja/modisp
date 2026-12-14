"""Supplemental stage: bilateral denoising on (N, C, H, W), any C; meant for linear camera RGB
after demosaic (values ~[0, 1]).

    pipeline.insert_after("demosaic", BilateralDenoise(sigma_spatial=1.0, sigma_range=0.02))
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .._spatial import SpatialStage, default_radius, positive, reflect_pad
from .._describe import Describable, param


class BilateralDenoise(SpatialStage, Describable):
    """Edge-preserving bilateral filter (Tomasi & Manduchi 1998), joint over channels.

        out(p) = sum_q w(p, q) x(q) / sum_q w(p, q)
        w(p, q) = exp(-|p - q|^2 / (2 sigma_spatial^2) - d(p, q)^2 / (2 sigma_range^2))

    ``d(p, q)^2`` is the channel mean of ``(x_c(p) - x_c(q))^2`` (so ``sigma_range`` is independent of
    the channel count); q runs over the disc ``|p - q| <= radius``. The center weight is 1, so the
    normalizer never vanishes.

    Args:
        sigma_spatial: Spatial standard deviation in pixels (``nn.Parameter``).
        sigma_range: Range standard deviation in the input's units (``nn.Parameter``). 0.01-0.05
            suits linear camera RGB in [0, 1]. Noise grows with the signal, so a fixed value
            smooths shadows more than highlights.
        radius: Window half-width in pixels, fixed at construction. Default ``ceil(2 * sigma_spatial)``.
        trainable: Whether the two sigmas receive gradient updates.

    Receptive field: ``radius``.

    Differentiable in the input and both sigmas (``|sigma|`` floored at 1e-4); sigma_spatial -> 0 or
    sigma_range -> 0 gives the identity.
    """

    registry_name = 'bilateral_denoise'
    group = 'denoise'
    in_channels = None
    PARAMS = [param('sigma_spatial', 1.0, 0.0, 5.0, 0.1), param('sigma_range', 0.02, 0.0, 0.2, 0.005)]

    def __init__(self, sigma_spatial: float = 1.0, sigma_range: float = 0.02, radius: Optional[int] = None,
                 trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        self.radius = default_radius(sigma_spatial, 2.0) if radius is None else int(radius)
        if self.radius < 0:
            raise ValueError(f"radius must be >= 0, got {radius}")
        if trainable and self.radius == 0:
            raise ValueError(f"trainable=True with sigma_spatial={sigma_spatial} gives radius 0, a window "
                             "that never changes, so the sigmas get no gradient; pass radius=... (at least 1)")
        self.receptive_field = self.radius
        self.sigma_spatial = nn.Parameter(torch.tensor(float(sigma_spatial)))
        self.sigma_range = nn.Parameter(torch.tensor(float(sigma_range)))
        offsets = [(dy, dx) for dy in range(-self.radius, self.radius + 1)
                   for dx in range(-self.radius, self.radius + 1)
                   if (dy, dx) != (0, 0) and dy * dy + dx * dx <= self.radius * self.radius]
        self._offsets = offsets
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        """Denoise ``x`` (N, C, H, W)."""
        r = self.radius
        if r == 0 or not self._offsets:
            return x
        H, W = x.shape[-2:]
        inv_s2 = 0.5 / positive(self.sigma_spatial).to(x) ** 2
        inv_r2 = 0.5 / positive(self.sigma_range).to(x) ** 2
        xp = reflect_pad(x, r)
        num = x.clone()                                  # center: weight 1
        den = torch.ones_like(x[:, :1])
        for dy, dx in self._offsets:
            n = xp[:, :, r + dy:r + dy + H, r + dx:r + dx + W]
            d2 = (n - x).pow(2).mean(dim=1, keepdim=True)
            w = torch.exp(-(dy * dy + dx * dx) * inv_s2 - d2 * inv_r2)
            num = num + w * n
            den = den + w
        return num / den

    def is_identity(self, metadata) -> bool:
        return self.radius == 0

    def extra_repr(self) -> str:
        return (f"sigma_spatial={float(self.sigma_spatial):.4g}, sigma_range={float(self.sigma_range):.4g}, "
                f"radius={self.radius}, trainable={self.trainable}")
