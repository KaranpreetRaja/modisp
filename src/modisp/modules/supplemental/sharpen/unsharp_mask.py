"""Supplemental stage: unsharp-mask sharpening on (N, C, H, W).

    pipeline.insert_after("tone_map", UnsharpMask(radius=1.0, amount=0.5))   # or after xyz_to_prophoto

Meant for linear or tone-mapped ProPhoto; any C with ``channels="per_channel"``. The output is not
clipped, so halos may leave [0, 1].
"""

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .._spatial import SpatialStage, default_radius, gaussian_kernel1d, positive, separable_blur
from .._describe import Describable, param

PROPHOTO_LUMA = (0.2880402, 0.7118741, 0.0000857)


class UnsharpMask(SpatialStage, Describable):
    """Unsharp mask: ``out = x + amount * gate(detail) * detail``, ``detail = s - GaussianBlur(s)``.

    ``s`` is the luminance (``channels="luminance"``; the detail is added to every channel, so
    color differences are kept) or each channel on its own (``channels="per_channel"``).

    Soft threshold: ``gate(d) = sigmoid((|d| - threshold) / threshold_softness)``.

    Args:
        radius: Gaussian sigma of the blur in pixels (as in image editors and
            ``skimage.filters.unsharp_mask``). ``nn.Parameter``.
        amount: Strength; 0 is the identity. ``nn.Parameter``.
        threshold: Detail magnitude below which sharpening fades out, in input units. ``nn.Parameter``.
        kernel_radius: Blur window half-width in pixels, fixed at construction. Default
            ``ceil(3 * radius)``.
        channels: ``"luminance"`` (default) or ``"per_channel"``.
        luma_weights: Per-channel luminance weights (default: linear ProPhoto Y). If the channel
            count does not match, the channel mean is used.
        threshold_softness: Width of the soft threshold (fixed).
        trainable: Whether radius, amount and threshold receive gradients.

    Receptive field: ``kernel_radius``.

    Differentiable in the input, ``radius`` (kept positive), ``amount`` and ``threshold``;
    amount -> 0 or radius -> 0 gives the identity.
    """

    registry_name = 'unsharp_mask'
    group = 'sharpen'
    in_channels = None
    PARAMS = [param('radius', 1.0, 0.0, 10.0, 0.1), param('amount', 0.5, 0.0, 3.0, 0.05),
              param('threshold', 0.0, 0.0, 0.1, 0.002)]

    def __init__(self, radius: float = 1.0, amount: float = 0.5, threshold: float = 0.0,
                 kernel_radius: Optional[int] = None, channels: str = "luminance",
                 luma_weights: Sequence[float] = PROPHOTO_LUMA, threshold_softness: float = 0.002,
                 trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        if channels not in ("luminance", "per_channel"):
            raise ValueError(f"channels must be 'luminance' or 'per_channel', got {channels!r}")
        self.kernel_radius = default_radius(radius) if kernel_radius is None else int(kernel_radius)
        if self.kernel_radius < 0:
            raise ValueError(f"kernel_radius must be >= 0, got {kernel_radius}")
        if trainable and self.kernel_radius == 0:
            raise ValueError(f"trainable=True with radius={radius} gives kernel_radius 0, a window that "
                             "never changes, so nothing is learned; pass kernel_radius=... (at least 1)")
        self.receptive_field = self.kernel_radius
        self.channels = channels
        self.threshold_softness = float(threshold_softness)
        self.radius = nn.Parameter(torch.tensor(float(radius)))
        self.amount = nn.Parameter(torch.tensor(float(amount)))
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.register_buffer('luma_weights', torch.tensor([float(w) for w in luma_weights]), persistent=False)
        self._finish_init()

    def _luminance(self, x: Tensor) -> Tensor:
        w = self.luma_weights
        if w.numel() != x.shape[1]:
            return x.mean(dim=1, keepdim=True)
        return (x * w.to(x).view(1, -1, 1, 1)).sum(dim=1, keepdim=True)

    def forward(self, x: Tensor) -> Tensor:
        """Sharpen ``x`` (N, C, H, W)."""
        if self.kernel_radius == 0:
            return x
        kernel = gaussian_kernel1d(self.radius, self.kernel_radius, x.dtype, x.device)
        s = self._luminance(x) if self.channels == "luminance" else x
        detail = s - separable_blur(s, kernel)
        gate = torch.sigmoid((detail.abs() - self.threshold.to(x)) / self.threshold_softness)
        return x + self.amount.to(x) * gate * detail

    def is_identity(self, metadata) -> bool:
        return self.kernel_radius == 0

    def extra_repr(self) -> str:
        return (f"radius={float(self.radius):.4g}, amount={float(self.amount):.4g}, "
                f"threshold={float(self.threshold):.4g}, kernel_radius={self.kernel_radius}, "
                f"channels={self.channels!r}, trainable={self.trainable}")
