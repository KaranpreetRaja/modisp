"""Editing stage: highlight recovery (3-channel ProPhoto in and out).

    pipeline.insert("tone_map", HighlightRecovery(knee=0.8, strength=1.0))

Valid between ``xyz_to_prophoto`` and ``color_space_transform``; most useful before ``tone_map``,
where linear, scene-referred values can exceed 1.
"""

import torch
import torch.nn as nn
from torch import Tensor

from .._color import ProPhotoStage, luminance
from .._describe import param
from ...kernels.differentiable_ops import bounded


class HighlightRecovery(ProPhotoStage):
    """Soft-knee compression of luminance above ``knee``, applied as a common gain to all channels
    (channel ratios are kept):

        Y' = Y                                         for Y <= knee
        Y' = knee + (1 - knee) * tanh((Y - knee) / (1 - knee))   for Y > knee   (asymptote 1.0)
        out = x * (1 + strength * (Y' / Y - 1))

    The curve is monotonic, bounded by 1 and has slope 1 at the knee. ``strength`` blends from
    identity (0) to full compression (1).

    Args:
        knee: Luminance where compression starts, limited to [0.05, 0.99]. ``nn.Parameter``.
        strength: 0.0 identity, 1.0 full compression. ``nn.Parameter``.
        trainable: Whether ``knee`` and ``strength`` receive gradient updates.
    """
    registry_name = 'highlight_recovery'
    group = 'tone'
    PARAMS = [param('strength', 0.0, 0.0, 1.0, 0.01), param('knee', 0.8, 0.05, 0.99, 0.01)]

    def __init__(self, strength: float = 0.0, knee: float = 0.8, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        self.strength = nn.Parameter(torch.tensor(float(strength)))
        self.knee = nn.Parameter(torch.tensor(float(knee)))
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        y = luminance(x)
        k = bounded(self.knee.to(x), 0.05, 0.99)
        over = bounded(y - k, 0.0)
        y_new = y - over + (1.0 - k) * torch.tanh(over / (1.0 - k))
        ratio = y_new / bounded(y, 1e-6)
        return x * (1.0 + self.strength.to(x) * (torch.where(y > k, ratio, torch.ones_like(ratio)) - 1.0))

    def is_identity(self, metadata) -> bool:
        return float(self.strength) == 0.0 and not self.strength.requires_grad

    def extra_repr(self) -> str:
        return f"strength={float(self.strength):.4g}, knee={float(self.knee):.4g}, trainable={self.trainable}"
