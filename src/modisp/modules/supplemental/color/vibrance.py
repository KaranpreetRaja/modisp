"""Editing stage: vibrance (3-channel ProPhoto in and out).

    pipeline.insert_after("tone_map", Vibrance(0.5))

Valid between ``xyz_to_prophoto`` and ``color_space_transform``, typically after ``tone_map``.
"""

import torch
import torch.nn as nn
from torch import Tensor

from .._color import ProPhotoStage, luminance
from .._describe import param


class Vibrance(ProPhotoStage):
    """Saturation that favors dull colors: ``out = Y + (1 + amount * (1 - s)^2) * (x - Y)``, where
    ``s = chroma / (chroma + Y + eps)`` in [0, 1) is the pixel's relative saturation.

    Muted pixels (s ~ 0) get the full gain ``1 + amount``; vivid pixels (s -> 1) are left alone.
    ``Y`` (ProPhoto luminance) is preserved. Negative ``amount`` mutes dull colors first.

    Args:
        amount: 0.0 identity, > 0 boosts muted colors, < 0 mutes them. ``nn.Parameter``.
        trainable: Whether ``amount`` receives gradient updates.
    """
    registry_name = 'vibrance'
    group = 'color'
    PARAMS = [param('amount', 0.0, -1.0, 1.0, 0.01)]

    def __init__(self, amount: float = 0.0, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        self.amount = nn.Parameter(torch.tensor(float(amount)))
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        y = luminance(x)
        d = x - y
        chroma = torch.sqrt((d * d).sum(dim=1, keepdim=True) + 1e-12)   # keeps the gradient finite at 0
        s = chroma / (chroma + y.abs() + 1e-4)
        gain = 1.0 + self.amount.to(x) * (1.0 - s) ** 2
        return y + gain * d

    def is_identity(self, metadata) -> bool:
        return float(self.amount) == 0.0 and not self.amount.requires_grad

    def extra_repr(self) -> str:
        return f"amount={float(self.amount):.4g}, trainable={self.trainable}"
