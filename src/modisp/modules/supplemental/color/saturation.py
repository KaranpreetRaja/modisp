"""Editing stage: saturation (3-channel ProPhoto in and out, linear or tone-mapped).

    pipeline.insert_after("tone_map", Saturation(1.2))

Valid anywhere between ``xyz_to_prophoto`` and ``color_space_transform``, typically after
``tone_map`` or just after ``xyz_to_prophoto``. Elsewhere it warns (StageCompatibilityWarning).
"""

import torch
import torch.nn as nn
from torch import Tensor

from .._color import ProPhotoStage, luminance
from .._describe import param


class Saturation(ProPhotoStage):
    """Chroma scaling about the luminance: ``out = Y + saturation * (x - Y)``, ``Y`` = ProPhoto luminance.

    Moves each pixel toward or away from the gray of equal luminance, so ``Y`` is preserved. Values > 1 can
    leave [0, 1] or go negative on saturated pixels; nothing is clipped here.

    Args:
        saturation: 1.0 identity, 0.0 grayscale, > 1 more colorful. ``nn.Parameter``.
        trainable: Whether ``saturation`` receives gradient updates.
    """
    registry_name = 'saturation'
    group = 'color'
    PARAMS = [param('saturation', 1.0, 0.0, 2.0, 0.01)]

    def __init__(self, saturation: float = 1.0, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        self.saturation = nn.Parameter(torch.tensor(float(saturation)))
        self._finish_init()

    def forward(self, x: Tensor) -> Tensor:
        y = luminance(x)
        return y + self.saturation.to(x) * (x - y)

    def is_identity(self, metadata) -> bool:
        return float(self.saturation) == 1.0 and not self.saturation.requires_grad

    def extra_repr(self) -> str:
        return f"saturation={float(self.saturation):.4g}, trainable={self.trainable}"
