"""Shared pieces of the supplemental color/tone stages: ProPhoto luminance and a pointwise base."""

from typing import Optional

import torch
from torch import Tensor

from ...core.base import Stage
from ...core.stages import SAME_SPACE
from ._describe import Describable

# Y row of linear ProPhoto RGB -> XYZ (D50): the luminance of a ProPhoto pixel.
PROPHOTO_LUMA = (0.2880402, 0.7118741, 0.0000857)


def luminance(x: Tensor) -> Tensor:
    """Luminance (N, 1, H, W) of a 3-channel ProPhoto tensor (N, 3, H, W)."""
    w = torch.tensor(PROPHOTO_LUMA, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(dim=1, keepdim=True)


class ProPhotoStage(Stage, Describable):
    """Base of the editing stages: 3-channel ProPhoto in, same space out, no metadata.

    Valid between ``xyz_to_prophoto`` and ``color_space_transform``; elsewhere ``check_neighbours``
    emits ``StageCompatibilityWarning``.
    """
    pointwise = True
    needs_position = False
    batch_independent = True
    in_space: Optional[str] = "prophoto"
    out_space = SAME_SPACE
    receptive_field = 0
    in_channels = 3
    out_channels = 3
    required_metadata = []

    def _finish_init(self) -> None:
        """Apply ``trainable`` to the parameters created after ``Stage.__init__``."""
        self.set_trainable(self.trainable)
