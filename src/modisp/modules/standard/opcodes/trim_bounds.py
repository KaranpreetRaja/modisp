"""TrimBounds opcode (DNG opcode ID 6).

Trims the image to Top/Left/Bottom/Right (spec p113): the kept rectangle becomes the whole image
with its top-left at (0, 0), so every later step (opcodes, demosaic, default crop) sees the
smaller image. The DNG SDK rejects the file if the rectangle is empty or not inside the image.

  * OpcodeList2 / OpcodeList3: the tensor is the image, so it is cropped. Later steps read the
    new size through ``base.trimmed_extents``. The CFA pattern is not re-phased (the SDK keeps it
    relative to the new top-left), so an odd trim in list 2 shifts the colors as in the SDK.
  * OpcodeList1: the stage-1 image is the whole raw page, which the ActiveArea-cropped input does
    not hold; the parent runs such a list on the full raw page
    (``OpcodeListOperations._forward_stage1_frames``) and this module crops that.

In a batch, a trimmed image is moved to the top-left of a zero-padded tensor sized for the
largest image.
"""

from typing import List, Optional

import torch

from ....core.base import Stage
from ....metadata.batch import Metadata
from .base import (TRIM_BOUNDS_ID, list_opcodes, prior_lists, trim_rect,
                                                 trimmed_extents)


class TrimBounds(Stage):
    """DNG TrimBounds opcode (ID 6) - crop the image."""

    OPCODE_IDS = (TRIM_BOUNDS_ID,)

    required_metadata: List[str] = []
    optional_metadata = ['opcode_lists', 'original_height', 'original_width']

    def __init__(self, trainable: bool = False, list_tag: Optional[int] = None, **kwargs):
        super().__init__(trainable, **kwargs)
        self.list_tag = list_tag

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        N, C, H, W = x.shape
        per_image = list_opcodes(metadata, N, self.list_tag, self.OPCODE_IDS)
        if not any(per_image):
            return x
        extents = trimmed_extents(metadata, N, prior_lists(self.list_tag), (H, W)) or [(H, W)] * N
        windows = []
        for i in range(N):
            top, left, (h, w) = 0, 0, extents[i]
            for op in per_image[i]:
                t, l, h, w = trim_rect(op.data, h, w)
                top, left = top + t, left + l
            windows.append((top, left, h, w))
        if N == 1:
            t, l, h, w = windows[0]
            return x[:, :, t:t + h, l:l + w]
        out = x.new_zeros(N, C, max(w[2] for w in windows), max(w[3] for w in windows))
        for i, (t, l, h, w) in enumerate(windows):
            out[i, :, :h, :w] = x[i, :, t:t + h, l:l + w]
        return out

    def extra_repr(self) -> str:
        return f'list_tag={self.list_tag}'
