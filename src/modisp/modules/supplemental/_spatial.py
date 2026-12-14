"""Shared numerics for the supplemental spatial stages (blur, denoise, sharpen).

- ``SpatialStage``: base of the image-to-image filters; plans crops from ``receptive_field``.
- ``reflect_pad`` / ``taps``: border handling and shifted views without copies.
- ``positive`` / ``gaussian_kernel1d`` / ``separable_blur``: learnable-sigma Gaussian filtering.
"""

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ...core.base import Stage
from ...core.stages import SAME_SPACE
from ..kernels.differentiable_ops import bounded


def reflect_pad(x: Tensor, r: int) -> Tensor:
    """Reflect-pad (no edge repeat) the last two dims of (N, C, H, W) by ``r``.

    Reflection keeps row/column parity, so a 2x2 CFA phase is preserved. Falls back to edge
    replication when the image is too small to reflect (``r >= H`` or ``W``).
    """
    if r <= 0:
        return x
    H, W = x.shape[-2:]
    mode = 'reflect' if r < H and r < W else 'replicate'
    return F.pad(x, (r, r, r, r), mode=mode)


def taps(t: Tensor, r: int) -> Callable[[int, int], Tensor]:
    """``tap(dy, dx)[..., i, j] == t[..., i + dy, j + dx]`` for |dy|, |dx| <= r (edge-replicated).

    ``t`` is padded once; each tap is a view of the padded tensor.
    """
    H, W = t.shape[-2:]
    flat = t.reshape(-1, 1, H, W)
    padded = F.pad(flat, (r, r, r, r), mode='replicate').reshape(*t.shape[:-2], H + 2 * r, W + 2 * r)

    def tap(dy: int, dx: int) -> Tensor:
        return padded[..., r + dy:r + dy + H, r + dx:r + dx + W]
    return tap


def positive(p: Tensor, eps: float = 1e-4) -> Tensor:
    """``|p|`` floored at ``eps``, keeps a learnable sigma strictly positive."""
    return bounded(p.abs(), eps)


def default_radius(sigma: float, k: float = 3.0) -> int:
    """Window half-width ``ceil(k * sigma)`` (0 for sigma <= 0)."""
    return max(0, int(math.ceil(k * float(sigma)))) if sigma > 0 else 0


def gaussian_kernel1d(sigma: Tensor, radius: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Normalized 1-D Gaussian of half-width ``radius``, differentiable in ``sigma``.

    As sigma -> 0 it becomes the unit impulse (off-center taps underflow to 0).
    """
    x = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    s = positive(sigma.to(device=device, dtype=dtype))
    k = torch.exp(-0.5 * (x / s) ** 2)
    return k / k.sum()


def separable_blur(x: Tensor, kernel: Tensor) -> Tensor:
    """Blur every channel of (N, C, H, W) with a separable 1-D kernel, reflect borders."""
    r = (kernel.numel() - 1) // 2
    if r == 0:
        return x * kernel[0]
    C = x.shape[1]
    xp = reflect_pad(x, r)
    kh = kernel.view(1, 1, 1, -1).expand(C, 1, 1, kernel.numel())
    kv = kernel.view(1, 1, -1, 1).expand(C, 1, kernel.numel(), 1)
    return F.conv2d(F.conv2d(xp, kh, groups=C), kv, groups=C)


class SpatialStage(Stage):
    """Base of the supplemental image filters: ``forward(x)`` on (N, C, H, W), any C.

    Subclasses set ``self.receptive_field`` (window half-width, pixels) in ``__init__`` and
    implement ``forward``. No metadata is read; the input space is passed through.

    Crops: ``input_rect`` grows the requested rectangle by ``receptive_field`` on the stage-3 grid,
    so a crop render is exact when the stage sits between ``demosaic`` and
    ``post_demosaic_operations`` (OpcodeList3 drops the margin). Placed later, the stage is not
    crop-safe and a crop renders the full image and then crops it.
    """
    pointwise = False
    needs_position = False
    batch_independent = True
    in_space: Optional[str] = None
    out_space = SAME_SPACE
    receptive_field = 0

    required_metadata = []

    def _finish_init(self) -> None:
        """Apply ``trainable`` to the parameters created after ``Stage.__init__``."""
        self.set_trainable(self.trainable)

    def input_rect(self, rect, metadata, i: int, ctx):
        """``rect`` grown by ``receptive_field``."""
        r = int(self.receptive_field or 0)
        if r == 0:
            return rect
        H, W = ctx.stage3_hw or (ctx.full_height * ctx.scale[0], ctx.full_width * ctx.scale[1])
        return rect.expanded(r).clipped(H, W)
