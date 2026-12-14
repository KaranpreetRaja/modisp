"""Viewers for ``pipe.trace`` results.

    tr = pipe.trace("img.dng")
    modisp.debug.print_shapes(tr)              # one line per stage
    modisp.debug.save_stages(tr, "stages")     # 00_pre_linearization_operations.png, ...

    pipe.trace("img.dng", on_stage=modisp.debug.print_stage)   # print while rendering
"""

import os
from typing import List, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from .core.stages import StageOutputs

__all__ = ["save_stages", "print_shapes", "print_stage"]


def _images(value) -> List[Tensor]:
    """The (C, H, W) images of one stage entry: a (N, C, H, W) tensor or a list of (C, h, w) tensors."""
    if isinstance(value, Tensor):
        return list(value.unbind(0)) if value.dim() == 4 else [value]
    return list(value)


def _shape(value) -> str:
    if isinstance(value, Tensor):
        return str(tuple(value.shape))
    return "[" + ", ".join(str(tuple(v.shape)) for v in value) + "]"


def print_shapes(trace: StageOutputs) -> None:
    """Print each kept stage's name and output shape, then the final output's."""
    for i, (name, value) in enumerate(trace.items()):
        print(f"[{i:2d}] {name:30s} {_shape(value)}")
    if trace.output is not None:
        print(f"     {'output':30s} {_shape(trace.output)}")


def print_stage(name: str, x: Tensor, meta) -> None:
    """An ``on_stage`` hook that prints each stage's name and output shape as the render runs."""
    print(f"{name:30s} {tuple(x.shape)}")


def save_stages(trace: StageOutputs, directory: Union[str, os.PathLike],
                formats: Union[str, Sequence[str]] = "png") -> List[str]:
    """Save every entry of ``trace`` to ``directory`` and return the paths written.

    Files are named ``{index:02d}_{stage}.{ext}`` (``_{k}`` is added per image when an entry holds several).
    ``formats`` is "png" (values clipped to [0, 1], 8 bit, one-plane raws in grey), "pt", "npy", or a list of
    them. PNGs need Pillow.
    """
    formats = [formats] if isinstance(formats, str) else list(formats)
    unknown = [f for f in formats if f not in ("png", "pt", "npy")]
    if unknown:
        raise ValueError(f"formats must be 'png', 'pt' or 'npy', got {unknown}")
    os.makedirs(directory, exist_ok=True)
    written = []
    for i, (name, value) in enumerate(trace.items()):
        images = _images(value)
        for k, img in enumerate(images):
            stem = os.path.join(directory, f"{i:02d}_{name}" + (f"_{k}" if len(images) > 1 else ""))
            img = img.detach().cpu()
            for fmt in formats:
                path = f"{stem}.{fmt}"
                if fmt == "pt":
                    torch.save(img, path)
                elif fmt == "npy":
                    np.save(path, img.numpy())
                else:
                    _save_png(img, path)
                written.append(path)
    return written


def _save_png(img: Tensor, path: str) -> None:
    from PIL import Image
    planes = img[:3] if img.shape[0] >= 3 else img[:1]
    a = (planes.float().clip(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    Image.fromarray(a[..., 0] if a.shape[2] == 1 else a).save(path)
