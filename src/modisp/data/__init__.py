"""Datasets, loaders and batch rendering.

    from modisp.data import RawDataset, PatchDataset, RawLoader, render_many, collate

``collate`` stacks dataset items for a torch DataLoader. The padding helpers stay in ``collate.py``.
"""

from .collate import collate
from .dataset import PatchDataset, RawDataset
from .loader import RawLoader
from .render import RenderReport, render_many

__all__ = [
    "RawDataset",
    "PatchDataset",
    "RawLoader",
    "render_many",
    "RenderReport",
    "collate",
]
