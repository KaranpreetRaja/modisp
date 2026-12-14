"""Batch samplers that keep a batch's samples compatible with each other.

Each batch comes from one ShapeGroup (same shape, camera, CFA and plane count), so batches are never
padded and need no re-dispatch for mixed CFA or plane counts.
"""

from __future__ import annotations

import random
from typing import Iterator, List, Optional, Sequence

try:
    from torch.utils.data import Sampler as _TorchSampler
except Exception:                                    # torch without utils.data
    class _TorchSampler:                             # type: ignore
        def __init__(self, *a, **k): pass

from .scan import Corpus, ShapeGroup

__all__ = ["ShapeGroupedBatchSampler"]


class ShapeGroupedBatchSampler(_TorchSampler):
    """Yields lists of indices, never mixing shape groups.

    Args:
        corpus: the scanned corpus whose `groups` define compatibility.
        batch_size: images per batch.
        shuffle: shuffle within a group only; group order is set by `group_order`.
        group_order: ``size_desc`` (default) visits the largest groups first, ``key`` is
            deterministic by camera/shape, ``shuffle`` randomizes group order.
        drop_last: drop a group's trailing partial batch.
        pad_last: repeat samples to fill a group's trailing partial batch, so every batch has
            the same shape. Repeated indices are listed in `padded_indices`.
        seed: RNG seed for `shuffle` / ``group_order='shuffle'``.
    """

    def __init__(
        self,
        corpus: Corpus,
        batch_size: int,
        *,
        shuffle: bool = False,
        group_order: str = "size_desc",
        drop_last: bool = False,
        pad_last: bool = False,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if drop_last and pad_last:
            raise ValueError("drop_last and pad_last are mutually exclusive")
        self.corpus = corpus
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.group_order = group_order
        self.drop_last = bool(drop_last)
        self.pad_last = bool(pad_last)
        self.seed = int(seed)
        self.epoch = 0
        self.padded_indices: List[int] = []

    def set_epoch(self, epoch: int) -> None:
        """Reseed per epoch, matching `DistributedSampler`'s convention."""
        self.epoch = int(epoch)

    def _ordered_groups(self) -> List[ShapeGroup]:
        return self.corpus.order_groups(self.group_order,
                                        seed=self.seed + self.epoch)

    def batches(self) -> List[List[int]]:
        """The batch plan; deterministic for a given seed and epoch."""
        rng = random.Random(self.seed + self.epoch * 7919)
        out: List[List[int]] = []
        self.padded_indices = []
        for g in self._ordered_groups():
            idx = list(g.indices)
            if self.shuffle:
                rng.shuffle(idx)
            for i in range(0, len(idx), self.batch_size):
                chunk = idx[i:i + self.batch_size]
                if len(chunk) < self.batch_size:
                    if self.drop_last:
                        continue
                    if self.pad_last and chunk:
                        need = self.batch_size - len(chunk)
                        fill = [chunk[j % len(chunk)] for j in range(need)]
                        self.padded_indices.extend(fill)
                        chunk = chunk + fill
                out.append(chunk)
        return out

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self.batches())

    def __len__(self) -> int:
        total = 0
        for g in self.corpus.groups:
            n = g.n_images
            total += (n // self.batch_size if self.drop_last
                      else (n + self.batch_size - 1) // self.batch_size)
        return total

    def group_for_batch(self) -> List[ShapeGroup]:
        """The `ShapeGroup` behind each batch, in the same order as `batches()`.

        The loader uses it to release a group's compile slot once the group is finished.
        """
        out: List[ShapeGroup] = []
        for g in self._ordered_groups():
            n = g.n_images
            k = (n // self.batch_size if self.drop_last
                 else (n + self.batch_size - 1) // self.batch_size)
            out.extend([g] * k)
        return out
