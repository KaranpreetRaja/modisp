"""Map-style datasets over `Sample`s.

`RawDataset[i]` returns an unbatched item, as any PyTorch dataset does: a float32 `(C, H, W)`
tensor (code / 65535) and a `Metadata` of batch size 1. An item renders directly:

    ds = RawDataset.from_directory(root)
    raw, meta = ds[0]
    out = modisp.StandardPipeline()(raw, meta)

`torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=modisp.data.collate)` batches items of
one size. `RawLoader` batches the same samples on a faster path that keeps the raw values as 16-bit
integers until they are on the device.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from torch import Tensor

try:
    from torch.utils.data import Dataset as _TorchDataset
except Exception:                                    # torch without utils.data
    class _TorchDataset:                             # type: ignore
        pass

from .scan import Corpus, group_samples, scan_directory, scan_paths
from .sources import (
    ArrayRaw,
    DictMeta,
    DngMeta,
    DngRaw,
    FullImage,
    LoadContext,
    NpyRaw,
    Patch,
    RandomPatch,
    Region,
    Sample,
    TensorRaw,
    WorkerCache,
)

__all__ = ["RawDataset", "PatchDataset"]


class RawDataset(_TorchDataset):
    """Dataset of `Sample`s.

    Args:
        corpus: scanned `Corpus` (samples + shape groups).
        desired_keys: metadata fields to extract. `None` means the full dump.
        cache_dir: directory for the on-disk metadata cache and the scan result (off by default).
        cache_bytes: per-worker decoded-plane LRU budget; only useful when several samples
            share a `RawRef` (patch workloads).
        decode_workers: tile-decode threads inside one `read_raw_visible`. Leave as None; the
            loader sets it from the worker count.
        raw_dtype: "float32" (default) makes an item `(float32 (C, H, W) raw, Metadata)`.
            "uint16" is advanced:
            an item is the raw codes as the file stores them, `(C, H, W)`, and the metadata as a
            plain dict.
    """

    def __init__(
        self,
        corpus: Corpus,
        *,
        desired_keys: Optional[Sequence[str]] = None,
        cache_dir: Optional[str] = None,
        cache_bytes: int = 0,
        decode_workers: Optional[int] = None,
        raw_dtype: str = "float32",
    ) -> None:
        if raw_dtype not in ("float32", "uint16"):
            raise ValueError(f"raw_dtype must be 'float32' or 'uint16', got {raw_dtype!r}")
        self.corpus = corpus
        self.samples: List[Sample] = corpus.samples
        self.desired_keys = list(desired_keys) if desired_keys else None
        self.cache_dir = cache_dir
        self.cache_bytes = int(cache_bytes)
        self.decode_workers = decode_workers
        self.raw_dtype = raw_dtype
        self.pipeline = None                         # PatchDataset sets it; None plans with StandardPipeline
        self._cache: Optional[WorkerCache] = None

    @classmethod
    def from_directory(cls, root: Union[str, Path], *, recursive: bool = True,
                       limit: Optional[int] = None,
                       num_workers: Optional[int] = None, **kw) -> "RawDataset":
        """Scan `root`. `num_workers` is the number of scan threads (None plans it)."""
        corpus = scan_directory(root, recursive=recursive, limit=limit,
                                num_workers=num_workers, cache_path=_scan_cache(kw))
        return cls(corpus, **kw)

    @classmethod
    def from_paths(cls, paths: Sequence[str], *, num_workers: Optional[int] = None,
                   **kw) -> "RawDataset":
        return cls(scan_paths(list(paths), num_workers=num_workers,
                              cache_path=_scan_cache(kw)), **kw)

    @classmethod
    def from_samples(cls, samples: Sequence[Sample], *,
                     num_workers: Optional[int] = None, **kw) -> "RawDataset":
        return cls(group_samples(list(samples), num_workers=num_workers), **kw)

    @classmethod
    def from_pairs(cls, raws: Sequence[Any], metas: Sequence[Any],
                   **kw) -> "RawDataset":
        """Zip raw and metadata sources into a dataset; they need not be the same files or kind.

            RawDataset.from_pairs([NpyRaw("a.npy")], [DngMeta("a.dng")])
        """
        if len(raws) != len(metas):
            raise ValueError(f"raws ({len(raws)}) and metas ({len(metas)}) "
                             "must be the same length")
        samples = [Sample(raw=_coerce_raw(r), meta=_coerce_meta(m))
                   for r, m in zip(raws, metas)]
        return cls.from_samples(samples, **kw)

    def _like(self, corpus: Corpus) -> "RawDataset":
        """Shallow copy over `corpus`: keeps the class and every attribute (pipeline included)."""
        new = copy.copy(self)
        new.corpus = corpus
        new.samples = corpus.samples
        new._cache = None
        return new

    def subset(self, indices: Sequence[int]) -> "RawDataset":
        keep = sorted(set(int(i) for i in indices))
        remap = {old: new for new, old in enumerate(keep)}
        from .scan import ShapeGroup
        groups = []
        for g in self.corpus.groups:
            kept = [remap[i] for i in g.indices if i in remap]
            if kept:
                groups.append(ShapeGroup(g.key, kept))
        return self._like(Corpus(samples=[self.samples[i] for i in keep], groups=groups))

    def split(self, train: float = 0.8, val: float = 0.1, test: float = 0.1,
              *, seed: int = 0, stratify_by_group: bool = True
              ) -> Dict[str, "RawDataset"]:
        parts = self.corpus.split(train, val, test, seed=seed,
                                  stratify_by_group=stratify_by_group)
        return {name: self._like(c) for name, c in parts.items()}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Any]:
        x, meta = self._load_item(idx)
        if self.raw_dtype == "uint16":
            return x, meta
        from ..core.base import normalize_raw_batch
        return normalize_raw_batch(x), _encoder().encode_batch([meta])

    def _load_item(self, idx: int) -> Tuple[Tensor, Dict[str, Any]]:
        """`(C, H, W)` raw codes (uint16, or int16 on old torch) and the metadata dict."""
        s = self.samples[idx]
        ctx = self._context()
        if not isinstance(s.region, FullImage):
            return self._load_region(s, ctx)
        x = s.raw.load(ctx)
        ctx.raw_path = getattr(s.raw, "path", None)
        ctx.decoded_shape = (int(x.shape[-2]), int(x.shape[-1]))
        return x, s.meta.load(ctx)

    def _load_region(self, s: Sample, ctx: LoadContext) -> Tuple[Tensor, Dict[str, Any]]:
        """The raw window of a patch, plus a CropPlan that places it in the image.

        The region is a rectangle of the rendered image (after default crop and orientation),
        planned by the crop planner as `tile_dng` does. The metadata still describes the whole
        image (spatial modules need that) and the window includes the margin they read. Without
        a decode cache a DNG decodes only the tiles under the window.
        """
        from ..core.base import _planes_from_array
        from ..crops.planner import Crop
        from ..crops.render import output_size, plan_one
        from ..metadata.dng_raw import read_raw_windows

        path = getattr(s.raw, "path", None)
        partial = isinstance(s.raw, DngRaw) and ctx.cache is None
        if partial:
            planes, H, W = s.raw.peek()
            x = None
        else:
            x = s.raw.load(ctx)
            planes, H, W = int(x.shape[0]), int(x.shape[-2]), int(x.shape[-1])
        ctx.raw_path = path
        ctx.decoded_shape = (H, W)
        meta = dict(s.meta.load(ctx))
        out_h, out_w = output_size(meta, (H, W), planes, self.pipeline)
        top, left, h, w = s.region.rect(out_h, out_w, s.identifier())
        plan = plan_one(meta, Crop(top, left, h, w), (H, W), planes, pipeline=self.pipeline)
        win = plan.window
        if partial:
            x = _planes_from_array(read_raw_windows(path, [tuple(win)])[0])
        else:
            x = x[..., win.top:win.bottom, win.left:win.right]
        # A window cut short by the raw edge is padded to the size an interior patch gets, so items collate.
        ref = plan_one(meta, Crop(min(max(0, (out_h - h) // 2), max(0, out_h - h)),
                                  min(max(0, (out_w - w) // 2), max(0, out_w - w)), h, w),
                       (H, W), planes, pipeline=self.pipeline).window
        x = _pad_window(x, max(win.height, ref.height), max(win.width, ref.width))
        meta["_crop_plan"] = plan
        return x, meta

    def _context(self) -> LoadContext:
        if self.cache_bytes and self._cache is None:
            self._cache = WorkerCache(self.cache_bytes)
        return LoadContext(
            decode_workers=self.decode_workers,
            desired_keys=self.desired_keys,
            cache_dir=self.cache_dir,
            cache=self._cache,
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.corpus.summary()})"


class PatchDataset(RawDataset):
    """Patches cut from a base dataset's images.

    A patch is a rectangle of the rendered image, so it equals the same crop of the full render
    for every EXIF orientation. `patch_size` is the size of the output patch; for orientations
    that swap height and width the raw window is transposed. An item is `(raw window, Metadata)`,
    and the metadata carries the plan that places the window, so `pipeline(raw, meta)` renders
    the patch.

    Each patch is a `Sample` with a non-full `region`, sharing the base sample's `RawRef`.
    With `cache_bytes > 0` and a shape-grouped sampler, patches of one image are batched
    near each other and the file is decoded once (0 turns the cache off).

    `pipeline` is the pipeline that will render the items (default StandardPipeline). The raw
    window and grid are planned with it, so a stage with a larger
    receptive field gets a larger window. `strategy="grid"` places `patches_per_image` distinct,
    non-overlapping patches on the rendered output size and raises if fewer fit.
    """

    def __init__(self, base: RawDataset, patch_size: Union[int, Tuple[int, int]],
                 *, patches_per_image: int = 8, strategy: str = "random",
                 seed: int = 0, cache_bytes: int = 8 << 30, pipeline=None, **kw) -> None:
        ph, pw = ((patch_size, patch_size) if isinstance(patch_size, int)
                  else patch_size)
        if strategy not in ("random", "grid"):
            raise ValueError(f"unknown patch strategy {strategy!r}")
        samples: List[Sample] = []
        for i, s in enumerate(base.samples):
            size = (_rendered_size(s, base, pipeline) if strategy == "grid" else None)
            if size is not None:
                h, w = size
                cols = w // pw
                fit = (h // ph) * cols
                if patches_per_image > fit:
                    raise ValueError(
                        f"patches_per_image={patches_per_image} but only {fit} "
                        f"{ph}x{pw} grid patches fit in the {h}x{w} rendered output of "
                        f"{s.identifier()}")
            for k in range(patches_per_image):
                if size is None:
                    region: Region = RandomPatch(ph, pw, seed=seed * 100003 + i)
                else:
                    region = Patch((k // cols) * ph, (k % cols) * pw, ph, pw, align=1)
                samples.append(Sample(raw=s.raw, meta=s.meta, region=region,
                                      sid=f"{s.identifier()}#p{k}"))
        corpus = group_samples(samples)
        kw.setdefault("raw_dtype", base.raw_dtype)
        super().__init__(corpus, desired_keys=base.desired_keys,
                         cache_dir=base.cache_dir, cache_bytes=cache_bytes,
                         decode_workers=base.decode_workers, **kw)
        self.pipeline = pipeline


def _pad_window(x: Tensor, height: int, width: int) -> Tensor:
    """Pad a `(C, h, w)` window at the bottom and right to `(C, height, width)`, repeating its last two lines.

    The two lines keep the CFA phase; the plan still holds the true window, so the render is unchanged.
    """
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h >= height and w >= width:
        return x
    out = x.new_zeros((x.shape[0], max(h, height), max(w, width)))
    out[:, :h, :w] = x
    for k in range(w, out.shape[-1]):
        out[:, :h, k] = x[:, :, max(0, w - 2 + (k - w) % 2)]
    for k in range(h, out.shape[-2]):
        out[:, k, :] = out[:, max(0, h - 2 + (k - h) % 2), :]
    return out


def _rendered_size(s: Sample, base: RawDataset, pipeline) -> Optional[Tuple[int, int]]:
    """(height, width) of the rendered output of a sample, or None when its raw size is unknown.

    Planned with `pipeline` from the metadata, so the default crop, trims and orientation count.
    """
    from ..crops.render import output_size

    peeked = s.raw.peek()
    if peeked is None:
        return None
    planes, H, W = peeked
    ctx = LoadContext(decode_workers=base.decode_workers, desired_keys=base.desired_keys,
                      cache_dir=base.cache_dir)
    ctx.raw_path = getattr(s.raw, "path", None)
    ctx.decoded_shape = (int(H), int(W))
    meta = dict(s.meta.load(ctx))
    try:
        return output_size(meta, (int(H), int(W)), int(planes), pipeline)
    except (IndexError, KeyError):
        if not isinstance(s.meta, DictMeta):
            raise
        # Without the crop fields, size the grid on the raw size (swapped for transposing orientations).
        transposed = int(meta.get("orientation", 0) or 0) in (5, 6, 7, 8)
        return (int(W), int(H)) if transposed else (int(H), int(W))


def _scan_cache(kw: Dict[str, Any]) -> Optional[str]:
    """The scan result file inside `cache_dir`, when one is given."""
    d = kw.get("cache_dir")
    return os.path.join(str(d), "scan.json") if d else None


_ENCODER = None


def _encoder():
    global _ENCODER
    if _ENCODER is None:
        from ..metadata.encoder import MetadataEncoder
        _ENCODER = MetadataEncoder()
    return _ENCODER


def _coerce_raw(r: Any):
    if isinstance(r, (str, Path)):
        p = str(r)
        return NpyRaw(p) if p.lower().endswith(".npy") else DngRaw(p)
    if isinstance(r, np.ndarray):
        return ArrayRaw(r)
    if isinstance(r, Tensor):
        return TensorRaw(r)
    return r


def _coerce_meta(m: Any):
    if isinstance(m, (str, Path)):
        return DngMeta(str(m))
    if isinstance(m, dict):
        return DictMeta(m)
    return m
