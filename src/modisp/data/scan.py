"""Corpus scanning and shape grouping.

The scan runs once up front and assigns each file a `ShapeKey`: which samples may share a batch.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..runtime import bind_context
from .sources import (
    TRANSPOSING_ORIENTATIONS,
    DngMeta,
    DngRaw,
    Sample,
    ShapeKey,
    read_identity,
)

__all__ = [
    "peek_raw_shape",
    "peek_cfa_pattern",
    "group_key_for_path",
    "ShapeGroup",
    "Corpus",
    "scan_directory",
    "find_dngs",
]

_TAG_ACTIVE_AREA = 50829
_TAG_CFA_PATTERN = 33422


def peek_raw_shape(path: str) -> Tuple[int, int, int]:
    """`(planes, H, W)` of the visible raw, from TIFF headers only.

    Matches `read_raw_visible` (same raw-page selection and ActiveArea crop) without decoding
    tiles; uses the same `dng_raw` page/area helpers.
    """
    import tifffile

    from ..metadata.dng_raw import _active_area, _select_raw_page

    with tifffile.TiffFile(path) as tif:
        page = _select_raw_page(tif)
        if page is None:
            raise ValueError(f"no CFA/LinearRaw page in {path}")
        shape = tuple(int(s) for s in page.shape)
        area = _active_area(page)

    if len(shape) == 2:
        planes, h, w = 1, shape[0], shape[1]
    elif len(shape) == 3:
        planes, h, w = shape[2], shape[0], shape[1]
    else:
        raise ValueError(f"unexpected raw page shape {shape} in {path}")

    if area is not None:
        t, l, b, r = area
        if 0 <= t < b <= h and 0 <= l < r <= w:
            h, w = b - t, r - l
    return planes, h, w


def peek_cfa_pattern(path: str) -> Tuple[int, ...]:
    """CFA pattern from headers, or `()` when absent (LinearRaw, non-CFA)."""
    import tifffile

    from ..metadata.dng_raw import _select_raw_page

    try:
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                return ()
            tag = page.tags.get(_TAG_CFA_PATTERN)
            if tag is None:
                return ()
            v = tag.value
            if isinstance(v, (bytes, bytearray)):
                return tuple(int(b) for b in v)
            if isinstance(v, (list, tuple)):
                return tuple(int(x) for x in v)
            return (int(v),)
    except Exception:
        return ()


def group_key_for_path(path: str, *, read_identity_tags: bool = True) -> ShapeKey:
    """Full grouping key for a DNG, headers only.

    Includes the EXIF-orientation transpose flag: a batch mixing transposing and
    non-transposing images makes `orientation_flip` square-pad every result to cover both
    output geometries.
    """
    planes, h, w = peek_raw_shape(path)
    cfa = peek_cfa_pattern(path)
    if read_identity_tags:
        make, model, orient = read_identity(path)
    else:
        make, model, orient = "", "", 0
    return ShapeKey(make=make, model=model, height=h, width=w,
                    cfa=cfa, planes=planes,
                    transposes=orient in TRANSPOSING_ORIENTATIONS)


@dataclass
class ShapeGroup:
    """Samples that may legally share a batch."""

    key: ShapeKey
    indices: List[int] = field(default_factory=list)

    @property
    def n_images(self) -> int:
        return len(self.indices)

    def n_batches(self, batch_size: int) -> int:
        if batch_size <= 0:
            return 0
        return (self.n_images + batch_size - 1) // batch_size

    def batch_shape(self, batch_size: int) -> Tuple[int, int, int, int]:
        return self.key.batch_shape(min(batch_size, self.n_images))

    def __repr__(self) -> str:
        return f"ShapeGroup({self.key}, n={self.n_images})"


@dataclass
class Corpus:
    """A scanned set of samples plus their grouping."""

    samples: List[Sample]
    groups: List[ShapeGroup]
    failed: List[Tuple[str, str]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def group_of(self) -> Dict[int, int]:
        """sample index -> position in `self.groups`."""
        out: Dict[int, int] = {}
        for gi, g in enumerate(self.groups):
            for i in g.indices:
                out[i] = gi
        return out

    def order_groups(self, how: str = "size_desc", seed: int = 0) -> List[ShapeGroup]:
        """Visit order for the groups.

        ``size_desc`` (default) puts the largest groups first.
        """
        if how == "size_desc":
            return sorted(self.groups, key=lambda g: (-g.n_images, str(g.key)))
        if how == "key":
            return sorted(self.groups, key=lambda g: str(g.key))
        if how == "shuffle":
            import random
            gs = list(self.groups)
            random.Random(seed).shuffle(gs)
            return gs
        raise ValueError(f"unknown group order: {how!r}")

    def split(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        *,
        seed: int = 0,
        stratify_by_group: bool = True,
    ) -> Dict[str, "Corpus"]:
        """Split into train/val/test.

        Stratified within each shape group by default so every split keeps the same shape mix;
        a global split could give whole cameras to one split.
        """
        import random

        total = train + val + test
        if total <= 0:
            raise ValueError("split fractions must sum to > 0")
        train, val, test = train / total, val / total, test / total

        buckets: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        rng = random.Random(seed)
        streams = self.groups if stratify_by_group else [
            ShapeGroup(ShapeKey(), list(range(len(self.samples))))
        ]
        for g in streams:
            idx = list(g.indices)
            rng.shuffle(idx)
            n = len(idx)
            n_tr = int(round(n * train))
            n_va = int(round(n * val))
            n_tr = min(n_tr, n)
            n_va = min(n_va, n - n_tr)
            buckets["train"].extend(idx[:n_tr])
            buckets["val"].extend(idx[n_tr:n_tr + n_va])
            buckets["test"].extend(idx[n_tr + n_va:])

        out: Dict[str, Corpus] = {}
        for name, idxs in buckets.items():
            idxs = sorted(idxs)
            remap = {old: new for new, old in enumerate(idxs)}
            samples = [self.samples[i] for i in idxs]
            groups: List[ShapeGroup] = []
            for g in self.groups:
                kept = [remap[i] for i in g.indices if i in remap]
                if kept:
                    groups.append(ShapeGroup(g.key, kept))
            out[name] = Corpus(samples=samples, groups=groups)
        return out

    def summary(self) -> str:
        sizes = sorted((g.n_images for g in self.groups), reverse=True)
        return (f"{len(self.samples)} samples, {len(self.groups)} groups, "
                f"sizes {sizes[:12]}{'...' if len(sizes) > 12 else ''}"
                + (f", {len(self.failed)} unreadable" if self.failed else ""))


def find_dngs(root: str | Path, *, recursive: bool = True,
              patterns: Sequence[str] = ("*.dng", "*.DNG")) -> List[str]:
    """DNG paths under `root`, de-duplicated and sorted.

    Handles flat and `<scene>/<scene>.dng` layouts; `recursive=True` walks any depth.
    """
    rp = Path(root)
    if not rp.exists():
        return []
    found: List[Path] = []
    for pat in patterns:
        found.extend(rp.rglob(pat) if recursive else rp.glob(pat))
        if not recursive:
            found.extend(rp.glob(os.path.join("*", pat)))
    seen: Dict[str, Path] = {}
    for f in found:
        # Case-insensitive filesystems match a file under both *.dng and *.DNG.
        seen.setdefault(str(f.resolve()), f)
    return sorted(seen)


def scan_directory(
    root: str | Path,
    *,
    recursive: bool = True,
    patterns: Sequence[str] = ("*.dng", "*.DNG"),
    num_workers: Optional[int] = None,
    cache_path: Optional[str] = None,
    limit: Optional[int] = None,
    read_identity: bool = True,
) -> Corpus:
    """Scan a directory of DNGs into a grouped `Corpus`.

    Header reads release the GIL, so they run in threads (metadata extraction is GIL-bound and
    slower threaded). Results are cached in `cache_path` by path and mtime.
    """
    paths = find_dngs(root, recursive=recursive, patterns=patterns)
    if limit:
        paths = paths[:limit]
    return scan_paths(paths, num_workers=num_workers, cache_path=cache_path,
                      read_identity=read_identity)


def scan_paths(
    paths: Sequence[str],
    *,
    num_workers: Optional[int] = None,
    cache_path: Optional[str] = None,
    read_identity: bool = True,
) -> Corpus:
    """Group an explicit list of DNG paths."""
    cache: Dict[str, Any] = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.loads(Path(cache_path).read_text())
        except Exception:
            cache = {}

    def cached_key(p: str) -> Optional[ShapeKey]:
        ent = cache.get(p)
        if not ent:
            return None
        try:
            if int(ent.get("mtime", -1)) != int(os.path.getmtime(p)):
                return None
            return ShapeKey(make=ent["make"], model=ent["model"],
                            height=ent["h"], width=ent["w"],
                            cfa=tuple(ent["cfa"]), planes=ent["planes"],
                            transposes=bool(ent["transposes"]))
        except Exception:
            return None

    todo = [p for p in paths if cached_key(p) is None]
    workers = num_workers or min(32, max(1, (os.cpu_count() or 8)))
    fresh: Dict[str, Any] = {}
    failed: List[Tuple[str, str]] = []

    def one(p: str):
        try:
            return p, group_key_for_path(p, read_identity_tags=read_identity), None
        except Exception as e:
            return p, None, f"{type(e).__name__}: {e}"

    if todo:
        with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            for p, key, err in ex.map(bind_context(one), todo):
                if err is not None:
                    failed.append((p, err))
                    continue
                fresh[p] = key
                cache[p] = {
                    "mtime": int(os.path.getmtime(p)),
                    "make": key.make, "model": key.model,
                    "h": key.height, "w": key.width,
                    "cfa": list(key.cfa), "planes": key.planes,
                    "transposes": bool(key.transposes),
                }

    if cache_path and todo:
        try:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps(cache))
        except Exception:
            pass

    samples: List[Sample] = []
    by_key: Dict[ShapeKey, List[int]] = {}
    failed_paths = {p for p, _ in failed}
    for p in paths:
        if p in failed_paths:
            continue
        key = fresh.get(p) or cached_key(p)
        if key is None:
            continue
        idx = len(samples)
        samples.append(Sample(raw=DngRaw(p), meta=DngMeta(p)))
        by_key.setdefault(key, []).append(idx)

    groups = [ShapeGroup(k, v) for k, v in by_key.items()]
    groups.sort(key=lambda g: (-g.n_images, str(g.key)))
    return Corpus(samples=samples, groups=groups, failed=failed)


def group_samples(samples: Sequence[Sample],
                  *, num_workers: Optional[int] = None) -> Corpus:
    """Group arbitrary `Sample`s (not necessarily DNG-backed).

    Uses `RawRef.peek()` for shape and `MetaRef.peek_identity()` for camera identity, so `.npy`
    and in-memory sources group with DNGs.
    """
    def one(i_s):
        i, s = i_s
        try:
            peeked = s.raw.peek()
            if peeked is None:
                return i, None
            planes, h, w = peeked
            if not isinstance(s.region, type(s.region)) or s.region.__class__.__name__ != "FullImage":
                h, w = s.region.out_hw(h, w)
            make, model = s.meta.peek_identity()
            cfa = ()
            transposes = False
            p = getattr(s.raw, "path", None)
            if p and str(p).lower().endswith(".dng"):
                cfa = peek_cfa_pattern(p)
                _, _, orient = read_identity(p)
                transposes = orient in TRANSPOSING_ORIENTATIONS
            return i, ShapeKey(make=make, model=model, height=h, width=w,
                               cfa=cfa, planes=planes, transposes=transposes)
        except Exception:
            return i, None

    workers = num_workers or min(32, max(1, (os.cpu_count() or 8)))
    by_key: Dict[ShapeKey, List[int]] = {}
    unknown: List[int] = []
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(samples)))) as ex:
        for i, key in ex.map(bind_context(one), list(enumerate(samples))):
            if key is None:
                unknown.append(i)
            else:
                by_key.setdefault(key, []).append(i)

    groups = [ShapeGroup(k, sorted(v)) for k, v in by_key.items()]
    if unknown:
        # Unpeekable samples get their own group so a mixed shape never reaches collate.
        groups.append(ShapeGroup(ShapeKey(make="?", model="?"), sorted(unknown)))
    groups.sort(key=lambda g: (-g.n_images, str(g.key)))
    return Corpus(samples=list(samples), groups=groups)
