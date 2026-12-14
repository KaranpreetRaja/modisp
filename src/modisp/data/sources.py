"""Sample sources: where a raw plane comes from and where its metadata comes from.

A sample is a `RawRef` plus a `MetaRef`, chosen independently:

    Sample(DngRaw(p), DngMeta(p))              # the ordinary case
    Sample(NpyRaw("sensor.npy"), DngMeta(p))   # raw from an array, metadata from a DNG
    Sample(DngRaw(a), DngMeta(b))              # metadata from one DNG, pixels from another
    Sample(ArrayRaw(arr), DictMeta(d))         # both already in memory
    Sample(DngRaw(p), MergedMeta(DngMeta(p), {"as_shot_neutral": wb}))

`Region` is independent of both: patch loading is the same `Sample` with a non-full region.
"""

from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple, Union, runtime_checkable

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "ShapeKey",
    "LoadContext",
    "WorkerCache",
    "Region",
    "FullImage",
    "Patch",
    "RandomPatch",
    "RawRef",
    "MetaRef",
    "DngRaw",
    "NpyRaw",
    "ArrayRaw",
    "TensorRaw",
    "DngMeta",
    "DictMeta",
    "MergedMeta",
    "NullMeta",
    "Sample",
]


@dataclass(frozen=True)
class ShapeKey:
    """What must match for two samples to share a batch.

    ``cfa``, ``planes``, ``make``/``model`` and ``transposes`` must all match. Mixed CFAs and plane
    counts need separate forward passes. The same geometry does not imply the same color profile or
    opcode list, so grouping by body keeps metadata uniform. EXIF orientations 5-8 swap H and W, and a
    batch mixing them with others makes ``orientation_flip`` square-pad every result to ``max(H, W)``,
    which also differs from rendering the image alone.
    """

    make: str = ""
    model: str = ""
    height: int = 0
    width: int = 0
    cfa: Tuple[int, ...] = ()
    planes: int = 1
    transposes: bool = False

    def batch_shape(self, n: int) -> Tuple[int, int, int, int]:
        """The `(N, C, H, W)` a batch of `n` of these collates to."""
        return (n, self.planes, self.height, self.width)

    @property
    def output_hw(self) -> Tuple[int, int]:
        """Spatial size after `orientation_flip`."""
        return (self.width, self.height) if self.transposes else (self.height, self.width)

    @property
    def megapixels(self) -> float:
        return (self.height * self.width) / 1e6

    def __str__(self) -> str:
        body = f"{self.make}/{self.model}" if (self.make or self.model) else "?"
        return f"{body} {self.planes}x{self.height}x{self.width} cfa={self.cfa}"


class WorkerCache:
    """Byte-budgeted LRU of decoded planes, private to one worker process.

    For patch workloads: `PatchDataset` emits many samples sharing one `RawRef`, kept adjacent by
    the sampler, so the file is decoded once instead of once per patch. Not thread-safe; each
    worker is single-threaded.
    """

    def __init__(self, max_bytes: int = 8 << 30) -> None:
        self.max_bytes = int(max_bytes)
        self._store: "Dict[str, Tensor]" = {}
        self._order: list[str] = []
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Tensor]:
        t = self._store.get(key)
        if t is None:
            self.misses += 1
            return None
        self.hits += 1
        try:
            self._order.remove(key)
        except ValueError:
            pass
        self._order.append(key)
        return t

    def put(self, key: str, value: Tensor) -> None:
        nbytes = value.element_size() * value.nelement()
        if nbytes > self.max_bytes:      # an oversized item would evict everything
            return
        if key in self._store:
            self._bytes -= self._store[key].element_size() * self._store[key].nelement()
            try:
                self._order.remove(key)
            except ValueError:
                pass
        self._store[key] = value
        self._order.append(key)
        self._bytes += nbytes
        while self._bytes > self.max_bytes and self._order:
            oldest = self._order.pop(0)
            victim = self._store.pop(oldest, None)
            if victim is not None:
                self._bytes -= victim.element_size() * victim.nelement()

    def clear(self) -> None:
        self._store.clear()
        self._order.clear()
        self._bytes = 0


@dataclass
class LoadContext:
    """Per-load state passed to both resolvers.

    Set by the dataset after the raw is read, so `DngMeta` can skip a second decode.
    """

    decode_workers: Optional[int] = None
    desired_keys: Optional[list] = None
    cache_dir: Optional[str] = None
    cache: Optional[WorkerCache] = None
    raw_path: Optional[str] = None
    decoded_shape: Optional[Tuple[int, int]] = None


class Region:
    """A sub-rectangle of an image. `FullImage` is the identity.

    `PatchDataset` applies a region to the rendered image (after default crop and orientation).
    """

    def rect(self, h: int, w: int, sid: str = "") -> Tuple[int, int, int, int]:
        """(top, left, height, width) in an image of size (h, w)."""
        raise NotImplementedError

    def apply(self, x: Tensor, sid: str = "") -> Tensor:
        t, l, h, w = self.rect(int(x.shape[-2]), int(x.shape[-1]), sid)
        return x[..., t:t + h, l:l + w]

    def out_hw(self, h: int, w: int) -> Tuple[int, int]:
        return h, w


@dataclass(frozen=True)
class FullImage(Region):
    def rect(self, h: int, w: int, sid: str = "") -> Tuple[int, int, int, int]:
        return 0, 0, h, w

    def apply(self, x: Tensor, sid: str = "") -> Tensor:
        return x


@dataclass(frozen=True)
class Patch(Region):
    """Fixed crop in image coordinates.

    Offsets are snapped down to multiples of `align` (even by default); `align=1` keeps them as
    given. Any offset renders correctly, so this only affects which pixels you get.
    """

    top: int
    left: int
    height: int
    width: int
    align: int = 2

    def rect(self, h: int, w: int, sid: str = "") -> Tuple[int, int, int, int]:
        a = max(1, self.align)
        ph, pw = min(self.height, h), min(self.width, w)
        return (min((self.top // a) * a, h - ph), min((self.left // a) * a, w - pw), ph, pw)

    def out_hw(self, h: int, w: int) -> Tuple[int, int]:
        return min(self.height, h), min(self.width, w)


@dataclass(frozen=True)
class RandomPatch(Region):
    """Random crop, deterministic per (seed, sample id)."""

    height: int
    width: int
    seed: int = 0
    align: int = 2

    def rect(self, h: int, w: int, sid: str = "") -> Tuple[int, int, int, int]:
        ph, pw = min(self.height, h), min(self.width, w)
        rng = np.random.default_rng(zlib.crc32(f"{self.seed}:{sid}".encode()))
        a = max(1, self.align)
        top = int(rng.integers(0, max(1, h - ph + 1))) // a * a
        left = int(rng.integers(0, max(1, w - pw + 1))) // a * a
        return top, left, ph, pw

    def out_hw(self, h: int, w: int) -> Tuple[int, int]:
        return min(self.height, h), min(self.width, w)


@runtime_checkable
class RawRef(Protocol):
    """Resolves to an unnormalized `(C, H, W)` tensor."""

    def load(self, ctx: LoadContext) -> Tensor: ...
    def peek(self) -> Optional[Tuple[int, int, int]]: ...   # (planes, H, W)
    def cache_key(self) -> str: ...
    @property
    def path(self) -> Optional[str]: ...


@runtime_checkable
class MetaRef(Protocol):
    """Resolves to a plain metadata dict (encoding happens later, in the worker)."""

    def load(self, ctx: LoadContext) -> Dict[str, Any]: ...
    def peek_identity(self) -> Tuple[str, str]: ...          # (make, model)
    @property
    def path(self) -> Optional[str]: ...


@dataclass(frozen=True)
class DngRaw:
    """Raw planes decoded from a DNG.

    Keeps uint16 as int16 instead of promoting to float32, which halves the transfer to the device.
    """

    dng_path: str

    @property
    def path(self) -> Optional[str]:
        return self.dng_path

    def load(self, ctx: LoadContext) -> Tensor:
        from ..core.base import _load_raw_planes

        if ctx.cache is not None:
            hit = ctx.cache.get(self.cache_key())
            if hit is not None:
                return hit
        x = _load_raw_planes(self.dng_path, decode_workers=ctx.decode_workers)
        if ctx.cache is not None:
            ctx.cache.put(self.cache_key(), x)
        return x

    def peek(self) -> Optional[Tuple[int, int, int]]:
        from .scan import peek_raw_shape
        try:
            return peek_raw_shape(self.dng_path)
        except Exception:
            return None

    def cache_key(self) -> str:
        return f"dng:{self.dng_path}"


@dataclass(frozen=True)
class NpyRaw:
    """Raw planes from a `.npy` file.

    `mmap=True` keeps a large array off the heap until sliced (patch datasets touch a small window).
    """

    npy_path: str
    mmap: bool = True

    @property
    def path(self) -> Optional[str]:
        return self.npy_path

    def load(self, ctx: LoadContext) -> Tensor:
        if ctx.cache is not None:
            hit = ctx.cache.get(self.cache_key())
            if hit is not None:
                return hit
        arr = np.load(self.npy_path, mmap_mode="r" if self.mmap else None)
        x = _array_to_planes(np.asarray(arr))
        if ctx.cache is not None:
            ctx.cache.put(self.cache_key(), x)
        return x

    def peek(self) -> Optional[Tuple[int, int, int]]:
        try:                                  # header only
            with open(self.npy_path, "rb") as fh:
                version = np.lib.format.read_magic(fh)
                if version[0] == 1:
                    shape, _, _ = np.lib.format.read_array_header_1_0(fh)
                else:
                    shape, _, _ = np.lib.format.read_array_header_2_0(fh)
        except Exception:
            return None
        return _shape_to_planes_hw(shape)

    def cache_key(self) -> str:
        return f"npy:{self.npy_path}"


@dataclass(frozen=True)
class ArrayRaw:
    """Raw planes from an in-memory numpy array."""

    array: np.ndarray
    key: str = ""

    @property
    def path(self) -> Optional[str]:
        return None

    def load(self, ctx: LoadContext) -> Tensor:
        return _array_to_planes(self.array)

    def peek(self) -> Optional[Tuple[int, int, int]]:
        return _shape_to_planes_hw(self.array.shape)

    def cache_key(self) -> str:
        return self.key or f"arr:{id(self.array)}"


@dataclass(frozen=True)
class TensorRaw:
    """Raw planes from an in-memory tensor, taken as-is."""

    tensor: Tensor
    key: str = ""

    @property
    def path(self) -> Optional[str]:
        return None

    def load(self, ctx: LoadContext) -> Tensor:
        t = self.tensor
        return t.unsqueeze(0) if t.dim() == 2 else t

    def peek(self) -> Optional[Tuple[int, int, int]]:
        return _shape_to_planes_hw(tuple(self.tensor.shape))

    def cache_key(self) -> str:
        return self.key or f"ten:{id(self.tensor)}"


def _array_to_planes(arr: np.ndarray) -> Tensor:
    """`(H,W)` or `(H,W,C)` numpy -> `(C,H,W)` tensor, dtype preserved.

    Same dtype as `_load_raw_planes`, so DNG and array planes can be stacked (int16 on old torch).
    """
    arr = np.ascontiguousarray(arr)
    if arr.dtype == np.uint16:
        try:
            t = torch.from_numpy(arr)
        except TypeError:                  # torch without uint16 support
            t = torch.from_numpy(arr.view(np.int16))
        return t.unsqueeze(0) if t.dim() == 2 else t.permute(2, 0, 1).contiguous()
    t = torch.from_numpy(arr)
    if t.dim() == 2:
        return t.unsqueeze(0)
    if t.dim() == 3:
        return t.permute(2, 0, 1).contiguous()
    raise ValueError(f"raw array must be (H,W) or (H,W,C), got {tuple(arr.shape)}")


def _shape_to_planes_hw(shape) -> Optional[Tuple[int, int, int]]:
    if len(shape) == 2:
        return (1, int(shape[0]), int(shape[1]))
    if len(shape) == 3:
        # (H,W,C) for arrays vs (C,H,W) for tensors: disambiguate on the small axis.
        if shape[2] <= 4:
            return (int(shape[2]), int(shape[0]), int(shape[1]))
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    return None


@dataclass(frozen=True)
class DngMeta:
    """Metadata extracted from a DNG."""

    dng_path: str
    keys: Optional[Tuple[str, ...]] = None

    @property
    def path(self) -> Optional[str]:
        return self.dng_path

    def load(self, ctx: LoadContext) -> Dict[str, Any]:
        from ..metadata.extractor import MetadataExtractor

        extractor = MetadataExtractor(cache_dir=ctx.cache_dir)
        # known_shape is only valid if the decoded pixels came from this file.
        known = ctx.decoded_shape if (ctx.raw_path == self.dng_path) else None
        desired = list(self.keys) if self.keys else ctx.desired_keys
        return extractor.extract_from_file(
            self.dng_path, desired_keys=desired, known_shape=known
        )

    def peek_identity(self) -> Tuple[str, str]:
        return read_camera_identity(self.dng_path)


@dataclass(frozen=True)
class DictMeta:
    """Metadata supplied directly by the caller."""

    metadata: Dict[str, Any]

    @property
    def path(self) -> Optional[str]:
        return None

    def load(self, ctx: LoadContext) -> Dict[str, Any]:
        return dict(self.metadata)

    def peek_identity(self) -> Tuple[str, str]:
        return (str(self.metadata.get("camera_make", "")),
                str(self.metadata.get("camera_model", "")))


@dataclass(frozen=True)
class MergedMeta:
    """A base `MetaRef` with some fields overridden (for example a different white balance or
    color matrix).
    """

    base: Any
    overrides: Dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> Optional[str]:
        return getattr(self.base, "path", None)

    def load(self, ctx: LoadContext) -> Dict[str, Any]:
        merged = self.base.load(ctx)
        merged.update(self.overrides)
        return merged

    def peek_identity(self) -> Tuple[str, str]:
        return self.base.peek_identity()


@dataclass(frozen=True)
class NullMeta:
    """No metadata; only for pipelines that need none."""

    @property
    def path(self) -> Optional[str]:
        return None

    def load(self, ctx: LoadContext) -> Dict[str, Any]:
        return {}

    def peek_identity(self) -> Tuple[str, str]:
        return ("", "")


_IDENTITY_CACHE: Dict[str, Tuple[str, str, int]] = {}

#: EXIF orientations that swap height and width.
TRANSPOSING_ORIENTATIONS = frozenset({5, 6, 7, 8})


def read_identity(dng_path: str) -> Tuple[str, str, int]:
    """`(make, model, orientation)` for a DNG, read directly from the EXIF tags.

    Read straight from the EXIF tags: a full extraction per file would be too slow for a scan.

    Missing or malformed tags become ``("", "", 0)``, which grouping treats as its own bucket. A file that
    cannot be read raises.
    """
    from ..runtime import optimize_runtime
    use_cache = optimize_runtime()
    hit = _IDENTITY_CACHE.get(dng_path) if use_cache else None
    if hit is not None:
        return hit
    make = model = ""
    orientation = 0
    from ..metadata.dng import DNGFile

    tags = DNGFile(dng_path).tags
    for key, target in (("Image Make", "make"),
                        ("Image Model", "model"),
                        ("Image Orientation", "orientation")):
        tag = tags.get(key)
        if tag is None:
            continue
        val = getattr(tag, "values", tag)
        if isinstance(val, (list, tuple)):
            val = val[0] if val else ""
        if target == "orientation":
            try:
                orientation = int(val)
            except (TypeError, ValueError):
                orientation = 0
        elif target == "make":
            make = str(val).strip()
        else:
            model = str(val).strip()
    if use_cache:
        _IDENTITY_CACHE[dng_path] = (make, model, orientation)
    return make, model, orientation


def read_camera_identity(dng_path: str) -> Tuple[str, str]:
    """`(make, model)` only."""
    make, model, _ = read_identity(dng_path)
    return make, model


@dataclass(frozen=True)
class Sample:
    """One unit of work: pixels, metadata, and optionally a sub-rectangle."""

    raw: Any
    meta: Any
    region: Region = FullImage()
    target: Optional[Any] = None
    sid: str = ""

    def identifier(self) -> str:
        if self.sid:
            return self.sid
        p = getattr(self.raw, "path", None) or getattr(self.meta, "path", None)
        return os.path.basename(p) if p else self.raw.cache_key()

    @classmethod
    def from_dng(cls, dng_path: Union[str, Path], **kw) -> "Sample":
        p = str(dng_path)
        return cls(raw=DngRaw(p), meta=DngMeta(p), **kw)
