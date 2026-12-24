"""
``Metadata``: the metadata of a batch of images, as the pipeline reads it.

    meta = modisp.read_metadata("img.dng")          # or Metadata.from_dict(d), Metadata.stack([m1, m2])
    meta["my_field"] = value                         # free-form fields need no schema
    warm = meta.replace(as_shot_neutral=[0.5, 1, 0.6])   # derived fields recomputed (exactly)
    fit = meta.learnable("as_shot_neutral")          # LearnableMetadata (nn.Module); meta is unchanged
    fitted = fit.freeze()                            # a plain Metadata with the learned values

Each value is batched: a tensor (N, ...), a list of N per-image values, or a ragged
{'values', 'lengths'} pair. ``meta[key] = value`` takes a value for every image (a tensor with a leading
N, or a list of N values) or one value for all images. Setting a source field recomputes the fields
derived from it and drops the stage caches that read them.

A forward pass works on a per-call view, so stages never change the caller's metadata (only stage
caches are kept).
"""

import threading
from contextlib import contextmanager
from typing import Dict, FrozenSet, List, Any, Optional, Union
import numpy as np
import torch
import torch.nn as nn
from .schema import MetadataSchema

_UNSET = object()
_TRACK = threading.local()


@contextmanager
def tracking_cache_deps(fields: Optional[FrozenSet[str]]):
    """Record ``fields`` as what every cache added (``Metadata.add``) in this block depends on.

    ``None`` means unknown (the cache is dropped whenever any field changes). Used around each stage's
    ``preprocess_metadata``; per thread, so stages may preprocess concurrently.
    """
    prev = getattr(_TRACK, 'fields', _UNSET)
    _TRACK.fields = fields
    try:
        yield
    finally:
        _TRACK.fields = prev


def stage_metadata_fields(module) -> Optional[FrozenSet[str]]:
    """The metadata fields a stage declares it reads, or None if it declares none."""
    req = getattr(module, 'required_metadata', None)
    opt = getattr(module, 'optional_metadata', None)
    if req is None and opt is None:
        return None
    return frozenset(list(req or ()) + list(opt or ()))


def _any_requires_grad(value) -> bool:
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if isinstance(value, dict):
        return any(_any_requires_grad(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_any_requires_grad(v) for v in value)
    return False


def _host_float_array(v) -> Optional[np.ndarray]:
    """A host tag value (Fractions, lists, arrays, tensors) as a flat float64 array."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().to(torch.float64).numpy().reshape(-1)
    return np.array([float(x) for x in np.asarray(v, dtype=object).reshape(-1)], dtype=np.float64)


class Metadata:
    """Metadata of a batch of images: batched tensors and the per-image source values they were encoded
    from. A ``LearnableMetadata`` owns one whose fields read its parameters (``fit.metadata``)."""

    def __init__(
        self,
        tensor_dict: Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor], List[Any]]],
        schema: Optional[MetadataSchema] = None,
        uniform: Optional[Dict[str, bool]] = None,  # per key: True if all images share the value
    ):
        self.tensors = tensor_dict
        self.schema = schema
        self._uniform: Dict[str, bool] = uniform if uniform is not None else {}
        self._device = self._infer_device()
        self._batch_size = self._infer_batch_size()
        # memoized per_image results, invalidated per key by add()
        self._list_cache: Dict[str, List[Any]] = {}
        # Per-image host dicts the tensors were encoded from (exact source values), or None.
        self._sources: Optional[List[Dict[str, Any]]] = None
        self._owns_sources = False
        self._params: Optional[nn.ParameterDict] = None     # a LearnableMetadata's parameters
        self._shared: set = set()                           # learnable fields shared by the batch
        self._unbatched: set = set()                        # add(shared=True) values: no batch dimension
        self._cache_deps: Dict[str, Optional[FrozenSet[str]]] = {}   # stage cache -> fields it read
        self._base: Optional['Metadata'] = None             # _resolve(): the object it was made from
        self._resolved = False
        self._changed: FrozenSet[str] = frozenset()         # _resolve(): fields that may change per call
        self._live_grad = False                             # _resolve(): a learnable field requires grad
        self._grad_set: set = set()                         # fields of a resolved view set to a tensor requiring grad

    def get(self, key: str, default: Any = None) -> Any:
        """The current value of ``key`` (as ``meta[key]``), or ``default`` when the key is absent."""
        if key not in self.tensors:
            return default
        return self[key]

    def per_image(self, key: str) -> List[Any]:
        """Value of ``key`` as a list with one entry per image (ragged rows trimmed to their length).
        Raises KeyError when the key is absent.

        Memoized per key; a shallow copy is returned, so callers may replace elements.
        """
        if not self._resolved and (self._params or self.requires_grad):
            return self._resolve().per_image(key)
        cached = self._list_cache.get(key)
        if cached is not None:
            return list(cached)

        if key not in self.tensors:
            raise KeyError(f"Metadata key '{key}' not found in batch.")
        value = self.tensors[key]
        if value is None:
            result = [None] * self._batch_size
        elif isinstance(value, list):
            result = value
        elif isinstance(value, dict):
            values = value['values']
            lengths = value['lengths']
            lengths_list = lengths.tolist()  # one device sync instead of N .item()
            result = [values[i, :lengths_list[i]] for i in range(self._batch_size)]
        else:
            result = [value[i] for i in range(self._batch_size)]

        self._list_cache[key] = result
        return list(result)

    def to(self, device: Union[str, torch.device]) -> 'Metadata':
        """A copy with all tensors on ``device``.

        Learnable parameters are moved in place, as ``nn.Module.to`` does, so an optimizer built on
        them keeps working. On MPS (no float64) float64
        parameters become float32.
        """
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if self._params:
            for p in self._params.values():
                dt = torch.float32 if device.type == 'mps' and p.dtype == torch.float64 else p.dtype
                if p.device != device or p.dtype != dt:
                    p.data = p.data.to(device=device, dtype=dt)
                    if p.grad is not None:
                        p.grad = p.grad.to(device=device, dtype=dt)

        moved = self._coalesced_move(device)

        new_tensors = {}
        for key, value in self.tensors.items():
            if isinstance(value, dict):
                new_tensors[key] = {
                    k: (moved[id(v)] if id(v) in moved else self._to_device(v, device))
                    for k, v in value.items()
                }
            elif isinstance(value, torch.Tensor):
                new_tensors[key] = moved[id(value)] if id(value) in moved else self._to_device(value, device)
            elif isinstance(value, (list, tuple)):
                new_tensors[key] = self._to_device_nested(value, device)
            else:
                new_tensors[key] = value

        new_batch = Metadata(new_tensors, self.schema, uniform=dict(self._uniform))
        self._copy_state(new_batch)
        return new_batch

    @classmethod
    def _to_device_nested(cls, v: Any, device: torch.device) -> Any:
        """``v`` with every tensor inside lists, tuples and dicts moved to ``device``."""
        if isinstance(v, torch.Tensor):
            return cls._to_device(v, device)
        if isinstance(v, list):
            return [cls._to_device_nested(x, device) for x in v]
        if isinstance(v, tuple):
            return tuple(cls._to_device_nested(x, device) for x in v)
        if isinstance(v, dict):
            return {k: cls._to_device_nested(x, device) for k, x in v.items()}
        return v

    @staticmethod
    def _to_device(v: Any, device: torch.device) -> Any:
        """``v`` on ``device``; float64 is cast to float32 on the host first for MPS (it has no float64)."""
        if not isinstance(v, torch.Tensor):
            return v
        if device.type == 'mps' and v.dtype == torch.float64:
            v = v.to(torch.float32)
        return v.to(device)

    def _coalesced_move(self, device: torch.device) -> Dict[int, torch.Tensor]:
        """Pack CPU tensors per dtype, transfer each pack once, return {id(tensor): moved}.

        Empty for non-CUDA targets, tensors that require grad, or fewer than 4 tensors; the caller
        then copies tensor by tensor.
        """
        if device.type != 'cuda':
            return {}

        by_dtype: Dict[torch.dtype, List[torch.Tensor]] = {}
        for value in self.tensors.values():
            candidates = (value.values() if isinstance(value, dict)
                          else (value,) if isinstance(value, torch.Tensor) else ())
            for tensor in candidates:
                if (not isinstance(tensor, torch.Tensor)
                        or tensor.device.type != 'cpu'
                        or tensor.requires_grad
                        or tensor.numel() == 0):
                    continue
                by_dtype.setdefault(tensor.dtype, []).append(tensor)

        if sum(len(group) for group in by_dtype.values()) < 4:
            return {}  # too few for packing to pay

        moved: Dict[int, torch.Tensor] = {}
        for dtype, group in by_dtype.items():
            flat = torch.cat([t.reshape(-1) for t in group])
            if flat.device.type == 'cpu' and not torch.compiler.is_compiling() and not flat.is_pinned():
                flat = flat.pin_memory()
            flat = flat.to(device, non_blocking=True)
            offset = 0
            for tensor in group:
                n = tensor.numel()
                moved[id(tensor)] = flat[offset:offset + n].view(tensor.shape)
                offset += n
        return moved

    def is_uniform(self, key: str) -> bool:
        """Whether the key's value is identical for all images."""
        return self._uniform.get(key, False)

    def add(self, key: str, value: Any, uniform: bool = False, shared: bool = False) -> None:
        """Add a derived value in place. Unregistered keys starting with '_' are stage caches (e.g.
        '_lin_black_mask').

        ``uniform``: whether the value is the same for every image.
        ``shared``: one value for the whole batch, with no batch dimension (``select`` leaves it as it is).
        """
        self.tensors[key] = value
        if shared:
            self._unbatched.add(key)
        else:
            self._unbatched.discard(key)
        self._uniform[key] = uniform
        self._list_cache.pop(key, None)
        fields = getattr(_TRACK, 'fields', _UNSET)
        if fields is not _UNSET:
            self._cache_deps[key] = fields

    def keys(self, derived: bool = False) -> List[str]:
        """Field names: DNG tags, user controls (``exposure``, ``scene_gain``, ...) and free-form fields.

        ``derived=True`` adds the derived fields (``camera_to_xyz_matrix``, ``camera_neutral``,
        ``total_exposure_ev``, ...). Private fields and stage caches (names starting with ``_``) are never
        listed; ``meta[name]`` reads them all.
        """
        from .fields import field_kind, field_order
        shown = ('tag', 'control', 'user', 'derived') if derived else ('tag', 'control', 'user')
        order = field_order()
        # registry order (tags, controls, then derived), free-form fields after
        return sorted((k for k in self.tensors if field_kind(k) in shown), key=lambda k: order.get(k, len(order)))
    
    def __contains__(self, key: str) -> bool:
        return key in self.tensors
    
    def __getitem__(self, key: str) -> Any:
        """The current value of ``key``: learnable fields and the fields derived from them included."""
        if not self._resolved and (self._params or self.requires_grad):
            return self._resolve()[key]
        if key not in self.tensors:
            raise KeyError(f"Metadata key '{key}' not found in batch.")
        return self.tensors[key]
    
    def _infer_device(self) -> torch.device:
        for value in self.tensors.values():
            if isinstance(value, dict):
                for v in value.values():
                    if isinstance(v, torch.Tensor):
                        return v.device
            
            elif isinstance(value, torch.Tensor):
                return value.device
        
        return torch.device('cpu')

    def _infer_batch_size(self) -> int:
        for value in self.tensors.values():
            if isinstance(value, dict):
                for v in value.values():
                    if (isinstance(v, torch.Tensor)):
                        return v.shape[0]
                    
            elif isinstance(value, torch.Tensor):
                return value.shape[0]
            
            elif isinstance(value, list):
                return len(value)
        
        return 0
    
    def _get_batch_size_from_idx(self, idx: Union[int, torch.Tensor, slice]) -> int:
        if isinstance(idx, int):
            return 1
        elif isinstance(idx, torch.Tensor):
            return idx.shape[0]
        elif isinstance(idx, slice):
            return len(range(*idx.indices(self._batch_size)))
        
        return self._batch_size
    
    @property
    def batch_size(self) -> int:
        return self._batch_size
    
    @property
    def device(self) -> torch.device:
        return self._device
    

    @classmethod
    def from_dict(cls, metadata: Union[Dict[str, Any], List[Dict[str, Any]]],
                  device: Optional[Union[str, torch.device]] = None) -> 'Metadata':
        """Metadata from one metadata dict (one image) or a list of them (one per image)."""
        from .encoder import MetadataEncoder
        dicts = [metadata] if isinstance(metadata, dict) else list(metadata)
        return MetadataEncoder().encode_batch(dicts, device=torch.device(device) if device else None)

    @classmethod
    def stack(cls, metas: List['Metadata']) -> 'Metadata':
        """One Metadata holding the images of ``metas`` in order.

        Stage caches are not carried over, except the crop plans of metadata that has them (from a PatchDataset or tiles): they are kept when
        every input has them, and mixing inputs with and without plans raises a ValueError.
        """
        metas = list(metas)
        if not metas:
            raise ValueError("Metadata.stack needs at least one Metadata")
        if any(m._params for m in metas):
            raise ValueError("Metadata.stack: stack plain Metadata (LearnableMetadata.freeze() gives one), "
                             "then call learnable() on the stacked result")
        keys = [k for k in metas[0].tensors if not _is_cache(k) and all(k in m.tensors for m in metas)]
        out: Dict[str, Any] = {}
        for k in keys:
            out[k] = cls._stack_values([m.tensors[k] for m in metas], [m.batch_size for m in metas])
        from .encoder import MetadataEncoder
        uniform = {k: MetadataEncoder._check_key_uniform(v) for k, v in out.items()}
        plans = [m.tensors.get('_crop_plans') for m in metas]
        if any(p is not None for p in plans):
            if any(p is None for p in plans):
                raise ValueError("Metadata.stack: some inputs carry crop plans and some do not; "
                                 "stack crops with crops and full images with full images")
            out['_crop_plans'] = [cp for p in plans for cp in p]
        new = cls(out, metas[0].schema, uniform=uniform)
        if all(m._sources is not None for m in metas):
            new._sources = [d for m in metas for d in m._sources]
        return new

    @staticmethod
    def _stack_values(values: List[Any], sizes: List[int]) -> Any:
        def per_image(v, n):
            if isinstance(v, torch.Tensor):
                return [v[i] for i in range(n)]
            if isinstance(v, dict):
                return [v['values'][i, :int(v['lengths'][i])] for i in range(n)]
            return list(v)
        if all(isinstance(v, torch.Tensor) for v in values) and len({tuple(v.shape[1:]) for v in values}) == 1:
            return torch.cat([v.to(values[0].device) for v in values])
        if all(isinstance(v, dict) for v in values):
            rows = [r for v, n in zip(values, sizes) for r in per_image(v, n)]
            length = max([r.shape[0] for r in rows] + [1])
            dev = rows[0].device
            padded = torch.zeros((len(rows), length) + tuple(rows[0].shape[1:]), dtype=rows[0].dtype, device=dev)
            for i, r in enumerate(rows):
                padded[i, :r.shape[0]] = r.to(dev)
            return {'values': padded,
                    'lengths': torch.tensor([r.shape[0] for r in rows], dtype=torch.int64, device=dev)}
        return [r for v, n in zip(values, sizes) for r in per_image(v, n)]

    def copy(self) -> 'Metadata':
        """A shallow copy (values shared, dicts of fields not). Learnable parameters are shared."""
        new = Metadata.__new__(Metadata)
        new.__dict__.update(self.__dict__)
        new.tensors = dict(self.tensors)
        new._uniform = dict(self._uniform)
        new._list_cache = {}
        new._cache_deps = dict(self._cache_deps)
        new._shared = set(self._shared)
        new._unbatched = set(self._unbatched)
        new._owns_sources = False
        new._base = None
        new.__dict__.pop('_stage_views', None)
        return new

    def _copy_state(self, new: 'Metadata') -> None:
        new._sources = self._sources
        new._params = self._params
        new._shared = set(self._shared)
        new._unbatched = set(self._unbatched)
        new._cache_deps = dict(self._cache_deps)
        new._resolved = self._resolved
        new._changed = self._changed
        new._live_grad = self._live_grad
        new._grad_set = set(self._grad_set)

    def select(self, idx: List[int]) -> 'Metadata':
        """The images ``idx`` (in that order), as a new Metadata. Learnable fields must be resolved first."""
        if self._params and not self._resolved:
            return self._resolve().select(idx)
        idx = list(idx)
        for i in idx:
            if not -self._batch_size <= i < self._batch_size:
                raise IndexError(f"Metadata.select: index {i} is out of range for a batch of {self._batch_size}")
        index = torch.tensor(idx, dtype=torch.long)

        def pick(v):
            if isinstance(v, torch.Tensor):
                return v[index.to(v.device)] if v.dim() > 0 and v.shape[0] == self._batch_size else v
            if isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()):
                return {k: pick(t) for k, t in v.items()}
            if isinstance(v, list) and len(v) == self._batch_size:
                return [v[i] for i in idx]
            return v
        out = {k: (v if k in self._unbatched else pick(v))
               for k, v in self.tensors.items() if not _is_cache(k)}
        uniform = {k: self._uniform.get(k, False) or len(set(idx)) == 1 for k in out}
        plans = self.tensors.get('_crop_plans')
        if isinstance(plans, list) and len(plans) == self._batch_size:
            out['_crop_plans'] = [plans[i] for i in idx]
        new = Metadata(out, self.schema, uniform=uniform)
        self._copy_state(new)
        new._cache_deps = {}
        new._params = None
        if self._sources is not None:
            new._sources = [self._sources[i] for i in idx]
        return new

    def replace(self, **fields) -> 'Metadata':
        """A copy with ``fields`` set (see ``__setitem__``); this object is unchanged.

        A field that is learnable here becomes a plain value in the copy (it is dropped from the copy's
        parameters, which stay shared for the other fields); the learned value here is not touched.
        """
        new = self.copy()
        for key, value in fields.items():
            new._drop_params(key)
            new[key] = value
        return new

    def _drop_params(self, key: str) -> None:
        """Stop reading ``key`` from parameters; the parameters are not touched."""
        if not self._params:
            return
        gone = [n for n in self._params if n == key]
        if gone:
            keep = {n: p for n, p in self._params.items() if n not in gone}
            self._params = nn.ParameterDict(keep) if keep else None
            self._shared = self._shared - set(gone)

    def __setitem__(self, key: str, value: Any) -> None:
        """Set a field for the whole batch, recomputing what is derived from it.

        ``value``: a tensor with a leading batch dimension N, a list of N per-image values, or one value
        for every image. A tensor that requires grad is kept as is. Derived fields are recomputed.
        """
        if self._params is not None and key in self._params and self._resolved:
            self._drop_params(key)          # a per-call view never writes the parameter
        if self._params is not None and key in self._params:
            # the live view of a LearnableMetadata: set the parameter
            p = self._params[key]
            t = torch.as_tensor(np.asarray(value) if not isinstance(value, torch.Tensor) else value,
                                dtype=p.dtype, device=p.device).detach()
            if t.numel() != p.numel():
                # a number or one image's value goes to every image; anything else is a size error
                try:
                    t = t.expand(p.shape)
                except RuntimeError:
                    raise ValueError(f"Metadata field '{key}': cannot set a value of shape {tuple(t.shape)} "
                                     f"on a learnable field of shape {tuple(p.shape)}") from None
            with torch.no_grad():
                p.copy_(t.reshape(p.shape))
            return
        n = self._batch_size or 1
        template = self.tensors.get(key)
        if isinstance(value, torch.Tensor) and (value.requires_grad or (
                template is None and self.schema is not None and self.schema.get_field(key) is None)):
            self._set_tensor(key, self._batched_tensor(value, template, n), uniform=False)
            per_image = None
            if self._resolved and value.requires_grad:
                self._live_grad = True
                self._grad_set.add(key)
        else:
            self._grad_set.discard(key)
            per_image = self._split_value(key, value, template, n)
            self._check_size(key, per_image, template)
            self._set_encoded(key, per_image)
        self._list_cache.clear()
        self._changed_fields({key}, per_image)
        if self._resolved:
            # a resolved view is not resolved again: derived fields follow every live value at once, so
            # an earlier override is not lost when a later one feeds the same derivation
            live = {k: self.tensors[k] for k in self._grad_set if _any_requires_grad(self.tensors.get(k))}
            if self._params:
                live.update({n: self._param_value(n) for n in self._params if n not in live})
            if live:
                self._derive_into(self, live)

    def _check_size(self, key: str, per_image: List[Any], template) -> None:
        """Raise ValueError when a per-image value has a different size from the stored field's."""
        if not isinstance(template, torch.Tensor) or template.dim() < 2 or self._is_object_field(key, template):
            return
        want = template[0].numel()
        for v in per_image:
            got = int(np.size(v))
            if got != want:
                raise ValueError(f"Metadata field '{key}': expected {want} value(s) per image "
                                 f"(shape {tuple(template.shape[1:])}), got {got}")

    def _batched_tensor(self, value: torch.Tensor, template, n: int) -> torch.Tensor:
        if isinstance(template, torch.Tensor):
            if tuple(value.shape) == tuple(template.shape):
                return value
            if tuple(value.shape) == tuple(template.shape[1:]) or value.numel() == template[0].numel():
                return value.reshape(template.shape[1:]).unsqueeze(0).expand(template.shape)
            if value.numel() == template.numel():
                return value.reshape(template.shape)
        if value.dim() > 0 and value.shape[0] == n:
            return value
        return value.unsqueeze(0).expand((n,) + tuple(value.shape))

    def _split_value(self, key: str, value: Any, template, n: int) -> List[Any]:
        """``value`` as a list of n per-image host values."""
        field = self.schema.get_field(key) if self.schema is not None else None
        if field is not None and field.variable_length:
            ragged = self._split_ragged(value, n)
            if ragged is not None:
                return ragged
        if isinstance(value, torch.Tensor):
            if isinstance(template, torch.Tensor):
                batched = (tuple(value.shape) == tuple(template.shape)
                           or (value.numel() == template.numel() and value.numel() != template[0].numel()))
            else:
                batched = value.dim() > 0 and value.shape[0] == n and n > 1
            if batched:
                return [value.reshape((n, -1) if value.dim() == 1 else value.shape)[i].detach().cpu().numpy()
                        for i in range(n)]
            return [value.detach().cpu().numpy()] * n
        if isinstance(value, list) and len(value) == n and (
                (n > 1 and (isinstance(template, list) or self._is_object_field(key, template))
                 and not all(np.ndim(v) == 0 and not isinstance(v, dict) for v in value))
                or (self._is_object_field(key, template) and all(isinstance(v, dict) for v in value))):
            return list(value)     # one object per image, kept exactly as passed
        if isinstance(value, (tuple, np.ndarray)) and np.ndim(value) == 1:
            value = list(value)
        if (isinstance(value, list) and len(value) == n and n == 1 and isinstance(template, torch.Tensor)
                and template.dim() > 1 and template[0].numel() > 1 and len(value) > 0
                and all(isinstance(v, (list, tuple, np.ndarray, torch.Tensor)) for v in value)
                and all(np.size(v) == template[0].numel() for v in value)):
            # a list of one per-image value, e.g. [[0.6, 1.0, 0.7]] for a batch of 1
            return [v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v for v in value]
        if (isinstance(value, list) and len(value) == n and n > 1 and self._scalar_field(key, template)
                and all(np.ndim(v) == 0 for v in value)):
            # a flat list of N numbers for an (N, 1) field: one scalar per image
            return [float(v) if isinstance(v, torch.Tensor) else v for v in value]
        if (isinstance(value, list) and len(value) == n and n > 1
                and all(isinstance(v, (list, tuple, np.ndarray, torch.Tensor)) for v in value)):
            return [v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v for v in value]
        return [value] * n

    @staticmethod
    def _split_ragged(value: Any, n: int) -> Optional[List[Any]]:
        """Per-image rows of a batched variable-length value, or None when ``value`` is one image's value.

        Accepts the stored form ``{'values': (N, L[, 2]), 'lengths': (N,)}`` (rows trimmed to their
        lengths), a tensor or array shaped (N, L, 2) or (1, L, 2) (one row per image, or the one row
        for every image), and a list of N curves.
        """
        def host(v):
            return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        if isinstance(value, dict) and 'values' in value and 'lengths' in value:
            values, lengths = host(value['values']), host(value['lengths']).astype(int).tolist()
            if len(lengths) != n and len(lengths) != 1:
                raise ValueError(f"expected {n} rows, got {len(lengths)}")
            rows = [values[i, :lengths[i]] for i in range(len(lengths))]
            return rows * n if len(rows) == 1 else rows
        if isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim == 3:
            if value.shape[0] not in (1, n):
                raise ValueError(f"expected {n} rows, got {value.shape[0]}")
            arr = host(value)
            return [arr[0]] * n if arr.shape[0] == 1 else [arr[i] for i in range(n)]
        if (isinstance(value, list) and len(value) == n and len(value) > 0
                and all(np.ndim(v) == 2 for v in value)):
            return [host(v) for v in value]
        return None

    def _scalar_field(self, key: str, template) -> bool:
        """True when ``key`` holds one number per image, from the stored value or else the schema."""
        if isinstance(template, torch.Tensor):
            return template[0].numel() == 1
        field = self.schema.get_field(key) if self.schema is not None and template is None else None
        shape = getattr(field, 'shape', None)
        return shape is not None and int(np.prod(shape)) == 1

    def _is_object_field(self, key: str, template) -> bool:
        field = self.schema.get_field(key) if self.schema is not None else None
        return bool(field is not None and field.keep_as_object) or isinstance(template, list)

    def _set_tensor(self, key: str, value: Any, uniform: bool) -> None:
        self.tensors[key] = value
        self._uniform[key] = uniform
        self._list_cache.pop(key, None)

    def _own_sources(self) -> None:
        if self._sources is not None and not self._owns_sources:
            self._sources = [dict(d) for d in self._sources]
            self._owns_sources = True

    def _set_encoded(self, key: str, per_image: List[Any]) -> None:
        """Encode per-image host values of ``key`` exactly as the encoder does."""
        from .encoder import MetadataEncoder
        enc = MetadataEncoder(self.schema).encode_batch([{key: v} for v in per_image], device=self.device)
        self._set_tensor(key, enc.tensors[key], enc.is_uniform(key))
        if self._sources is not None:
            self._own_sources()
            for d, v in zip(self._sources, per_image):
                d[key] = v

    def _changed_fields(self, keys, per_image) -> None:
        """Recompute (exactly) what is derived from ``keys`` and drop the caches that read them."""
        from .learnable import derivations_reading, derived_of
        changed = set(keys)
        for key in keys:
            changed |= derived_of(key)
            if per_image is None or self._sources is None:
                continue
            for d in derivations_reading(key):
                if self._params is not None and any(o in self._params for o in d.outputs):
                    pass
                if not all(all(e in h for e in d.essential) for h in self._sources):
                    from ..warnings import MetadataWarning, warn as _warn
                    _warn("metadata", f"cannot recompute {d.outputs} after setting '{key}': the source fields "
                          f"{d.essential} are missing", "set those fields as well.", MetadataWarning)
                    continue
                self._own_sources()
                outs = [d.exact(h) for h in self._sources]
                for h, o in zip(self._sources, outs):
                    h.update(o)
                from .encoder import MetadataEncoder
                present = [o for o in d.outputs if o in self.tensors]
                enc = MetadataEncoder(self.schema).encode_batch(
                    [{o: out[o] for o in present} for out in outs], device=self.device)
                for o in present:
                    self._set_tensor(o, enc.tensors[o], enc.is_uniform(o))
        self._drop_caches(frozenset(changed))

    def _drop_caches(self, changed: FrozenSet[str]) -> None:
        for k in list(self._cache_deps):
            deps = self._cache_deps[k]
            if deps is None or deps & changed:
                self.tensors.pop(k, None)
                self._uniform.pop(k, None)
                self._list_cache.pop(k, None)
                self._cache_deps.pop(k, None)

    def learnable(self, *names, shared: bool = False, dtype: Optional[torch.dtype] = None) -> 'LearnableMetadata':
        """A ``LearnableMetadata`` (an ``nn.Module``) whose parameters are the fields ``names``.

        Each field becomes a parameter (float64, float32 on MPS; ``dtype`` overrides) initialised to its
        current value: (N, ...) per image, or one value for the batch with ``shared=True``. Stages then
        read the field from the parameter, and the fields derived from it are recomputed in every
        forward pass (value exact, gradient through a torch twin). Learning a derived field makes it a
        leaf. See ``modisp.LEARNABLE_FIELDS``. This object is not changed.
        """
        from .learnable import LearnableMetadata, check_conflicts, check_learnable
        flat: List[str] = []
        for n in names:
            flat.extend([n] if isinstance(n, str) else list(n))
        if not flat:
            raise ValueError("learnable() needs at least one field name (see modisp.LEARNABLE_FIELDS)")
        for n in flat:
            check_learnable(n)
        check_conflicts(flat)
        if self._resolved:
            raise ValueError("learnable() is called on a Metadata, not on a per-call view")
        # start from current values: a learnable view is first turned into constants
        base = self._frozen() if self._params else self.copy()
        if dtype is None:
            dtype = torch.float32 if base.device.type == 'mps' else torch.float64
        params = nn.ParameterDict()
        for n in dict.fromkeys(flat):
            init = base._initial_value(n).to(device=base.device, dtype=dtype)
            if shared:
                if init.shape[0] > 1 and not bool((init == init[:1]).all()):
                    raise ValueError(f"learnable('{n}', shared=True): the images of this batch have "
                                     f"different values; use shared=False")
                init = init[0]
                base._shared.add(n)
            params[n] = nn.Parameter(init.clone())
        base._params = params
        base._list_cache.clear()
        return LearnableMetadata(base)

    def _frozen(self) -> 'Metadata':
        """A copy with the learnable fields turned into constants (current values, same shapes)."""
        new = self.copy()
        if not new._params:
            return new
        params, shared = dict(new._params.items()), set(new._shared)
        new._params, new._shared = None, set()
        from .learnable import LEARNABLE_FIELDS
        for name, p in params.items():
            value = p.detach().clone()
            if name in shared:
                value = value.unsqueeze(0).expand((new._batch_size,) + tuple(value.shape))
            kind = LEARNABLE_FIELDS[name].kind
            if kind == 'opcode':
                from .opcode_params import substitute
                new._set_tensor('opcode_lists', substitute(new.per_image('opcode_lists'), name, value),
                                uniform=False)
                new._list_cache.clear()
                new._changed_fields({'opcode_lists'}, None)
            elif kind == 'source':
                new._set_encoded_values(name, value)
            else:
                stored = new._encode_param(name, value, shared=False)
                new._set_tensor(name, _like(stored, new.tensors.get(name)), uniform=False)
                new._changed_fields({name}, None)
        return new

    def _set_encoded_values(self, name: str, value: torch.Tensor) -> None:
        per_image = [value[i].cpu().numpy() for i in range(value.shape[0])]
        old = self.tensors.get(name)
        self._set_encoded(name, per_image)
        # keep the stored shape, dtype and device
        new = self.tensors.get(name)
        if isinstance(old, torch.Tensor) and isinstance(new, torch.Tensor) and new.numel() == old.numel():
            self.tensors[name] = new.reshape(old.shape).to(device=old.device, dtype=old.dtype)
        self._list_cache.clear()
        self._changed_fields({name}, per_image)

    @property
    def learnable_fields(self) -> List[str]:
        return list(self._params.keys()) if self._params else []

    @property
    def requires_grad(self) -> bool:
        """Whether any field (learnable parameters included) requires grad."""
        if self._params and any(p.requires_grad for p in self._params.values()):
            return True
        if self._resolved and self._live_grad:
            return True                 # e.g. learnable opcode parameters, held inside opcode objects
        return any(_any_requires_grad(v) for v in self.tensors.values())

    def _initial_value(self, name: str) -> torch.Tensor:
        """The current value of ``name`` as an (N, ...) float64 tensor, on the CPU (MPS has no float64)."""
        from .learnable import LEARNABLE_FIELDS
        n = self._batch_size
        spec = LEARNABLE_FIELDS[name]
        if spec.kind == 'opcode':
            from .opcode_params import initial_opcode_values
            return initial_opcode_values(self, name)
        if spec.kind == 'source':
            if self._sources is not None and all(name in h for h in self._sources):
                rows = []
                for h in self._sources:
                    # the value as the file stores it (an absent AsShotNeutral is None, not (1, 1, 1))
                    v = h.get(name)
                    if v is None and name == 'exposure':
                        v = 0.0
                    a = _host_float_array(v)
                    if a is None:
                        hint = ("; the white comes from AsShotWhiteXY, learn as_shot_white_xy"
                                if name == 'as_shot_neutral' and h.get('as_shot_white_xy') is not None else "")
                        raise ValueError(f"learnable('{name}'): the field is absent in an image of this batch{hint}")
                    rows.append(torch.from_numpy(_source_shape(name, a)))
                if len({tuple(r.shape) for r in rows}) != 1:
                    raise ValueError(f"learnable('{name}'): the images of this batch have different shapes")
                return torch.stack(rows)
        v = self.tensors.get(name)
        if v is None:
            raise ValueError(f"learnable('{name}'): this metadata has no '{name}'")
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().to(torch.float64).clone()
        if isinstance(v, dict):
            if bool((v['lengths'] == 0).any()):
                raise ValueError(f"learnable('{name}'): the field is absent in an image of this batch")
            return v['values'].detach().cpu().to(torch.float64).clone()
        rows = []
        for item in v:
            if name == 'profile_gain_table_map':
                item = item.get('gain_table') if isinstance(item, dict) and item.get('has_gain_table_map') else None
            if item is None:
                raise ValueError(f"learnable('{name}'): the field is absent in an image of this batch")
            rows.append(torch.as_tensor(np.asarray(item.detach().cpu() if isinstance(item, torch.Tensor) else item),
                                        dtype=torch.float64))
        if len({tuple(r.shape) for r in rows}) != 1:
            raise ValueError(f"learnable('{name}'): the images of this batch have different shapes")
        return torch.stack(rows)

    def _param_value(self, name: str) -> torch.Tensor:
        """A learnable field as (N, ...): the parameter, expanded when shared."""
        p = self._params[name]
        if name in self._shared:
            return p.unsqueeze(0).expand((self._batch_size,) + tuple(p.shape))
        return p

    def _encode_param(self, name: str, value: torch.Tensor, shared: bool) -> Any:
        """``value`` (N, ...) in the form the field is stored in (the stages' view of it)."""
        template = self.tensors.get(name)
        if isinstance(template, torch.Tensor):
            if value.numel() == template.numel():
                return value.reshape(template.shape).to(template.dtype)
            return value
        if isinstance(template, dict):
            return {'values': value.to(template['values'].dtype), 'lengths': template['lengths']}
        if isinstance(template, list):
            if name == 'profile_gain_table_map':
                return [dict(d, gain_table=value[i]) for i, d in enumerate(template)]
            return [value[i] for i in range(len(template))]
        return value

    def _live_values(self) -> Dict[str, torch.Tensor]:
        """Fields whose values may differ in every call: the learnable ones and tensors requiring grad."""
        live: Dict[str, torch.Tensor] = {}
        if self._params:
            for name in self._params:
                live[name] = self._param_value(name)
        for k, v in self.tensors.items():
            if k not in live and not _is_cache(k) and _any_requires_grad(v):
                live[k] = v
        return live

    def _resolve(self) -> 'Metadata':
        """The view a forward pass reads: learnable fields substituted and their derived fields recomputed.

        Writes to the view do not reach this object, except stage caches.
        """
        view = self.copy()
        view._resolved = True
        if self._resolved:
            view._base = self._base
            return view
        view._base = self
        live = self._live_values()
        if not live:
            return view
        view._live_grad = any(_any_requires_grad(v) for v in live.values())
        from .learnable import derived_of
        changed = set(live)
        if self._params:
            from .learnable import LEARNABLE_FIELDS
            for name in self._params:
                if LEARNABLE_FIELDS[name].kind == 'opcode':
                    from .opcode_params import substitute
                    view._set_tensor('opcode_lists', substitute(view.per_image('opcode_lists'), name,
                                                                live[name]), uniform=False)
                    changed.add('opcode_lists')
                    continue
                view._set_tensor(name, self._encode_param(name, live[name], name in self._shared),
                                 uniform=name in self._shared)
        for name in live:
            changed |= derived_of(name)
        self._derive_into(view, live)
        view._drop_caches(frozenset(changed))
        view._changed = frozenset(changed)
        return view

    def _derive_into(self, view: 'Metadata', live: Dict[str, torch.Tensor]) -> None:
        """Recompute into ``view`` every field derived from the ``live`` values (exact value, torch gradient)."""
        from .learnable import DERIVATIONS
        for d in DERIVATIONS:
            names = [s for s in live if s in d.sources]
            if not names or self._sources is None:
                continue
            if not all(all(e in h for e in d.essential) for h in self._sources):
                continue
            for o, v in self._derive(d, {s: live[s] for s in names}).items():
                if self._params is not None and o in self._params:
                    continue
                view._set_tensor(o, v, uniform=False)

    def _derive(self, d, live: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Derivation ``d`` of every image with the ``live`` values: exact value, torch gradient."""
        grad = torch.is_grad_enabled() and any(v.requires_grad for v in live.values())
        per_image: Dict[str, List[torch.Tensor]] = {o: [] for o in d.outputs}
        for i, h in enumerate(self._sources):
            host, md = dict(h), dict(h)
            for s, v in live.items():
                row = v[i] if not isinstance(v, list) else v[i]
                row = row.to('cpu').to(torch.float64)      # derivations run on the host in float64 (MPS has none)
                row = row.reshape(-1) if row.dim() > 0 else row
                host[s] = row.detach().cpu().numpy()
                md[s] = row
            exact = d.exact(host)
            twin = d.torch(md, exact) if grad else {}
            for o in d.outputs:
                ev = exact.get(o)
                try:
                    t = torch.as_tensor(np.asarray(ev, dtype=np.float64))
                except (TypeError, ValueError):
                    per_image.pop(o, None)
                    continue
                if o in twin:
                    tw = twin[o].reshape(t.shape)
                    t = t + (tw - tw.detach())
                if o in per_image:
                    per_image[o].append(t)
        out: Dict[str, Any] = {}
        for o, rows in per_image.items():
            template = self.tensors.get(o)
            if not rows or template is None:
                continue
            if isinstance(template, torch.Tensor):
                stacked = torch.stack(rows)
                if stacked.numel() != template.numel():
                    continue
                out[o] = stacked.reshape(template.shape).to(template.dtype).to(template.device)  # dtype first: MPS has no float64
            elif isinstance(template, list):
                out[o] = [r.to(torch.float32) for r in rows]
        return out

    def _commit_caches(self) -> None:
        """Keep the stage caches this resolved view computed from unchanged fields on its base."""
        base = self._base
        if base is None or base.device != self.device:
            return
        for k, deps in self._cache_deps.items():
            if k in base.tensors or k not in self.tensors:
                continue
            if self._changed and (deps is None or deps & self._changed):
                continue
            base.tensors[k] = self.tensors[k]
            base._uniform[k] = self._uniform.get(k, False)
            base._cache_deps[k] = deps

    def _for_stage(self, module) -> 'Metadata':
        """The metadata ``module`` reads: this, with the stage's ``set_metadata`` overrides merged."""
        overrides = getattr(module, '_metadata_overrides', None)
        if not overrides:
            return self
        views = self.__dict__.setdefault('_stage_views', {})
        view = views.get(id(module))
        if view is None:
            view = self.copy()
            view._stage_views = {}
            for key, value in overrides.items():
                view[key] = value
            views[id(module)] = view
        return view

    def __repr__(self) -> str:
        fields, every = len(self.keys()), len(self.keys(derived=True))
        learn = f", learnable={self.learnable_fields}" if self._params else ""
        return f"Metadata(batch_size={self._batch_size}, fields={fields}, derived={every - fields}{learn})"


def _is_cache(key: str) -> bool:
    """A stage cache: an unregistered key starting with '_' (private fields are registered)."""
    from .fields import field_kind
    return field_kind(key) == 'cache'


def _like(value: Any, template: Any) -> Any:
    """``value`` (detached) in the container types and dtypes of ``template``, item by item."""
    if isinstance(value, torch.Tensor):
        v = value.detach()
        if isinstance(template, np.ndarray):
            return v.cpu().numpy().astype(template.dtype).reshape(template.shape)
        if isinstance(template, torch.Tensor):
            return v.to(device=template.device, dtype=template.dtype).reshape(template.shape)
        return v
    if isinstance(value, dict) and isinstance(template, dict):
        return {k: _like(v, template.get(k)) for k, v in value.items()}
    if isinstance(value, list) and isinstance(template, list) and len(value) == len(template):
        return [_like(v, t) for v, t in zip(value, template)]
    return value


def _source_shape(name: str, a: np.ndarray) -> np.ndarray:
    """A colour tag as a matrix (rows, cols) when it is one; scalars as 0-d."""
    if name.startswith('color_matrix') and a.size % 3 == 0:
        return a.reshape(-1, 3)
    if name.startswith(('forward_matrix', 'reduction_matrix')) and a.size % 3 == 0:
        return a.reshape(3, -1)
    if name.startswith('camera_calibration'):
        k = int(round(a.size ** 0.5))
        if k * k == a.size:
            return a.reshape(k, k)
    if name in ('exposure', 'baseline_exposure', 'baseline_exposure_offset', 'shadow_scale') and a.size == 1:
        return a.reshape(())
    return a


def as_metadata(value: Any) -> Any:
    """``value``, or the live Metadata of a LearnableMetadata (what the pipeline reads)."""
    from .learnable import LearnableMetadata
    return value.metadata if isinstance(value, LearnableMetadata) else value
