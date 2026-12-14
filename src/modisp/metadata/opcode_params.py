"""
Learnable opcode parameters: FixVignetteRadial and WarpRectilinear coefficients, GainMap gains.

Each is a field of ``LEARNABLE_FIELDS``:

    fix_vignette_radial  (N, 7)            k0..k4, cx, cy of each image's first FixVignetteRadial
    warp_rectilinear     (N, S, 6)         kr0..kr3, kt0, kt1 of each coefficient set of the first
                                           WarpRectilinear
    gain_map             (N, K, V, H, P)   the gains of each image's K GainMap opcodes (file order)

A forward pass substitutes the values into copies of the opcodes (``Opcode.data`` then holds float64
tensors); the opcode stages take the exact result from the values and the gradient from the tensors.
"""

import copy
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

VIGNETTE_ID, WARP_ID, GAIN_MAP_ID = 3, 1, 9
_LIST_ORDER = (51008, 51009, 51022)
_VIGNETTE_KEYS = ('k0', 'k1', 'k2', 'k3', 'k4', 'cx_hat', 'cy_hat')
_VIGNETTE_DEFAULTS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)
_WARP_KEYS = ('kr0', 'kr1', 'kr2', 'kr3', 'kt0', 'kt1')
_WARP_DEFAULTS = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _ops(lists: Optional[Dict], opcode_id: int) -> Iterator[Tuple[int, int, Any]]:
    """(list tag, index, opcode) of every opcode ``opcode_id``, list by list in pipeline order."""
    for tag in _LIST_ORDER:
        lst = (lists or {}).get(tag) or {}
        for k, op in enumerate(lst.get(opcode_id) or []):
            yield tag, k, op


def _num(v) -> float:
    return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)


def _gains(data) -> np.ndarray:
    g = data.get('map_gain_3d')
    if g is None:
        g = np.asarray(data.get('map_gain_2d'))[:, :, None]
    return g


def _image_values(lists, name: str) -> Optional[torch.Tensor]:
    if name == 'fix_vignette_radial':
        for _, _, op in _ops(lists, VIGNETTE_ID):
            return torch.tensor([_num(op.data.get(k, d)) for k, d in zip(_VIGNETTE_KEYS, _VIGNETTE_DEFAULTS)],
                                dtype=torch.float64)
        return None
    if name == 'warp_rectilinear':
        for _, _, op in _ops(lists, WARP_ID):
            return torch.tensor([[_num(cs.get(k, d)) for k, d in zip(_WARP_KEYS, _WARP_DEFAULTS)]
                                 for cs in op.data.get('coefficient_sets') or []], dtype=torch.float64)
        return None
    if name == 'gain_map':
        maps = [torch.as_tensor(np.asarray(_gains(op.data), dtype=np.float64) if not isinstance(_gains(op.data), torch.Tensor)
                                else _gains(op.data).detach().double())
                for _, _, op in _ops(lists, GAIN_MAP_ID)]
        if not maps:
            return None
        if len({tuple(m.shape) for m in maps}) != 1:
            raise ValueError("learnable('gain_map'): the GainMap opcodes of an image have different sizes")
        return torch.stack(maps)
    raise KeyError(name)


def initial_opcode_values(meta, name: str) -> torch.Tensor:
    lists = meta.per_image('opcode_lists') if 'opcode_lists' in meta else [None] * meta.batch_size
    rows = [_image_values(ol, name) for ol in lists]
    if any(r is None for r in rows):
        raise ValueError(f"learnable('{name}'): an image of this batch has no such opcode")
    if len({tuple(r.shape) for r in rows}) != 1:
        raise ValueError(f"learnable('{name}'): the images of this batch have different shapes")
    return torch.stack(rows)


def substitute(lists: List[Any], name: str, value: torch.Tensor) -> List[Any]:
    """Per-image opcode lists with ``value`` (N, ...) written into copies of the opcodes."""
    out = []
    for i, ol in enumerate(lists):
        ol = {tag: ({oid: list(ops) for oid, ops in d.items()} if d else d) for tag, d in (ol or {}).items()}
        row = value[i]
        oid = {'fix_vignette_radial': VIGNETTE_ID, 'warp_rectilinear': WARP_ID, 'gain_map': GAIN_MAP_ID}[name]
        for n, (tag, k, op) in enumerate(list(_ops(ol, oid))):
            new = copy.copy(op)
            data = dict(op.data)
            if name == 'fix_vignette_radial':
                data.update({key: row[j] for j, key in enumerate(_VIGNETTE_KEYS)})
            elif name == 'warp_rectilinear':
                data['coefficient_sets'] = [dict(cs, **{key: row[s, j] for j, key in enumerate(_WARP_KEYS)})
                                            for s, cs in enumerate(data.get('coefficient_sets') or [])]
            else:
                data['map_gain_3d'] = row[n]
                data.pop('map_gain_2d', None)
            new.data = data
            ol[tag][oid][k] = new
            if name != 'gain_map':
                break
        out.append(ol)
    return out
