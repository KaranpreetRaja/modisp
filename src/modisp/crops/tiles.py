"""Cut a DNG into tiles, render them separately, and stitch the results.

Each tile stores its raw window with the margin the spatial stages need, so a tile renders
without the DNG and equals the same pixels of a full render::

    tiles = tile_dng("a.dng", "tiles/a", tile_size=512)

    pipe = StandardPipeline()
    outputs = [pipe(batch) for batch in tiles.batches(8)]
    image = tiles.stitch(outputs)            # the full render

    tiles = load_tiles("tiles/a")            # later, without the DNG
    out = pipe(tiles[17])                    # (1, 3, 512, 512)

    loader = DataLoader(tiles, batch_size=8, shuffle=True, collate_fn=list)
    for batch in loader:                     # a list of Tile, as for training
        out = pipe(batch)

A tile set directory holds ``metadata.pkl``, ``manifest.json`` and one ``tile_NNNNNN.npz``
(arrays ``raw`` and ``plan``) per tile. The metadata is a pickle: load only tile sets you trust.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from .planner import Crop, CropPlan, Rect, plan_crops


@dataclass
class Tile:
    """A raw window, its crop plan, and where its output goes."""

    raw: Tensor              # (C, H, W), as _load_raw_planes returns it
    plan: CropPlan
    metadata: Dict[str, Any]
    output_rect: Rect        # where it goes in the stitched output


class TileSet(Sequence[Tile]):
    """The tiles of one image, in memory or on disk; indexes like a list."""

    def __init__(self, entries: List[Dict[str, Any]], metadata: Dict[str, Any],
                 output_hw: Tuple[int, int], directory: Optional[str] = None,
                 source: Optional[str] = None):
        self._entries = entries
        self.metadata = metadata
        self.output_hw = tuple(output_hw)
        self.directory = directory
        self.source = source

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index) -> Union[Tile, List[Tile]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        from ..core.base import _planes_from_array
        e = self._entries[index]
        if 'raw' in e:
            raw, plan = e['raw'], e['plan']
        else:
            with np.load(os.path.join(self.directory, e['file']), allow_pickle=False) as npz:
                raw = _planes_from_array(npz['raw'])
                plan = CropPlan.from_dict(json.loads(str(npz['plan'])))
        return Tile(raw, plan, self.metadata, Rect(*e['output_rect']))

    def batches(self, batch_size: int) -> Iterator[List[Tile]]:
        """Lists of up to ``batch_size`` tiles, in order."""
        for start in range(0, len(self), batch_size):
            yield self[start:start + batch_size]

    def stitch(self, outputs: Sequence[Tensor]) -> Tensor:
        """Assemble rendered tiles into (1, C, H, W).

        Args:
            outputs: Results in tile order: (N, C, H, W) or (C, H, W) tensors, or lists of (C, H, W).
        """
        flat: List[Tensor] = []
        for out in outputs:
            if isinstance(out, (list, tuple)):
                flat.extend(out)
            elif out.dim() == 4:
                flat.extend(out[i] for i in range(out.shape[0]))
            else:
                flat.append(out)
        if len(flat) != len(self):
            raise ValueError(f"{len(flat)} outputs for {len(self)} tiles")
        H, W = self.output_hw
        image = flat[0].new_zeros((1, flat[0].shape[0], H, W))
        for e, y in zip(self._entries, flat):
            t, l, h, w = e['output_rect']
            image[0, :, t:t + h, l:l + w] = y
        return image


def tile_grid(height: int, width: int, tile_size: Union[int, Tuple[int, int]],
              overlap: int = 0) -> List[Rect]:
    """Tile rectangles covering (height, width).

    Edge tiles slide inward instead of shrinking, so all tiles have one size and batch without padding.
    """
    th, tw = (tile_size, tile_size) if isinstance(tile_size, int) else tile_size
    if th <= 0 or tw <= 0:
        raise ValueError("tile_size must be positive")
    th, tw = min(th, height), min(tw, width)
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= min(th, tw):
        raise ValueError(f"overlap {overlap} must be smaller than the tile size")

    def starts(extent: int, size: int) -> List[int]:
        stride = size - overlap
        out = list(range(0, max(extent - size, 0) + 1, stride))
        if out[-1] + size < extent:
            out.append(extent - size)
        return out

    return [Rect(t, l, th, tw) for t in starts(height, th) for l in starts(width, tw)]


def tile_dng(path: str, out_dir: Optional[str] = None, tile_size: Union[int, Tuple[int, int]] = 512,
             overlap: int = 0, pipeline=None) -> TileSet:
    """Cut a DNG into tiles of its rendered output.

    Args:
        out_dir: Where to save the tile set; None keeps it in memory.
        tile_size: Size in output pixels, an int or (height, width).
        overlap: Output pixels shared by neighboring tiles.
        pipeline: The pipeline that will render the tiles (default StandardPipeline).
    """
    from ..core.base import _planes_from_array
    from .render import (_default_pipeline, _extract, _peek_shape, _require_opcode_list3,
                                           output_size)
    from ..metadata.dng_raw import read_raw_windows

    pipeline = pipeline if pipeline is not None else _default_pipeline()
    _require_opcode_list3(pipeline)
    metadata = _extract(pipeline, path)
    planes, H, W = _peek_shape(path)
    output_hw = output_size(metadata, (H, W), planes, pipeline)
    rects = tile_grid(output_hw[0], output_hw[1], tile_size, overlap)

    mb = pipeline._get_metadata_batch([metadata] * len(rects), device=torch.device('cpu'))
    crops = [Crop(*r) for r in rects]
    plans, _ = plan_crops(pipeline, mb, crops, [(H, W)] * len(rects), None, planes, contexts=False)
    windows = read_raw_windows(path, [tuple(p.window) for p in plans])

    entries: List[Dict[str, Any]] = []
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'metadata.pkl'), 'wb') as fh:
            pickle.dump(metadata, fh)
    for k, (rect, plan, raw) in enumerate(zip(rects, plans, windows)):
        entry: Dict[str, Any] = {'output_rect': list(rect)}
        if out_dir is None:
            entry.update(raw=_planes_from_array(raw), plan=plan)
        else:
            entry['file'] = f'tile_{k:06d}.npz'
            np.savez(os.path.join(out_dir, entry['file']), raw=raw, plan=json.dumps(plan.to_dict()))
        entries.append(entry)
    if out_dir is not None:
        with open(os.path.join(out_dir, 'manifest.json'), 'w') as fh:
            json.dump({'source': os.path.abspath(path), 'output_hw': list(output_hw),
                       'tile_size': tile_size, 'overlap': overlap, 'tiles': entries}, fh, indent=1)
    return TileSet(entries, metadata, output_hw, out_dir, path)


def load_tiles(directory: str) -> TileSet:
    """Open a tile set saved by tile_dng."""
    with open(os.path.join(directory, 'manifest.json')) as fh:
        manifest = json.load(fh)
    with open(os.path.join(directory, 'metadata.pkl'), 'rb') as fh:
        metadata = pickle.load(fh)
    return TileSet(manifest['tiles'], metadata, manifest['output_hw'], directory, manifest['source'])
