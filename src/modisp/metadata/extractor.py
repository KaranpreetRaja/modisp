"""MetadataExtractor: DNG metadata extraction with optional on-disk and in-memory caches.

Built on the field registry (``fields.py`` / ``dng.py``): with ``desired_keys`` only those fields
and their prerequisites are computed. Multiple files are extracted on a thread pool.
"""

import copy
import os
import threading
import warnings
from ..warnings import MetadataWarning, warn as _warn
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Optional, Sequence, Tuple
from pathlib import Path
import pickle

from .dng import DNGFile
from .workers import resolve_num_workers


# In-memory cache (see modisp.runtime), keyed by (path, size, mtime, requested fields, known shape).
# Shared by every extractor built with memory_cache=True.
MEMORY_CACHE_ENTRIES = 32
def memory_cache_enabled() -> bool:
    """The in-memory metadata cache (path, size, mtime). Off with MODISP_OPTIMIZE_RUNTIME=0."""
    from ..runtime import optimize_runtime
    return optimize_runtime()


_MEMORY_CACHE: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_MEMORY_CACHE_LOCK = threading.Lock()

# On-disk entry: {_DISK_TAG: _DISK_VERSION, 'stat': (size, mtime_ns), 'fields': {...}, 'missing': [...],
# 'full': bool}. A plain dict is read as a full dump; an entry of another version is stale (field names changed).
_DISK_TAG = '__modisp_metadata_cache__'
_DISK_VERSION = 3


def _file_stat(path: str) -> Optional[Tuple[int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return int(st.st_size), int(st.st_mtime_ns)


def clear_memory_cache() -> None:
    """Empty the in-memory metadata cache."""
    with _MEMORY_CACHE_LOCK:
        _MEMORY_CACHE.clear()


class MetadataExtractor:
    """Extracts metadata from DNG files into dicts.

    Fields are computed on demand, files in parallel, and results are cached on disk (``cache_dir``)
    and optionally in memory.
    """

    # Standard key -> alternative DNG/EXIF keys, used by normalize_metadata
    METADATA_MAPPING = {
        'black_level': ['BlackLevel', 'black_level'],
        'white_level': ['WhiteLevel', 'white_level'],
        'color_matrix': ['ColorMatrix1', 'ColorMatrix2', 'color_matrix'],
        'wb_multipliers': ['AsShotNeutral', 'as_shot_neutral', 'wb_multipliers'],
        'bayer_pattern': ['CFAPattern', 'cfa_pattern', 'bayer_pattern'],
        'iso': ['ISOSpeedRatings', 'iso'],
        'exposure_time': ['ExposureTime', 'exposure_time'],
        'aperture': ['FNumber', 'f_number'],
        'focal_length': ['FocalLength', 'focal_length'],
        'camera_make': ['Make', 'make'],
        'camera_model': ['Model', 'model'],
    }

    def __init__(self, cache_dir: Optional[str] = None, memory_cache: bool = False):
        """Optional on-disk cache under ``cache_dir`` and in-memory cache."""
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache = memory_cache

    def extract_from_file(
        self,
        file_path: str,
        desired_keys: Optional[List[str]] = None,
        known_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Metadata dict of a DNG file (a fresh dict the caller may modify).

        Args:
            file_path: DNG path.
            desired_keys: compute only these fields (and prerequisites); None gives a full dump.
            known_shape: ``(height, width)`` of the already decoded visible raw. Seeds
                ``original_height`` / ``original_width`` to avoid a second raw decode.
        """
        mem_key = None
        if self.memory_cache:
            stat = _file_stat(file_path) if memory_cache_enabled() else None
            if stat is not None:
                mem_key = (os.path.realpath(file_path), stat,
                           tuple(desired_keys) if desired_keys else None,
                           tuple(int(v) for v in known_shape) if known_shape is not None else None)
                with _MEMORY_CACHE_LOCK:
                    hit = _MEMORY_CACHE.get(mem_key)
                    if hit is not None:
                        _MEMORY_CACHE.move_to_end(mem_key)
                if hit is not None:
                    return copy.deepcopy(hit)
        metadata = self._extract(file_path, desired_keys, known_shape)
        if mem_key is not None:
            stored = copy.deepcopy(metadata)
            with _MEMORY_CACHE_LOCK:
                _MEMORY_CACHE[mem_key] = stored
                while len(_MEMORY_CACHE) > MEMORY_CACHE_ENTRIES:
                    _MEMORY_CACHE.popitem(last=False)
        return metadata

    def _extract(self, file_path: str, desired_keys: Optional[List[str]],
                 known_shape: Optional[Tuple[int, int]]) -> Dict[str, Any]:
        """extract_from_file without the in-memory cache: on-disk cache first, then the file."""
        entry = self._read_disk_cache(file_path) if self.cache_dir else None
        if entry is not None:
            fields, missing = entry['fields'], set(entry['missing'])
            if desired_keys:
                if entry['full'] or all(k in fields or k in missing for k in desired_keys):
                    keys_not_found = [k for k in desired_keys if k not in fields]
                    if keys_not_found:
                        _warn("metadata", f"desired keys not found in cached metadata: {keys_not_found}",
                              "check the key names (modisp.metadata.available_metadata_fields()).", MetadataWarning)
                    return {k: fields[k] for k in desired_keys if k in fields}
            elif entry['full']:
                return dict(fields)

        known_fields = None
        if known_shape is not None:
            known_fields = {
                'original_height': int(known_shape[0]),
                'original_width': int(known_shape[1]),
            }

        dng = DNGFile(file_path, known_fields=known_fields)

        if desired_keys:
            metadata: Dict[str, Any] = {}
            keys_not_found = []
            for key in desired_keys:
                if key in dng:
                    metadata[key] = dng.get(key)
                else:
                    keys_not_found.append(key)
            if keys_not_found:
                _warn("metadata", f"desired keys are not extractable metadata fields: {keys_not_found}",
                      "see modisp.metadata.available_metadata_fields() for options.", MetadataWarning)
            if self.cache_dir:
                # partial entries are marked as such, so a later full request is not served a subset
                merged = dict(entry['fields']) if entry is not None else {}
                merged.update(metadata)
                missing = set(entry['missing']) if entry is not None else set()
                self._write_disk_cache(file_path, merged, (missing | set(keys_not_found)) - set(merged),
                                       full=entry is not None and entry['full'])
            return metadata

        metadata = dng.dump()

        if self.cache_dir:
            self._write_disk_cache(file_path, metadata, set(), full=True)

        return metadata

    def _read_disk_cache(self, file_path: str) -> Optional[Dict[str, Any]]:
        """The on-disk entry for file_path as {'fields', 'missing', 'full'}, or None (absent or stale)."""
        cache_path = self._get_cache_path(file_path)
        if not cache_path.exists():
            return None
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
        except Exception as e:
            _warn("metadata", f"failed to load cached metadata from {cache_path} ({e})", "delete the file to rebuild it.", MetadataWarning)
            return None
        if isinstance(cached, dict) and _DISK_TAG in cached and cached[_DISK_TAG] != _DISK_VERSION:
            return None
        if isinstance(cached, dict) and cached.get(_DISK_TAG) == _DISK_VERSION:
            stat = cached.get('stat')
            if stat is not None and tuple(stat) != _file_stat(file_path):
                return None                         # the file changed since
            return {'fields': cached['fields'], 'missing': cached.get('missing', ()),
                    'full': bool(cached.get('full'))}
        return {'fields': cached, 'missing': (), 'full': True}

    def _write_disk_cache(self, file_path: str, fields: Dict[str, Any], missing, full: bool) -> None:
        """Write the entry atomically (other threads and processes may read the same file)."""
        cache_path = self._get_cache_path(file_path)
        entry = {_DISK_TAG: _DISK_VERSION, 'stat': _file_stat(file_path), 'fields': fields,
                 'missing': sorted(missing), 'full': full}
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, 'wb') as f:
                pickle.dump(entry, f)
            os.replace(tmp, cache_path)
        except Exception as e:
            _warn("metadata", f"failed to save metadata to the cache at {cache_path} ({e})", "check the directory is writable.", MetadataWarning)
            try:
                os.remove(tmp)
            except OSError:
                pass

    def extract_from_files(
        self,
        file_paths: List[str],
        desired_keys: Optional[List[str]] = None,
        num_workers: Optional[int] = None,
        known_shapes: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Metadata dicts of several DNG files, in input order, extracted in parallel.

        Args:
            file_paths: DNG paths.
            desired_keys: see extract_from_file.
            num_workers: worker threads. None is min(n_files, cpu_count, 8); 1 is sequential.
            known_shapes: per-file ``known_shape`` (see extract_from_file).
        """
        workers = resolve_num_workers(num_workers, len(file_paths))

        def shape_for(i):
            if known_shapes is None or i >= len(known_shapes):
                return None
            return known_shapes[i]

        if workers == 1:
            return [self.extract_from_file(p, desired_keys, shape_for(i))
                    for i, p in enumerate(file_paths)]

        from ..runtime import bind_context
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(
                bind_context(lambda ip: self.extract_from_file(ip[1], desired_keys, shape_for(ip[0]))),
                enumerate(file_paths),
            ))

    def normalize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Rename alternative keys (see ``METADATA_MAPPING``) to the standard ones, in place.

        Not called automatically.
        """
        for standard_key in self.METADATA_MAPPING:
            for possible_key in self.METADATA_MAPPING[standard_key]:
                if possible_key in metadata:
                    metadata[standard_key] = metadata[possible_key]
                    del metadata[possible_key]
                    break

        return metadata

    def _get_cache_path(self, file_path: str) -> Path:
        """Cache file path for a DNG file."""
        import hashlib
        filename = Path(file_path).stem
        # stable across processes (builtin hash() is salted per interpreter run)
        file_hash = hashlib.md5(str(file_path).encode('utf-8')).hexdigest()[:8]
        return self.cache_dir / f"{filename}_{file_hash}_metadata.pkl"
