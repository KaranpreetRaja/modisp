"""Lazy DNG metadata access.

DNGFile computes metadata fields on demand, following the dependency tree in
modisp.metadata.fields:

    dng = DNGFile("image.dng")
    neutral = dng.get("as_shot_neutral")        # only this field and its prerequisites
    values = dng.get_many(["black_level", "white_level", "cfa_pattern"])
    metadata = dng.dump()                       # every field
    DNGFile.available_fields()                  # names and descriptions, computes nothing

The EXIF structures (``tags``/``ifds``) are parsed once on first field access. The raw image is
decoded only if a requested field needs it (``original_height`` / ``original_width``). Computed
values are cached on the instance.
"""

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .fields import (
    FIELD_REGISTRY,
    DUMP_FIELD_ORDER,
    available_metadata_fields,
    field_dependencies,
    resolve_requirements,
)

_MISSING = object()


class DNGFile:
    """Lazy, dependency-aware metadata accessor for one DNG file.

    Thread-safe: the EXIF parses happen once, each FieldSpec computes behind its own lock (a
    second thread asking for the same field or a sibling waits for the first result), and the
    cycle guard is per thread.
    """

    def __init__(self, path: Union[str, Path],
                 known_fields: Optional[Dict[str, Any]] = None):
        """
        Args:
            path: DNG file path.
            known_fields: values seeded into the cache. The pipeline passes
                ``original_height``/``original_width`` from its own raw decode, which
                avoids a second decode.
        """
        self.path = str(path)
        self._tags = None
        self._ifds = None
        self._cache: Dict[str, Any] = dict(known_fields) if known_fields else {}
        self._lock = threading.RLock()      # guards _cache, _field_locks, EXIF parses
        self._field_locks: Dict[tuple, threading.RLock] = {}  # one per FieldSpec
        self._local = threading.local()     # per-thread cycle guard
        self._raw_info = None

    def _spec_lock(self, spec) -> threading.RLock:
        """Lock for one FieldSpec, keyed by ``spec.provides`` (FieldSpec is unhashable).
        """
        key = spec.provides
        with self._lock:
            lock = self._field_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._field_locks[key] = lock
            return lock

    @property
    def _computing(self) -> set:
        """Fields this thread is computing (cycle guard); per thread so threads do not see each other's cycles.
        """
        computing = getattr(self._local, 'computing', None)
        if computing is None:
            computing = set()
            self._local.computing = computing
        return computing

    @property
    def tags(self):
        """Name-keyed EXIF tags (exifread), parsed on first access."""
        if self._tags is None:
            with self._lock:
                # re-check under the lock so concurrent first accesses parse once
                if self._tags is None:
                    import exifread
                    from .exif.bigtiff import classic_tiff_stream, is_bigtiff_header
                    from .exif.parser import check_ifd_chain
                    with open(self.path, 'rb') as f:
                        check_ifd_chain(f, self.path)
                        if is_bigtiff_header(f.read(4)):
                            # exifread reads classic TIFF only; give it the IFD tree in classic form
                            self._tags = exifread.process_file(classic_tiff_stream(self.path))
                        else:
                            f.seek(0)
                            self._tags = exifread.process_file(f)
        return self._tags

    @property
    def ifds(self):
        """Tag-number-keyed IFDs (manual parser), parsed on first access."""
        if self._ifds is None:
            with self._lock:
                if self._ifds is None:
                    from .exif.parser import parse_exif
                    self._ifds = parse_exif(self.path, verbose=False)
        return self._ifds

    def parse_exif_structures(self) -> None:
        """Parse ``tags`` and ``ifds`` now.

        Every field depends on them, so call this before computing fields on several threads.
        """
        self.tags
        self.ifds

    def raw_info(self) -> Dict[str, Any]:
        """dng_raw.peek_raw_info(path), read once per file."""
        with self._lock:
            if self._raw_info is None:
                from .dng_raw import peek_raw_info
                self._raw_info = peek_raw_info(self.path)
            return self._raw_info

    def get(self, name: str, default: Any = _MISSING) -> Any:
        """Value of a metadata field, computed on first use.

        Only the field's prerequisites are computed: ``get("as_shot_neutral")`` parses the EXIF
        structures but never decodes the raw or solves the white point.

        Args:
            name: field name (see :meth:`available_fields`).
            default: returned instead of raising for an unknown field.

        Raises:
            KeyError: unknown field and no default.
        """
        if name in self._cache:
            return self._cache[name]

        spec = FIELD_REGISTRY.get(name)
        if spec is None:
            if default is not _MISSING:
                return default
            raise KeyError(
                f"Unknown metadata field: '{name}'. "
                f"See DNGFile.available_fields() for options."
            )

        with self._spec_lock(spec):
            # another thread may have computed it (or a sibling) while we waited
            if name in self._cache:
                return self._cache[name]

            computing = self._computing
            if name in computing:
                raise RuntimeError(f"Circular metadata field dependency involving '{name}'")

            computing.add(name)
            try:
                for dep in spec.requires:
                    self.get(dep)
                result = spec.compute(self)
            finally:
                computing.discard(name)

            with self._lock:
                for key, value in result.items():
                    self._cache.setdefault(key, value)
            return self._cache[name]

    def get_many(self, names: Sequence[str]) -> Dict[str, Any]:
        """Compute several fields; returns ``{name: value}`` in request order."""
        return {name: self.get(name) for name in names}

    def dump(self, include_internal: bool = False) -> Dict[str, Any]:
        """Every registered field, computed, in ``DUMP_FIELD_ORDER`` (then any others)."""
        result: Dict[str, Any] = {}
        for name in DUMP_FIELD_ORDER:
            result[name] = self.get(name)
        # fields not in the canonical order
        for name, spec in FIELD_REGISTRY.items():
            if name in result:
                continue
            if spec.internal and not include_internal:
                continue
            result[name] = self.get(name)
        return result

    @staticmethod
    def available_fields(include_internal: bool = False) -> Dict[str, str]:
        """All extractable field names -> descriptions. Computes nothing."""
        return available_metadata_fields(include_internal=include_internal)

    @staticmethod
    def field_dependencies(name: str):
        """Direct prerequisites of a field."""
        return field_dependencies(name)

    def computed_fields(self) -> List[str]:
        """Field names computed (cached) so far on this instance."""
        return list(self._cache.keys())

    def __contains__(self, name: str) -> bool:
        return name in FIELD_REGISTRY

    def __repr__(self) -> str:
        return f"DNGFile('{self.path}', computed={len(self._cache)} fields)"


def extract_metadata(path: Union[str, Path],
                     keys: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Metadata dict of a DNG: only ``keys`` (plus prerequisites), or a full dump if None."""
    dng = DNGFile(path)
    if keys is None:
        return dng.dump()
    return dng.get_many(keys)


def dump_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """Every metadata field of a DNG."""
    return DNGFile(path).dump()
