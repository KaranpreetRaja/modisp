"""BigTIFF IFD tree rewritten as a classic TIFF in memory (tags and values unchanged, pixel data not
copied), for readers that only know classic TIFF such as exifread.
"""

import io
import struct
from typing import Dict, List, Optional, Tuple

# Tags whose values are IFD offsets.
_POINTER_TAGS = (330, 34665, 34853, 40965)

# Size in bytes of each TIFF type; BigTIFF adds 16 (LONG8), 17 (SLONG8), 18 (IFD8).
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4,
              16: 8, 17: 8, 18: 8}


def is_bigtiff_header(head: bytes) -> bool:
    """Whether the first 4 bytes are a BigTIFF header (byte order, version 43)."""
    if len(head) < 4 or head[:2] not in (b'II', b'MM'):
        return False
    return struct.unpack(('<' if head[:2] == b'II' else '>') + 'H', head[2:4])[0] == 43


def is_bigtiff(path: str) -> bool:
    with open(path, 'rb') as f:
        return is_bigtiff_header(f.read(4))


def classic_tiff_stream(path: str) -> Optional[io.BytesIO]:
    """The IFD tree as an in-memory classic TIFF, or None when the file is not BigTIFF."""
    if not is_bigtiff(path):
        return None
    with open(path, 'rb') as f:
        data = f.read()
    bo = '<' if data[:2] == b'II' else '>'

    def u(fmt: str, off: int):
        return struct.unpack_from(bo + fmt, data, off)[0]

    # Read every IFD: {offset: (entries, next)} with entries [(tag, type, count, raw value bytes)].
    ifds: Dict[int, Tuple[List[Tuple[int, int, int, bytes]], int]] = {}
    todo = [u('Q', 8)]
    while todo:
        off = todo.pop()
        if off == 0 or off in ifds or off + 8 > len(data):
            continue
        n = u('Q', off)
        entries = []
        for k in range(n):
            e = off + 8 + 20 * k
            tag, typ, count = u('H', e), u('H', e + 2), u('Q', e + 4)
            size = _TYPE_SIZE.get(typ, 0) * count
            if size <= 8:
                raw = data[e + 12:e + 12 + size]
            else:
                p = u('Q', e + 12)
                raw = data[p:p + size]
            entries.append((tag, typ, count, raw))
            if tag in _POINTER_TAGS:
                todo.extend(_ints(raw, typ, count, bo))
        nxt = u('Q', off + 8 + 20 * n)
        ifds[off] = (entries, nxt)
        todo.append(nxt)

    # Lay the IFDs out: header (8), then each IFD followed by its value data.
    order = sorted(ifds)
    new_off: Dict[int, int] = {}
    pos = 8
    for off in order:
        entries, _ = ifds[off]
        new_off[off] = pos
        pos += 2 + 12 * len(entries) + 4
        for tag, typ, count, raw in entries:
            size = len(_classic_value(raw, typ, count, bo, {}))
            if size > 4:
                pos += size + (size & 1)
    out = bytearray(pos)
    out[:8] = (b'II' if bo == '<' else b'MM') + struct.pack(bo + 'HI', 42, new_off.get(u('Q', 8), 0))
    for off in order:
        entries, nxt = ifds[off]
        p = new_off[off]
        struct.pack_into(bo + 'H', out, p, len(entries))
        data_pos = p + 2 + 12 * len(entries) + 4
        for k, (tag, typ, count, raw) in enumerate(entries):
            value = _classic_value(raw, typ, count, bo, new_off if tag in _POINTER_TAGS else {})
            ctype = {16: 4, 17: 9, 18: 13}.get(typ, typ)
            e = p + 2 + 12 * k
            struct.pack_into(bo + 'HHI', out, e, tag, ctype, count)
            if len(value) <= 4:
                out[e + 8:e + 8 + len(value)] = value
            else:
                struct.pack_into(bo + 'I', out, e + 8, data_pos)
                out[data_pos:data_pos + len(value)] = value
                data_pos += len(value) + (len(value) & 1)
        struct.pack_into(bo + 'I', out, p + 2 + 12 * len(entries), new_off.get(nxt, 0))
    return io.BytesIO(bytes(out))


def _ints(raw: bytes, typ: int, count: int, bo: str) -> List[int]:
    code = {3: 'H', 4: 'I', 13: 'I', 16: 'Q', 18: 'Q'}.get(typ)
    if code is None:
        return []
    return list(struct.unpack(bo + code * count, raw[:struct.calcsize(code) * count]))


def _classic_value(raw: bytes, typ: int, count: int, bo: str, remap: Dict[int, int]) -> bytes:
    """A value in classic TIFF types: 8-byte integers become 4-byte, IFD offsets remapped."""
    if remap:
        return struct.pack(bo + 'I' * count, *[remap.get(v, 0) for v in _ints(raw, typ, count, bo)])
    if typ in (16, 17, 18):
        vals = struct.unpack(bo + ('q' if typ == 17 else 'Q') * count, raw)
        return struct.pack(bo + ('i' if typ == 17 else 'I') * count,
                           *[max(-2 ** 31, min(v, 2 ** 31 - 1)) if typ == 17 else v & 0xFFFFFFFF for v in vals])
    return raw
