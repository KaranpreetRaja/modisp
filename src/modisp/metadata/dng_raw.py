"""Python-native DNG raw reader (tifffile for IFD parsing, imagecodecs for JPEG decode).

Returns the ActiveArea-cropped raw.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np

# PhotometricInterpretation values of a raw image.
_PHOTOMETRIC_CFA = 32803         # Color Filter Array (Bayer / X-Trans)
_PHOTOMETRIC_LINEAR_RAW = 34892  # LinearRaw (already-demosaiced RGB)
_SF_ENHANCED_IMAGE = 16  # NewSubFileType of an enhanced image
_COMPRESSION_LOSSY_JPEG = 34892  # DNG lossy JPEG
_RAW_PHOTOMETRICS = frozenset({_PHOTOMETRIC_CFA, _PHOTOMETRIC_LINEAR_RAW})

# TIFF/DNG tag ids.
_TAG_ACTIVE_AREA = 50829


class DngReadError(RuntimeError):
    """Raised when the DNG raw image cannot be read by this reader."""


def _require_deps():
    try:
        import tifffile  # noqa: F401
        import imagecodecs  # noqa: F401
    except ImportError as e:  # pragma: no cover - environment dependent
        raise DngReadError(
            "The Python DNG raw fallback needs 'tifffile' and 'imagecodecs' "
            f"(pip install tifffile imagecodecs). Missing: {e.name}"
        ) from e


def _select_raw_page(tif):
    """The CFA/LinearRaw page the DNG SDK renders, or None.

    The main IFD is usually a small preview and the raw lives in a SubIFD, so every
    ``tifffile.series`` first page is scanned.
    """
    from .exif.parser import check_ifd_chain
    check_ifd_chain(tif.filehandle, getattr(tif.filehandle, "name", ""))
    best = None
    best_area = -1
    try:
        candidates = [series.pages[0] for series in tif.series]
    except Exception:
        # A corrupt trailing IFD aborts tifffile's series scan but the DNG SDK ignores it;
        # walk the IFDs directly.
        candidates = _readable_pages(tif)
    # The DNG SDK renders an enhanced image (NewSubFileType 16) instead of the raw when one
    # exists (see exif.parser.prefer_enhanced_ifd).
    for page in candidates:
        tag = page.tags.get(254) if page is not None else None
        if tag is not None and int(tag.value) == _SF_ENHANCED_IMAGE:
            return page
    fallback = None
    fallback_area = -1
    for page in candidates:
        if page is None:
            continue
        try:
            photo = int(page.photometric)
        except Exception:
            continue
        if photo not in _RAW_PHOTOMETRICS:
            continue
        area = int(page.shape[0]) * int(page.shape[1])
        if area <= 0:
            continue  # empty raw page (ImageWidth or ImageLength 0)
        # NewSubfileType bit 0 = reduced-resolution image. The SDK renders the main image
        # (NewSubfileType 0), which is not always the largest raw page.
        # Same rule as exif.opcodes._find_raw_ifd.
        tag = page.tags.get(254)
        reduced = bool(int(tag.value) & 1) if tag is not None else False
        if reduced:
            if area > fallback_area:
                fallback, fallback_area = page, area
        elif area > best_area:
            best, best_area = page, area
    return best if best is not None else fallback


def _readable_pages(tif):
    """Every readable IFD and SubIFD page, skipping corrupt ones."""
    pages = []
    i = 0
    while True:
        try:
            page = tif.pages.get(i)
        except Exception:
            break
        if page is None:
            break
        pages.append(page)
        try:
            pages.extend(p for p in (page.pages or []) if p is not None)
        except Exception:
            pass
        i += 1
    return pages


def _active_area(page) -> Optional[Tuple[int, int, int, int]]:
    """ActiveArea (top, left, bottom, right) for the raw page, if tagged."""
    tags = getattr(page, "tags", None)
    if tags is None:
        return None
    tag = tags.get(_TAG_ACTIVE_AREA)
    if tag is None:
        return None
    v = tag.value
    try:
        t, l, b, r = (int(x) for x in v)
        return t, l, b, r
    except (TypeError, ValueError):
        return None


# Floating-point predictors (TIFF Tech Note 3 / DNG 1.4): 3, and the DNG X2 / X4 variants
# that difference every 2nd / 4th sample. Value is the sample stride multiplier.
_FP_PREDICTORS = {3: 1, 34894: 2, 34895: 4}


def _needs_fp24_decoder(page) -> bool:
    """24-bit float raws (HDRMerge), which tifffile cannot un-predict."""
    try:
        return (int(page.sampleformat) == 3 and int(page.bitspersample) == 24
                and int(page.compression) in (1, 8, 32946))
    except (TypeError, ValueError):
        return False


def _fp24_to_float32(b0: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """1 sign, 7 exponent (bias 63), 16 mantissa bits."""
    sign = (b0.astype(np.uint32) >> 7) & 1
    exponent = (b0 & 0x7F).astype(np.int32)
    mantissa = (b1.astype(np.int32) << 8) | b2.astype(np.int32)
    out = (sign << 31) | ((exponent + 64).astype(np.uint32) << 23) | (mantissa.astype(np.uint32) << 7)

    zero = (exponent == 0) & (mantissa == 0)
    out[zero] = sign[zero] << 31
    denorm = (exponent == 0) & (mantissa != 0)
    if denorm.any():
        m = mantissa[denorm]
        shift = 17 - np.floor(np.log2(m)).astype(np.int32)     # until bit 16 is set
        m = (m << shift) & ~0x10000
        e = 1 - shift
        out[denorm] = (sign[denorm] << 31) | ((e + 64).astype(np.uint32) << 23) | (m.astype(np.uint32) << 7)
    special = exponent == 127
    if special.any():
        inf = special & (mantissa == 0)
        # Infinity -> largest 24-bit value, NaN -> 0 (as the SDK).
        out[inf] = (sign[inf] << 31) | np.uint32((0x7E + 128 - 64) << 23) | np.uint32(0xFFFF << 7)
        out[special & (mantissa != 0)] = 0
    return out.view(np.float32)


def _decode_fp24_block(data: bytes, rows: int, cols: int, spp: int, predictor: int,
                       byteorder: str = '>') -> np.ndarray:
    """One strip/tile of FP24 as float32 (rows, cols, spp).

    As DecodeFPDelta: per row, bytes are delta-coded with stride ``spp * xFactor`` and stored
    as 3 byte planes (MSB first). Without an FP predictor the 3-byte samples follow the file
    byte order.
    """
    row_bytes = cols * spp * 3
    buf = np.frombuffer(data, np.uint8)[:rows * row_bytes].reshape(rows, row_bytes)
    if predictor in _FP_PREDICTORS:
        stride = spp * _FP_PREDICTORS[predictor]
        buf = buf.reshape(rows, row_bytes // stride, stride)
        buf = np.cumsum(buf, axis=1, dtype=np.uint8).reshape(rows, row_bytes)
        planes = buf.reshape(rows, 3, cols * spp)                      # byte planes
        b0, b1, b2 = planes[:, 0], planes[:, 1], planes[:, 2]
    else:
        trip = buf.reshape(rows, cols * spp, 3)
        if byteorder == '<':
            trip = trip[..., ::-1]
        b0, b1, b2 = trip[..., 0], trip[..., 1], trip[..., 2]
    return _fp24_to_float32(b0, b1, b2).reshape(rows, cols, spp)


def _read_fp24_page(tif, page) -> np.ndarray:
    """Decode a 24-bit floating-point raw page (strips or tiles, none/deflate)."""
    import zlib

    H, W = int(page.imagelength), int(page.imagewidth)
    spp = int(page.samplesperpixel)
    predictor = int(page.predictor)
    if page.is_tiled:
        th, tw = int(page.tilelength), int(page.tilewidth)
    else:
        th, tw = int(page.rowsperstrip or H), W
    out = np.zeros((H, W, spp), np.float32)
    fh = tif.filehandle
    across = -(-W // tw)
    for k, (off, cnt) in enumerate(zip(page.dataoffsets, page.databytecounts)):
        fh.seek(off)
        data = fh.read(cnt)
        if int(page.compression) != 1:
            data = zlib.decompress(data)
        r0, c0 = (k // across) * th, (k % across) * tw
        rows = min(th, H - r0) if not page.is_tiled else th
        block = _decode_fp24_block(data, rows, tw, spp, predictor, tif.byteorder)
        h, w = min(th, H - r0), min(tw, W - c0)
        out[r0:r0 + h, c0:c0 + w] = block[:h, :w]
    return out[:, :, 0] if spp == 1 else out


# Lossless JPEG "Bug16": encoders of DNG < 1.1 write 16 extra bits after an SSSS=16
# difference, and the DNG SDK decodes the main image that way when DNGVersion < 1.1. libjpeg
# follows the JPEG spec (no extra bits) and loses sync at the first such symbol. Only segments whose Huffman tables contain SSSS=16 can differ; those are re-decoded
# here, the rest keep the libjpeg result.
_TAG_DNG_VERSION = 50706


def _needs_bug16_decoder(tif, page) -> bool:
    try:
        v = tif.pages[0].tags.get(_TAG_DNG_VERSION)
        return (v is not None and tuple(v.value) < (1, 1, 0, 0)
                and int(page.compression) == 7)
    except (TypeError, ValueError):
        return False


def _ljpeg_header(data: bytes) -> Optional[dict]:
    """SOF3 / DHT / DRI / SOS fields of a lossless JPEG segment, or None."""
    h = {'dht': {}, 'ri': 0}
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        n = int.from_bytes(data[i + 2:i + 4], 'big')
        seg = data[i + 4:i + 2 + n]
        if m == 0xC3:
            h.update(P=seg[0], Y=int.from_bytes(seg[1:3], 'big'),
                     X=int.from_bytes(seg[3:5], 'big'), Nf=seg[5])
        elif m == 0xC4:
            j = 0
            while j < len(seg):
                counts = list(seg[j + 1:j + 17])
                k = sum(counts)
                h['dht'][seg[j] & 15] = (counts, list(seg[j + 17:j + 17 + k]))
                j += 17 + k
        elif m == 0xDD:
            h['ri'] = int.from_bytes(seg[0:2], 'big')
        elif m == 0xDA:
            ns = seg[0]
            h['tables'] = [seg[2 + 2 * k] >> 4 for k in range(ns)]
            h['pred'] = seg[1 + 2 * ns]
            h['pt'] = seg[3 + 2 * ns] & 15
            h['scan'] = i + 2 + n
            return h if 'P' in h and ns == h['Nf'] else None
        i += 2 + n
    return None


def _ljpeg_uses_ssss16(data: bytes) -> bool:
    h = _ljpeg_header(data)
    return h is not None and any(16 in vals for _, vals in h['dht'].values())


def _decode_ljpeg_bug16(data: bytes) -> Optional[np.ndarray]:
    """One lossless JPEG segment decoded with the Bug16 rule, as (Y, X * Nf) uint16.

    None for layouts not covered (restart markers, point transform); those keep the libjpeg result.
    """
    h = _ljpeg_header(data)
    if h is None or h['ri'] or h['pt'] or any(t not in h['dht'] for t in h['tables']):
        return None
    P, Y, X, nf, pred = h['P'], h['Y'], h['X'], h['Nf'], h['pred']

    # Entropy-coded bytes up to the next marker, with 0xFF00 stuffing removed.
    raw = np.frombuffer(data, np.uint8, offset=h['scan'])
    ff = np.flatnonzero(raw[:-1] == 0xFF)
    marker = ff[raw[ff + 1] != 0]
    end = int(marker[0]) if len(marker) else len(raw)
    buf = np.delete(raw[:end], ff[(raw[ff + 1] == 0) & (ff < end)] + 1)
    # 64-bit big-endian window at every byte; a symbol needs at most 7 (bit offset) + 16 (code)
    # + 16 (difference bits) = 39 bits.
    pad = np.concatenate([buf, np.zeros(16, np.uint8)])
    win = np.zeros(len(buf) + 8, np.uint64)
    for k in range(8):
        win = (win << np.uint64(8)) | pad[k:k + len(win)].astype(np.uint64)
    win = win.tolist()

    # Per-table 16-bit lookup: (code length << 8) | SSSS, -1 for no code.
    luts = {}
    for t, (counts, vals) in h['dht'].items():
        lut = np.full(1 << 16, -1, np.int64)
        code = k = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                lut[code << (16 - length):(code + 1) << (16 - length)] = (length << 8) | vals[k]
                code += 1
                k += 1
            code <<= 1
        luts[t] = lut.tolist()
    comp_luts = [luts[t] for t in h['tables']]

    n = Y * X * nf
    diffs = [0] * n
    pos = 0
    for i in range(n):
        w = win[pos >> 3]
        sh = pos & 7
        e = comp_luts[i % nf][(w >> (48 - sh)) & 0xFFFF]
        if e < 0:
            raise DngReadError("Invalid Huffman code in lossless JPEG data")
        length, s = e >> 8, e & 0xFF
        if s:
            v = (w >> (64 - sh - length - s)) & ((1 << s) - 1)
            # HuffExtend; for s == 16 this is the Bug16 path (16 bits read).
            diffs[i] = v if v >= (1 << (s - 1)) else v - (1 << s) + 1
        pos += length + s

    d = np.asarray(diffs, np.int64).reshape(Y, X, nf)
    init = 1 << (P - 1)
    if pred == 1:
        # Row 0 predicts from the left; column 0 of later rows from above.
        col0 = init + np.cumsum(d[:, 0, :], axis=0)
        out = col0[:, None, :] + np.concatenate(
            [np.zeros((Y, 1, nf), np.int64), np.cumsum(d[:, 1:, :], axis=1)], axis=1)
    else:
        out = np.zeros((Y, X, nf), np.int64)
        for y in range(Y):
            for x in range(X):
                for c in range(nf):
                    if y == 0:
                        p = init if x == 0 else out[0, x - 1, c]
                    elif x == 0:
                        p = out[y - 1, 0, c]
                    else:
                        a, b, cc = int(out[y, x - 1, c]), int(out[y - 1, x, c]), int(out[y - 1, x - 1, c])
                        p = {2: b, 3: cc, 4: a + b - cc, 5: a + ((b - cc) >> 1),
                             6: b + ((a - cc) >> 1), 7: (a + b) >> 1}.get(pred, a)
                    out[y, x, c] = (p + d[y, x, c]) & 0xFFFF
    return (out & 0xFFFF).astype(np.uint16).reshape(Y, X * nf)


def _patch_bug16_segments(tif, page, raw: np.ndarray) -> np.ndarray:
    """Re-decode the segments libjpeg gets wrong under the Bug16 rule."""
    H, W = int(page.imagelength), int(page.imagewidth)
    spp = int(page.samplesperpixel)
    if page.is_tiled:
        th, tw = int(page.tilelength), int(page.tilewidth)
    else:
        th, tw = int(page.rowsperstrip or H), W
    across = -(-W // tw)
    fh = tif.filehandle
    out = raw if raw.flags.writeable else raw.copy()
    view = out.reshape(H, W, spp)
    for k, (off, cnt) in enumerate(zip(page.dataoffsets, page.databytecounts)):
        fh.seek(off)
        data = fh.read(cnt)
        if not _ljpeg_uses_ssss16(data):
            continue
        block = _decode_ljpeg_bug16(data)
        r0, c0 = (k // across) * th, (k % across) * tw
        rows = th if page.is_tiled else min(th, H - r0)
        if block is None or block.size != rows * tw * spp:
            continue
        block = block.reshape(rows, tw, spp)
        h, w = min(rows, H - r0), min(tw, W - c0)
        view[r0:r0 + h, c0:c0 + w] = block[:h, :w]
    return out


def _read_lossy_jpeg_page(tif, page) -> Optional[np.ndarray]:
    """Lossy-JPEG (Compression 34892) page decoded like the DNG SDK's libjpeg 9c.

    libjpeg-turbo (imagecodecs) upsamples 4:2:0 chroma differently (see jpeg9.py).
    None if any tile is unsupported by jpeg9; the caller then falls back to tifffile.
    """
    from . import jpeg9
    H, W = int(page.imagelength), int(page.imagewidth)
    spp = int(page.samplesperpixel)
    if page.is_tiled:
        th, tw = int(page.tilelength), int(page.tilewidth)
    else:
        th, tw = int(page.rowsperstrip or H), W
    across = -(-W // tw)
    out = np.zeros((H, W, spp), np.uint8)
    fh = tif.filehandle
    for k, (off, cnt) in enumerate(zip(page.dataoffsets, page.databytecounts)):
        fh.seek(off)
        block = jpeg9.decode(fh.read(cnt), page.jpegtables)
        if block is None:
            return None
        block = block.reshape(block.shape[0], block.shape[1], -1)
        if block.shape[2] != spp:
            return None
        r0, c0 = (k // across) * th, (k % across) * tw
        h, w = min(block.shape[0], H - r0), min(block.shape[1], W - c0)
        out[r0:r0 + h, c0:c0 + w] = block[:h, :w]
    return out.reshape(page.shape)


def _decode_raw_page(tif, page, maxworkers: Optional[int] = None) -> np.ndarray:
    """The full raw page (before the ActiveArea crop), decoded as the DNG SDK does."""
    if _needs_fp24_decoder(page):
        return _read_fp24_page(tif, page)
    if int(page.compression) == _COMPRESSION_LOSSY_JPEG and int(page.bitspersample) == 8:
        raw = _read_lossy_jpeg_page(tif, page)
        if raw is not None:
            return raw
    raw = page.asarray() if maxworkers is None else page.asarray(maxworkers=maxworkers)
    if _needs_bug16_decoder(tif, page):
        raw = _patch_bug16_segments(tif, page, raw)
    return raw


def decode_workers_for(outer_workers: int) -> int:
    """Thread budget for one ``page.asarray()`` when ``outer_workers`` callers run concurrently."""
    cpus = os.cpu_count() or 1
    if outer_workers <= 1:
        return max(1, cpus)
    return max(2, cpus // outer_workers)


def read_raw_visible(path: str, maxworkers: Optional[int] = None) -> np.ndarray:
    """Read a DNG's active-area raw image as a numpy array.

    Args:
        path: DNG file path.
        maxworkers: threads for the tile/strip decode in ``page.asarray()``; None keeps
            tifffile's default. Use :func:`decode_workers_for` when the caller has its own pool.

    Returns:
        uint16/float array, (H, W) for single-plane CFA or (H, W, C) for multi-plane
        LinearRaw, cropped to the ActiveArea.

    Raises:
        DngReadError: no readable raw page, or missing dependencies.
    """
    _require_deps()
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                raise DngReadError(
                    f"No CFA/LinearRaw image found in DNG: {path}"
                )
            raw = _decode_raw_page(tif, page, maxworkers)
            area = _active_area(page)
    except DngReadError:
        raise
    except Exception as e:
        raise DngReadError(f"Failed to read raw from {path}: {e}") from e

    if area is not None:
        t, l, b, r = area
        if 0 <= t < b <= raw.shape[0] and 0 <= l < r <= raw.shape[1]:
            raw = raw[t:b, l:r]

    # Copy only if the crop broke contiguity.
    if raw.flags['C_CONTIGUOUS']:
        return raw
    return np.ascontiguousarray(raw)


def read_raw_windows(path: str, windows: Sequence[Tuple[int, int, int, int]]) -> list:
    """Read (top, left, height, width) windows of a DNG's active-area raw.

    Equal to slicing ``read_raw_visible``, but decodes only the tiles or strips the windows
    touch, each once. Pages needing the FP24 or Bug16 decoders are decoded whole and sliced.
    """
    _require_deps()
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                raise DngReadError(f"No CFA/LinearRaw image found in DNG: {path}")
            area = _active_area(page)
            H, W = int(page.shape[0]), int(page.shape[1])
            t0, l0, vh, vw = 0, 0, H, W
            if area is not None and 0 <= area[0] < area[2] <= H and 0 <= area[1] < area[3] <= W:
                t0, l0, vh, vw = area[0], area[1], area[2] - area[0], area[3] - area[1]
            for t, l, h, w in windows:
                if h <= 0 or w <= 0 or t < 0 or l < 0 or t + h > vh or l + w > vw:
                    raise DngReadError(f"window {(t, l, h, w)} is outside the {vh}×{vw} image")
            shifted = [(t + t0, l + l0, h, w) for t, l, h, w in windows]
            out = None
            if not (_needs_fp24_decoder(page) or _needs_bug16_decoder(tif, page)):
                out = _read_segments(tif, page, shifted)
            if out is None:
                raw = _decode_raw_page(tif, page)
                out = [np.array(raw[t:t + h, l:l + w]) for t, l, h, w in shifted]
            return out
    except DngReadError:
        raise
    except Exception as e:
        raise DngReadError(f"Failed to read raw from {path}: {e}") from e


def _read_segments(tif, page, windows) -> Optional[list]:
    """Windows (page coordinates) copied out of the tiles/strips they touch.

    None for layouts not covered (planar, unsupported lossy tile); the caller decodes the whole page.
    """
    H, W = int(page.shape[0]), int(page.shape[1])
    if page.is_tiled:
        th, tw = int(page.tilelength), int(page.tilewidth)
    else:
        th, tw = int(page.rowsperstrip or H), W
    across = -(-W // tw)
    spp = int(page.samplesperpixel)
    planar = page.keyframe.planarconfig == 2 and spp > 1
    if planar:
        return None

    wanted = {}
    for t, l, h, w in windows:
        for row in range(t // th, (t + h - 1) // th + 1):
            for col in range(l // tw, (l + w - 1) // tw + 1):
                wanted[row * across + col] = None

    fh = tif.filehandle
    decode = page.decode
    tables = page.jpegtables
    lossy = int(page.compression) == _COMPRESSION_LOSSY_JPEG and int(page.bitspersample) == 8
    for k in sorted(wanted):
        fh.seek(page.dataoffsets[k])
        data = fh.read(page.databytecounts[k])
        if lossy:
            from . import jpeg9
            block = jpeg9.decode(data, tables)
            if block is None:
                return None
        else:
            block = decode(data, k, jpegtables=tables)[0]
            block = block[0] if block.ndim == 4 else block    # tifffile's depth axis
        wanted[k] = block[:, :, None] if block.ndim == 2 else block

    out = []
    dtype = next(iter(wanted.values())).dtype
    for t, l, h, w in windows:
        shape = (h, w) if spp == 1 else (h, w, spp)
        win = np.empty(shape, dtype)
        view = win.reshape(h, w, spp)
        for row in range(t // th, (t + h - 1) // th + 1):
            for col in range(l // tw, (l + w - 1) // tw + 1):
                block = wanted[row * across + col]
                r0, c0 = row * th, col * tw
                a, b = max(t, r0), min(t + h, r0 + block.shape[0])
                c, d = max(l, c0), min(l + w, c0 + block.shape[1])
                view[a - t:b - t, c - l:d - l] = block[a - r0:b - r0, c - c0:d - c0]
        out.append(win)
    return out


def peek_raw_plane_count(path: str) -> int:
    """Samples per pixel of the raw page (1 CFA, 2 dual-pixel, 3 LinearRaw RGB) from the header.

    Returns 1 on any read failure; the normal path then surfaces the real error.
    """
    try:
        _require_deps()
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                return 1
            spp = getattr(page, 'samplesperpixel', None)
            if spp:
                return int(spp)
            # SamplesPerPixel absent: use the shape's channel dim.
            shape = getattr(page, 'shape', None)
            if shape and len(shape) == 3:
                return int(shape[2])
            return 1
    except Exception:
        return 1


def is_available() -> bool:
    """True if the optional decode dependencies are importable."""
    try:
        _require_deps()
        return True
    except DngReadError:
        return False


def peek_raw_shape(path: str) -> Optional[Tuple[int, int]]:
    """(height, width) of the full stage-1 raw page, from the header.

    Not cropped to the ActiveArea, unlike ``read_raw_visible``; OpcodeList1 geometry
    (e.g. the optical center of FixVignetteRadial) is defined over this size.
    """
    try:
        _require_deps()
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                return None
            return int(page.shape[0]), int(page.shape[1])
    except Exception:
        return None


def read_stage1_halo(path: str, pad: int = 2) -> Optional[dict]:
    """The ``pad``-pixel ring of the stage-1 raw just outside the ActiveArea.

    OpcodeList1 neighborhood opcodes (FixBadPixelsConstant / FixBadPixelsList) run on the
    full stage-1 raw, so a bad pixel at the ActiveArea edge is repaired from masked pixels
    that the ActiveArea-cropped input lacks. Beyond the raw's own edge the SDK repeats with
    period 2 (``SrcRepeat () == (2, 2)``). None when the ActiveArea is the whole raw (the
    period-2 repeat of the crop is then exact) or the raw is not a single 16-bit plane.

    Returns {'top': (pad, W+2p), 'bottom': (pad, W+2p), 'left': (H, pad), 'right': (H, pad)}
    uint16 arrays, H x W being the ActiveArea size.
    """
    _require_deps()
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = _select_raw_page(tif)
        if page is None:
            return None
        area = _active_area(page)
        if area is None:
            return None
        raw = _decode_raw_page(tif, page)
    if raw.ndim != 2 or raw.dtype != np.uint16:
        return None
    t, l, b, r = area
    if (t, l, b, r) == (0, 0, raw.shape[0], raw.shape[1]):
        return None

    def rep(i: np.ndarray, n: int) -> np.ndarray:
        # Period-2 repeat beyond [0, n).
        i = np.where(i < 0, i % 2, i)
        return np.where(i >= n, n - 2 + (i - n) % 2, i)

    rows = rep(np.arange(t - pad, b + pad), raw.shape[0])
    cols = rep(np.arange(l - pad, r + pad), raw.shape[1])
    block = raw[rows][:, cols]
    return {'top': block[:pad].copy(), 'bottom': block[-pad:].copy(),
            'left': block[pad:-pad, :pad].copy(), 'right': block[pad:-pad, -pad:].copy()}


def read_stage1_frame(path: str) -> Optional[np.ndarray]:
    """The whole stage-1 raw page (before the ActiveArea crop), or None.

    uint8 / uint16 codes keep the raw's sample size (as the SDK's stage-1 image), float samples
    come back as float32; (H, W) for one plane, (H, W, planes) otherwise. Used when OpcodeList1
    holds a TrimBounds (moves the page origin) or a warp (reads the whole page); see
    OpcodeListOperations._forward_stage1_frames.
    """
    _require_deps()
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = _select_raw_page(tif)
        if page is None:
            return None
        raw = _decode_raw_page(tif, page)
    if raw.ndim not in (2, 3):
        return None
    if raw.dtype.kind == 'f':
        return np.ascontiguousarray(raw.astype(np.float32))
    if raw.dtype not in (np.uint8, np.uint16):
        return None
    return np.ascontiguousarray(raw)


# Compressions whose decode (``page.asarray()``) returns exactly the page's own shape.
_HEADER_SHAPE_COMPRESSIONS = frozenset({1, 7, 8})     # none, lossless JPEG, deflate


def peek_raw_info(path: str) -> dict:
    """Shape and flags of the rendered raw page from one header read (no decode).

    Keys: ``shape`` (stage-1 (H, W) or None), ``visible_shape`` (shape of ``read_raw_visible``,
    or None when only a decode can tell: FP24, lossy JPEG or other compression),
    ``is_float``, ``is_enhanced``. Same values as the matching ``peek_raw_*`` functions.
    """
    info = {'shape': None, 'visible_shape': None, 'is_float': False, 'is_enhanced': False}
    try:
        _require_deps()
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            if page is None:
                return info
            try:
                info['shape'] = (int(page.shape[0]), int(page.shape[1]))
            except Exception:
                pass
            try:
                info['is_float'] = int(page.sampleformat) == 3
            except Exception:
                pass
            try:
                tag = page.tags.get(254)
                info['is_enhanced'] = tag is not None and int(tag.value) == _SF_ENHANCED_IMAGE
            except Exception:
                pass
            try:
                if (_needs_fp24_decoder(page) or int(page.compression) not in _HEADER_SHAPE_COMPRESSIONS
                        or len(page.shape) < 2):
                    return info
                h, w = int(page.shape[0]), int(page.shape[1])
                area = _active_area(page)
                if area is not None:
                    t, l, b, r = area
                    if 0 <= t < b <= h and 0 <= l < r <= w:
                        h, w = b - t, r - l
                info['visible_shape'] = (h, w)
            except Exception:
                pass
    except Exception:
        pass
    return info


def peek_raw_is_float(path: str) -> bool:
    """True when the main raw page stores floating-point samples (SampleFormat 3)."""
    try:
        _require_deps()
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            return page is not None and int(page.sampleformat) == 3
    except Exception:
        return False


def peek_raw_is_enhanced(path: str) -> bool:
    """True when the rendered page is an enhanced image (NewSubFileType 16)."""
    try:
        _require_deps()
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = _select_raw_page(tif)
            tag = page.tags.get(254) if page is not None else None
            return tag is not None and int(tag.value) == _SF_ENHANCED_IMAGE
    except Exception:
        return False


_SF_SEMANTIC_MASK = 0x10004   # NewSubFileType of a semantic mask (DNG 1.6)
_TAG_SEMANTIC_NAME = 52526


def read_semantic_masks(path: str, names: Sequence[str]) -> dict:
    """The semantic masks called ``names``, as the DNG SDK reads them.

    Returns {name: {'data': (H, W) array, 'range': 255, 65535 or None (float)}} at the mask's
    own size (the renderer resamples it to the stage-3 image). Masks are collected in SDK
    order (each IFD of the main chain, then its SubIFDs) and the first mask of a name wins.
    Names without a mask are absent. Only the requested masks are decoded.
    """
    wanted = {n for n in names if n}
    out = {}
    if not wanted:
        return out
    _require_deps()
    import tifffile
    with tifffile.TiffFile(path) as tif:
        _select_raw_page(tif)  # loop guard
        for top in tif.pages:
            for page in [top] + list(top.pages or []):
                nst = page.tags.get('NewSubfileType')
                if nst is None or int(nst.value) != _SF_SEMANTIC_MASK:
                    continue
                tag = page.tags.get(_TAG_SEMANTIC_NAME)
                name = tag.value if tag is not None else ''
                if isinstance(name, bytes):
                    name = name.split(b'\0')[0].decode('utf-8', 'replace')
                name = str(name).split('\0')[0]
                if name not in wanted or name in out:
                    continue
                data = None
                if int(page.compression) == 7 and int(page.bitspersample) == 8 and page.dataoffsets:
                    # Lossless JPEG first; the SDK retries a lossy stream with libjpeg.
                    fh = tif.filehandle
                    fh.seek(page.dataoffsets[0])
                    if b'\xff\xc3' not in fh.read(min(page.databytecounts[0], 4096)):
                        data = _read_lossy_jpeg_page(tif, page)
                if data is None:
                    data = page.asarray()
                data = np.asarray(data)
                if data.ndim == 3:
                    data = data[..., 0]
                if data.dtype.kind == 'f':
                    rng = None
                    data = data.astype(np.float32)
                else:
                    rng = 255 if data.dtype.itemsize == 1 else 65535
                    data = data.astype(np.uint8 if rng == 255 else np.uint16)
                out[name] = {'data': np.ascontiguousarray(data), 'range': rng}
    return out
