"""Bit-exact IJG libjpeg 9c baseline decoder for lossy-JPEG DNG tiles (Compression 34892).

The DNG SDK decodes these tiles with its bundled libjpeg 9c at default settings. libjpeg-turbo
(imagecodecs) upsamples 4:2:0 chroma with a triangle filter, while 9c runs a scaled 16x16 IDCT
on each chroma block (jdmaster.c), which differs on sharp color edges.

Supported: baseline Huffman, 8-bit, 1 or 3 components, no subsampling, 2x2 (4:2:0) or 2x1
(4:2:2) chroma. Reproduced integer for integer from libjpeg:
  * jpeg_idct_islow (8x8), jpeg_idct_16x16 and jpeg_idct_16x8 (jidctint.c), including the
    RANGE_MASK wrap of the range-limit table;
  * ycc_rgb_convert (jdcolor.c) with its fixed-point tables.

Anything else (progressive, arithmetic, 12-bit, 4:4:0, non-interleaved scans, ...) returns None
so the caller can fall back to imagecodecs.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

_NATURAL = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]
# jpeg_natural_order carries 16 extra entries so a corrupt run cannot index past it.
_NATURAL_PADDED = _NATURAL + [63] * 16

CONST_BITS = 13
PASS1_BITS = 2
RANGE_CENTER = 128 << 2      # CENTERJSAMPLE << RANGE_BITS
RANGE_MASK = RANGE_CENTER * 2 - 1


def _fix(x: float) -> int:
    return int(x * (1 << CONST_BITS) + 0.5)


def _range_limit(v: np.ndarray) -> np.ndarray:
    """``range_limit[v & RANGE_MASK]`` with IDCT_range_limit's offset (jdmaster.c)."""
    j = (v & RANGE_MASK) - (RANGE_CENTER - 128)
    return np.clip(j, 0, 255)


def _parse(data: bytes, tables: Optional[bytes]) -> Optional[dict]:
    hdr = {'dqt': {}, 'dht': {}, 'ri': 0, 'adobe': None, 'jfif': False}
    streams = ([tables] if tables else []) + [data]
    for si, b in enumerate(streams):
        i = 2 if b[:2] == b'\xff\xd8' else 0
        n = len(b)
        while i + 4 <= n:
            if b[i] != 0xFF:
                i += 1
                continue
            m = b[i + 1]
            if m == 0xFF:
                i += 1
                continue
            if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                i += 2
                continue
            if m == 0xD9:
                break
            L = (b[i + 2] << 8) | b[i + 3]
            seg = b[i + 4:i + 2 + L]
            if m == 0xDB:
                j = 0
                while j < len(seg):
                    pq, tq = seg[j] >> 4, seg[j] & 15
                    if pq:
                        q = np.frombuffer(seg[j + 1:j + 129], '>u2').astype(np.int64)
                        j += 129
                    else:
                        q = np.frombuffer(seg[j + 1:j + 65], np.uint8).astype(np.int64)
                        j += 65
                    nat = np.zeros(64, np.int64)
                    nat[_NATURAL] = q
                    hdr['dqt'][tq] = nat
            elif m == 0xC4:
                j = 0
                while j < len(seg):
                    tc, th = seg[j] >> 4, seg[j] & 15
                    counts = list(seg[j + 1:j + 17])
                    vals = list(seg[j + 17:j + 17 + sum(counts)])
                    hdr['dht'][(tc, th)] = (counts, vals)
                    j += 17 + sum(counts)
            elif m == 0xDD:
                hdr['ri'] = (seg[0] << 8) | seg[1]
            elif m == 0xE0 and seg[:5] == b'JFIF\x00':
                hdr['jfif'] = True
            elif m == 0xEE and seg[:5] == b'Adobe' and len(seg) >= 12:
                hdr['adobe'] = seg[11]
            elif m in (0xC0, 0xC1):
                if seg[0] != 8:
                    return None
                hdr['Y'] = (seg[1] << 8) | seg[2]
                hdr['X'] = (seg[3] << 8) | seg[4]
                nf = seg[5]
                hdr['comps'] = [(seg[6 + 3 * k], seg[7 + 3 * k] >> 4, seg[7 + 3 * k] & 15, seg[8 + 3 * k])
                                for k in range(nf)]
            elif 0xC2 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                return None   # progressive / lossless / arithmetic
            elif m == 0xF7 or m == 0xF8:
                return None   # JPEG-LS / LSE color transform
            elif m == 0xDA:
                if si != len(streams) - 1:
                    return None
                ns = seg[0]
                hdr['scan'] = [(seg[1 + 2 * k], seg[2 + 2 * k] >> 4, seg[2 + 2 * k] & 15) for k in range(ns)]
                hdr['entropy_start'] = i + 2 + L
                return hdr
            i += 2 + L
    return None


def _huff_lut(counts: List[int], vals: List[int]) -> List[int]:
    lut = [0] * 65536
    code, k = 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            entry = (length << 8) | vals[k]
            shift = 16 - length
            base = code << shift
            lut[base:base + (1 << shift)] = [entry] * (1 << shift)
            code += 1
            k += 1
        code <<= 1
    return lut


def _segments(data: bytes, start: int) -> List[bytes]:
    """Entropy-coded data split at RST markers, byte-unstuffed."""
    a = np.frombuffer(data, np.uint8)[start:]
    ff = np.flatnonzero(a[:-1] == 0xFF)
    nxt = a[ff + 1]
    markers = ff[(nxt != 0x00) & (nxt != 0xFF)]
    segs = []
    pos = 0
    for mk in markers:
        m = a[mk + 1]
        segs.append(a[pos:mk])
        if 0xD0 <= m <= 0xD7:
            pos = mk + 2
            continue
        pos = None
        break
    if pos is not None:
        segs.append(a[pos:])
    out = []
    for s in segs:
        st = np.flatnonzero((s[:-1] == 0xFF) & (s[1:] == 0x00))
        if st.size:
            s = np.delete(s, st + 1)
        out.append(s)
    return out


def _windows(seg: np.ndarray) -> List[int]:
    """64-bit big-endian window starting at every byte (zero padded, as libjpeg pads)."""
    b = np.concatenate([seg, np.zeros(16, np.uint8)]).astype(np.uint64)
    n = seg.size + 8
    w = np.zeros(n, np.uint64)
    for k in range(8):
        w |= b[k:k + n] << np.uint64(56 - 8 * k)
    return w.tolist()


def _decode_coefficients(data: bytes, hdr: dict) -> Optional[List[np.ndarray]]:
    comps = hdr['comps']
    nf = len(comps)
    scan = hdr['scan']
    if len(scan) != nf or [s[0] for s in scan] != [c[0] for c in comps]:
        return None   # only one interleaved scan of all components
    hmax = max(c[1] for c in comps)
    vmax = max(c[2] for c in comps)
    X, Y = hdr['X'], hdr['Y']
    if nf == 1:
        # Non-interleaved single component: MCU = one block.
        mcux, mcuy = -(-X // 8), -(-Y // 8)
        layout = [(0, 1, 1)]
    else:
        mcux, mcuy = -(-X // (8 * hmax)), -(-Y // (8 * vmax))
        layout = [(k, c[1], c[2]) for k, c in enumerate(comps)]
    luts = []
    for k, (cid, td, ta) in enumerate(scan):
        if (0, td) not in hdr['dht'] or (1, ta) not in hdr['dht'] or comps[k][3] not in hdr['dqt']:
            return None
        luts.append((_huff_lut(*hdr['dht'][(0, td)]), _huff_lut(*hdr['dht'][(1, ta)])))
    bw = [mcux * (h if nf > 1 else 1) for _, h, _ in layout]
    bh = [mcuy * (v if nf > 1 else 1) for _, _, v in layout]
    idx_lists: List[List[int]] = [[] for _ in range(nf)]
    val_lists: List[List[int]] = [[] for _ in range(nf)]
    # Per-MCU list of (component, block row, block col).
    mcu_blocks = [(k, v, h) for k, hh, vv in layout for v in range(vv) for h in range(hh)]

    total = mcux * mcuy
    ri = hdr['ri'] if hdr['ri'] else total
    segs = _segments(data, hdr['entropy_start'])
    nat = _NATURAL_PADDED
    mcu = 0
    for seg in segs:
        if mcu >= total:
            break
        win = _windows(seg)
        p = 0
        pred = [0] * nf
        end = min(total, mcu + ri)
        while mcu < end:
            my, mx = divmod(mcu, mcux)
            for k, v, h in mcu_blocks:
                dc_lut, ac_lut = luts[k]
                if nf > 1:
                    _, hh, vv = layout[k]
                    by, bx = my * vv + v, mx * hh + h
                else:
                    by, bx = my, mx
                base = (by * bw[k] + bx) * 64
                idx = idx_lists[k]
                val = val_lists[k]
                w = win[p >> 3]
                off = p & 7
                e = dc_lut[(w >> (48 - off)) & 0xFFFF]
                ln, s = e >> 8, e & 0xFF
                if ln == 0:
                    return None
                if s:
                    x = (w >> (64 - off - ln - s)) & ((1 << s) - 1)
                    if x < (1 << (s - 1)):
                        x -= (1 << s) - 1
                else:
                    x = 0
                p += ln + s
                dc = pred[k] + x
                pred[k] = dc
                if dc:
                    idx.append(base)
                    val.append(dc)
                kk = 1
                while kk < 64:
                    w = win[p >> 3]
                    off = p & 7
                    e = ac_lut[(w >> (48 - off)) & 0xFFFF]
                    ln, rs = e >> 8, e & 0xFF
                    if ln == 0:
                        return None
                    r, s = rs >> 4, rs & 15
                    if s:
                        kk += r
                        x = (w >> (64 - off - ln - s)) & ((1 << s) - 1)
                        if x < (1 << (s - 1)):
                            x -= (1 << s) - 1
                        p += ln + s
                        idx.append(base + nat[kk])
                        val.append(x)
                        kk += 1
                    else:
                        p += ln
                        if r == 15:
                            kk += 16
                        else:
                            break
            mcu += 1
        if p > 8 * seg.size + 64:
            return None
    if mcu < total:
        return None
    out = []
    for k in range(nf):
        c = np.zeros(bh[k] * bw[k] * 64, np.int64)
        if idx_lists[k]:
            c[np.asarray(idx_lists[k], np.int64)] = np.asarray(val_lists[k], np.int64)
        out.append(c.reshape(bh[k], bw[k], 8, 8))
    return out


def _rs(x, n):
    return x >> n


def _idct8_1d(d0, d1, d2, d3, d4, d5, d6, d7, first: bool):
    """One 8-point column/row of jpeg_idct_islow. ``first``: pass 1 (adds the
    pass-1 fudge here; pass 2 has it folded into d0 by the caller)."""
    if first:
        z2 = d0 << CONST_BITS
        z3 = d4 << CONST_BITS
        z2 = z2 + (1 << (CONST_BITS - PASS1_BITS - 1))
    else:
        z2, z3 = d0, d4
    if first:
        tmp0 = z2 + z3
        tmp1 = z2 - z3
    else:
        tmp0 = (z2 + z3) << CONST_BITS
        tmp1 = (z2 - z3) << CONST_BITS
    z2, z3 = d2, d6
    z1 = (z2 + z3) * 4433
    tmp2 = z1 + z2 * 6270
    tmp3 = z1 - z3 * 15137
    tmp10 = tmp0 + tmp2
    tmp13 = tmp0 - tmp2
    tmp11 = tmp1 + tmp3
    tmp12 = tmp1 - tmp3
    tmp0, tmp1, tmp2, tmp3 = d7, d5, d3, d1
    z2 = tmp0 + tmp2
    z3 = tmp1 + tmp3
    z1 = (z2 + z3) * 9633
    z2 = z2 * -16069
    z3 = z3 * -3196
    z2 = z2 + z1
    z3 = z3 + z1
    z1 = (tmp0 + tmp3) * -7373
    tmp0 = tmp0 * 2446
    tmp3 = tmp3 * 12299
    tmp0 = tmp0 + z1 + z2
    tmp3 = tmp3 + z1 + z3
    z1 = (tmp1 + tmp2) * -20995
    tmp1 = tmp1 * 16819
    tmp2 = tmp2 * 25172
    tmp1 = tmp1 + z1 + z3
    tmp2 = tmp2 + z1 + z2
    return (tmp10 + tmp3, tmp11 + tmp2, tmp12 + tmp1, tmp13 + tmp0,
            tmp13 - tmp0, tmp12 - tmp1, tmp11 - tmp2, tmp10 - tmp3)


def idct_islow(coef: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(..., 8, 8) natural-order coefficients -> (..., 8, 8) uint8 samples."""
    c = coef * q.reshape(8, 8)
    # Pass 1: columns (inputs along axis -2).
    rows = [c[..., k, :] for k in range(8)]
    out = _idct8_1d(*rows, first=True)
    ws = np.stack([_rs(o, CONST_BITS - PASS1_BITS) for o in out], axis=-2)
    # Pass 2: rows (inputs along axis -1).
    cols = [ws[..., :, k] for k in range(8)]
    cols[0] = cols[0] + ((RANGE_CENTER << (PASS1_BITS + 3)) + (1 << (PASS1_BITS + 2)))
    out = _idct8_1d(*cols, first=False)
    res = np.stack([_range_limit(_rs(o, CONST_BITS + PASS1_BITS + 3)) for o in out], axis=-1)
    return res.astype(np.uint8)


_F16 = {k: _fix(v) for k, v in {
    '1.306562965': 1.306562965, '0.275899379': 0.275899379, '1.387039845': 1.387039845,
    '0.601344887': 0.601344887, '0.509795579': 0.509795579, '1.353318001': 1.353318001,
    '1.247225013': 1.247225013, '1.093201867': 1.093201867, '0.897167586': 0.897167586,
    '0.666655658': 0.666655658, '0.410524528': 0.410524528, '2.286341144': 2.286341144,
    '1.835730603': 1.835730603, '0.138617169': 0.138617169, '0.071888074': 0.071888074,
    '1.125726048': 1.125726048, '1.407403738': 1.407403738, '0.766367282': 0.766367282,
    '1.971951411': 1.971951411, '1.065388962': 1.065388962, '3.141271809': 3.141271809}.items()}


def _idct16_1d(tmp0, d1, d2, d3, d4, d5, d6, d7):
    """One 16-point output line of jpeg_idct_16x16 from 8 inputs; ``tmp0`` is
    the already shifted / fudged DC term."""
    F = _F16
    z1 = d4
    tmp1 = z1 * F['1.306562965']
    tmp2 = z1 * 4433
    tmp10 = tmp0 + tmp1
    tmp11 = tmp0 - tmp1
    tmp12 = tmp0 + tmp2
    tmp13 = tmp0 - tmp2
    z1, z2 = d2, d6
    z3 = z1 - z2
    z4 = z3 * F['0.275899379']
    z3 = z3 * F['1.387039845']
    tmp0 = z3 + z2 * 20995
    tmp1 = z4 + z1 * 7373
    tmp2 = z3 - z1 * F['0.601344887']
    tmp3 = z4 - z2 * F['0.509795579']
    tmp20 = tmp10 + tmp0
    tmp27 = tmp10 - tmp0
    tmp21 = tmp12 + tmp1
    tmp26 = tmp12 - tmp1
    tmp22 = tmp13 + tmp2
    tmp25 = tmp13 - tmp2
    tmp23 = tmp11 + tmp3
    tmp24 = tmp11 - tmp3
    z1, z2, z3, z4 = d1, d3, d5, d7
    tmp11 = z1 + z3
    tmp1 = (z1 + z2) * F['1.353318001']
    tmp2 = tmp11 * F['1.247225013']
    tmp3 = (z1 + z4) * F['1.093201867']
    tmp10 = (z1 - z4) * F['0.897167586']
    tmp11 = tmp11 * F['0.666655658']
    tmp12 = (z1 - z2) * F['0.410524528']
    tmp0 = tmp1 + tmp2 + tmp3 - z1 * F['2.286341144']
    tmp13 = tmp10 + tmp11 + tmp12 - z1 * F['1.835730603']
    z1 = (z2 + z3) * F['0.138617169']
    tmp1 = tmp1 + z1 + z2 * F['0.071888074']
    tmp2 = tmp2 + z1 - z3 * F['1.125726048']
    z1 = (z3 - z2) * F['1.407403738']
    tmp11 = tmp11 + z1 - z3 * F['0.766367282']
    tmp12 = tmp12 + z1 + z2 * F['1.971951411']
    z2 = z2 + z4
    z1 = z2 * -F['0.666655658']
    tmp1 = tmp1 + z1
    tmp3 = tmp3 + z1 + z4 * F['1.065388962']
    z2 = z2 * -F['1.247225013']
    tmp10 = tmp10 + z2 + z4 * F['3.141271809']
    tmp12 = tmp12 + z2
    z2 = (z3 + z4) * -F['1.353318001']
    tmp2 = tmp2 + z2
    tmp3 = tmp3 + z2
    z2 = (z4 - z3) * F['0.410524528']
    tmp10 = tmp10 + z2
    tmp11 = tmp11 + z2
    return (tmp20 + tmp0, tmp21 + tmp1, tmp22 + tmp2, tmp23 + tmp3,
            tmp24 + tmp10, tmp25 + tmp11, tmp26 + tmp12, tmp27 + tmp13,
            tmp27 - tmp13, tmp26 - tmp12, tmp25 - tmp11, tmp24 - tmp10,
            tmp23 - tmp3, tmp22 - tmp2, tmp21 - tmp1, tmp20 - tmp0)


def idct_16x16(coef: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(..., 8, 8) natural-order coefficients -> (..., 16, 16) uint8 samples."""
    c = coef * q.reshape(8, 8)
    rows = [c[..., k, :] for k in range(8)]
    dc = (rows[0] << CONST_BITS) + (1 << (CONST_BITS - PASS1_BITS - 1))
    out = _idct16_1d(dc, *rows[1:])
    ws = np.stack([_rs(o, CONST_BITS - PASS1_BITS) for o in out], axis=-2)   # (..., 16, 8)
    cols = [ws[..., :, k] for k in range(8)]
    dc = (cols[0] + ((RANGE_CENTER << (PASS1_BITS + 3)) + (1 << (PASS1_BITS + 2)))) << CONST_BITS
    out = _idct16_1d(dc, *cols[1:])
    res = np.stack([_range_limit(_rs(o, CONST_BITS + PASS1_BITS + 3)) for o in out], axis=-1)
    return res.astype(np.uint8)


def idct_16x8(coef: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(..., 8, 8) natural-order coefficients -> (..., 8, 16) uint8 samples.

    jpeg_idct_16x8: the 8-point column pass of islow, then the 16-point row
    pass of 16x16 (4:2:2 chroma, scaled up horizontally only).
    """
    c = coef * q.reshape(8, 8)
    rows = [c[..., k, :] for k in range(8)]
    out = _idct8_1d(*rows, first=True)
    ws = np.stack([_rs(o, CONST_BITS - PASS1_BITS) for o in out], axis=-2)   # (..., 8, 8)
    cols = [ws[..., :, k] for k in range(8)]
    dc = (cols[0] + ((RANGE_CENTER << (PASS1_BITS + 3)) + (1 << (PASS1_BITS + 2)))) << CONST_BITS
    out = _idct16_1d(dc, *cols[1:])
    res = np.stack([_range_limit(_rs(o, CONST_BITS + PASS1_BITS + 3)) for o in out], axis=-1)
    return res.astype(np.uint8)


def _ycc_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    SCALEBITS, ONE_HALF = 16, 1 << 15

    def fix(v):
        return int(v * (1 << SCALEBITS) + 0.5)
    x = np.arange(256, dtype=np.int64) - 128
    cr_r = (fix(1.402) * x + ONE_HALF) >> SCALEBITS
    cb_b = (fix(1.772) * x + ONE_HALF) >> SCALEBITS
    cr_g = -fix(0.714136286) * x
    cb_g = -fix(0.344136286) * x + ONE_HALF
    y = y.astype(np.int64)
    r = np.clip(y + cr_r[cr], 0, 255)
    g = np.clip(y + ((cb_g[cb] + cr_g[cr]) >> SCALEBITS), 0, 255)
    b = np.clip(y + cb_b[cb], 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def decode(data: bytes, tables: Optional[bytes] = None) -> Optional[np.ndarray]:
    """Decode one baseline JPEG exactly as libjpeg 9c's defaults do.

    Returns (H, W) or (H, W, 3) uint8, or None for streams outside the
    supported subset (the caller should then use another decoder).
    """
    try:
        hdr = _parse(bytes(data), tables)
        if hdr is None or 'comps' not in hdr:
            return None
        comps = hdr['comps']
        nf = len(comps)
        if nf not in (1, 3):
            return None
        hmax = max(c[1] for c in comps)
        vmax = max(c[2] for c in comps)
        if nf == 3:
            samp = [(c[1], c[2]) for c in comps]
            if samp == [(1, 1)] * 3:
                kinds = ['8', '8', '8']
            elif samp == [(2, 2), (1, 1), (1, 1)]:
                kinds = ['8', '16', '16']
            elif samp == [(2, 1), (1, 1), (1, 1)]:
                kinds = ['8', '16x8', '16x8']
            else:
                return None
            # jdapimin.c default_decompress_parms: component IDs first, then
            # JFIF, then the Adobe transform, else YCbCr.
            ids = [c[0] for c in comps]
            if ids in ([1, 0x22, 0x23], [0x72, 0x67, 0x62]):
                return None   # big-gamut YCC / RGB, unsupported
            if ids == [1, 2, 3]:
                rgb = False
            elif ids == [0x52, 0x47, 0x42]:
                rgb = True
            elif hdr['jfif']:
                rgb = False
            else:
                rgb = hdr['adobe'] == 0
        else:
            kinds = ['8']
        coefs = _decode_coefficients(data, hdr)
        if coefs is None:
            return None
        X, Y = hdr['X'], hdr['Y']
        planes = []
        for k in range(nf):
            q = hdr['dqt'][comps[k][3]]
            blocks = coefs[k]
            px = {'16': idct_16x16, '16x8': idct_16x8}.get(kinds[k], idct_islow)(blocks, q)
            bh, bw, sh, sw = px.shape
            planes.append(px.transpose(0, 2, 1, 3).reshape(bh * sh, bw * sw)[:Y, :X])
        if nf == 1:
            return planes[0]
        if rgb:
            return np.stack(planes, axis=-1)
        return _ycc_rgb(*planes)
    except (IndexError, ValueError, KeyError):
        return None
