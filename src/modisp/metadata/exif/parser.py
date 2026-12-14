"""Manual parsing of TIFF/DNG image file directories (IFDs)."""


import struct
from fractions import Fraction
from .data_formats import exif_formats


class Ifd:
    def __init__(self):
        self.offset = -1
        self.tags = {}  # <key, tag> dict; tag number will be key.


class Tag:
    def __init__(self):
        self.offset = -1
        self.tag_num = -1
        self.data_format = -1
        self.num_values = -1
        self.values = []


def parse_exif(image_path, verbose=True):
    """Parse the IFDs of a TIFF/DNG file, including SubIFDs and the Exif IFD: ``{offset: Ifd}``."""

    def print_(str_):
        if verbose:
            print(str_)

    ifds = {}  # dict of <offset, Ifd> pairs; using offset to IFD as key.

    with open(image_path, 'rb') as fid:
        fid.seek(0)
        b0 = fid.read(1)
        _ = fid.read(1)
        # +1: b'M' (big endian), -1: b'I' (little endian)
        endian = 1 if b0 == b'M' else -1
        print_("Endian = {}".format(b0))
        endian_sign = "<" if endian == -1 else ">"  # used in struct.unpack
        print_("Endian sign = {}".format(endian_sign))
        version = struct.unpack(endian_sign + "H", fid.read(2))[0]  # 42 (TIFF) or 43 (BigTIFF)
        # BigTIFF (the DNG SDK reads it since DNG 1.7): 8-byte offsets and entry counts, 20-byte
        # entries with an 8-byte value field.
        bigtiff = version == 43
        if bigtiff:
            fid.read(4)  # offset size (8) and a zero pad
            offset_ = struct.unpack(endian_sign + "Q", fid.read(8))[0]
        else:
            offset_ = struct.unpack(endian_sign + "I", fid.read(4))[0]  # offset to first IFD
        i = 0
        ifd_offsets = [offset_]
        while len(ifd_offsets) > 0:
            offset_ = ifd_offsets.pop(0)
            if offset_ in ifds:
                continue
            print_("=========== Parsing IFD # {} ===========".format(i))
            ifd_ = parse_exif_ifd(fid, offset_, endian_sign, verbose, bigtiff)
            ifds.update({ifd_.offset: ifd_})
            print_("=========== Finished parsing IFD # {} ===========".format(i))
            i += 1
            # SubIFDs: zero or more offsets
            sub_idfs_tag_num = int('0x014a', 16)
            if sub_idfs_tag_num in ifd_.tags:
                ifd_offsets.extend(ifd_.tags[sub_idfs_tag_num].values)
            # Exif IFD: usually one offset
            exif_sub_idf_tag_num = int('0x8769', 16)
            if exif_sub_idf_tag_num in ifd_.tags:
                ifd_offsets.extend(ifd_.tags[exif_sub_idf_tag_num].values)
    return prefer_enhanced_ifd(ifds)


SF_ENHANCED_IMAGE = 16  # NewSubFileType of an enhanced image (DNG 1.6+)

# Tags the DNG SDK takes from the raw IFD when the enhanced IFD lacks them: DefaultScale,
# BestQualityScale, DefaultCropOrigin / DefaultCropSize and NoiseProfile.
_ENHANCED_INHERITED_TAGS = (50718, 50719, 50720, 50780, 51041)


def _make_tag(tag_num, values):
    t = Tag()
    t.tag_num = tag_num
    t.num_values = len(values)
    t.values = list(values)
    return t


def prefer_enhanced_ifd(ifds):
    """Replace the raw IFD by a synthetic IFD built from the enhanced one, as the DNG SDK renders it.

    A DNG with an enhanced image (NewSubFileType 16, e.g. Adobe Denoise / Super Resolution)
    keeps the CFA raw beside a demosaiced LinearRaw image. The SDK reads the first enhanced IFD
    directly as the stage-3 image, so none of the raw IFD's linearization data or opcode lists
    apply, and the render subtracts Stage3BlackLevel = BlackLevel[0][0][0] against white 65535.
    DefaultCrop / DefaultScale / BestQualityScale / NoiseProfile come from the enhanced IFD when
    present, else from the raw IFD; the enhanced image covers the raw ActiveArea, so the raw crop
    applies unchanged.

    The raw-IFD lookups (first-match tag search, opcode lists) then see the image that is
    rendered. Files without an enhanced IFD are returned unchanged.
    """
    enhanced_key = next((k for k, ifd in ifds.items() if 254 in ifd.tags and ifd.tags[254].values
                         and ifd.tags[254].values[0] == SF_ENHANCED_IMAGE), None)
    if enhanced_key is None:
        return ifds
    from .opcodes import _find_raw_ifd
    raw_ifd = _find_raw_ifd({k: v for k, v in ifds.items() if k != enhanced_key})
    enh = ifds[enhanced_key]
    syn = Ifd()
    syn.offset = enh.offset
    syn.tags = dict(enh.tags)
    syn.tags[254] = _make_tag(254, [0])
    bl = enh.tags[50714].values if 50714 in enh.tags and enh.tags[50714].values else [0]
    syn.tags[50714] = _make_tag(50714, [int(float(bl[0]) + 0.5)])
    syn.tags[50717] = _make_tag(50717, [65535])
    if raw_ifd is not None:
        for t in _ENHANCED_INHERITED_TAGS:
            if t not in syn.tags and t in raw_ifd.tags:
                syn.tags[t] = raw_ifd.tags[t]
    out = {}
    for k, ifd in ifds.items():
        if k == enhanced_key:
            continue
        out[k] = syn if ifd is raw_ifd else ifd
    if raw_ifd is None:
        out[enhanced_key] = syn
    return out


def parse_exif_ifd(binary_file, offset_, endian_sign, verbose=True, bigtiff=False):
    """Parse one IFD (classic TIFF, or BigTIFF when ``bigtiff``)."""

    def print_(str_):
        if verbose:
            print(str_)

    ifd = Ifd()
    ifd.offset = offset_
    print_("IFD offset = {}".format(ifd.offset))
    binary_file.seek(offset_)
    if bigtiff:
        num_entries = struct.unpack(endian_sign + "Q", binary_file.read(8))[0]
    else:
        num_entries = struct.unpack(endian_sign + "H", binary_file.read(2))[0]
    print_("Number of entries = {}".format(num_entries))
    for t in range(num_entries):
        print_("---------- Tag {} / {} ----------".format(t + 1, num_entries))
        tag_ = parse_exif_tag(binary_file, endian_sign, verbose, bigtiff)
        ifd.tags.update({tag_.tag_num: tag_})  # tag numbers are unique within an IFD
    return ifd


def parse_exif_tag(binary_file, endian_sign, verbose=True, bigtiff=False):
    """Parse the tag entry at the current file position.

    A classic TIFF entry is 12 bytes (4-byte count and value/offset); a BigTIFF entry is 20 bytes
    (8-byte count and value/offset). Values that fit in the value field are stored in it.
    """
    count_code, field = ("Q", 8) if bigtiff else ("I", 4)

    def print_(str_):
        if verbose:
            print(str_)

    tag = Tag()

    tag.offset = binary_file.tell()
    print_("Tag offset = {}".format(tag.offset))

    bytes_ = binary_file.read(2)
    tag.tag_num = struct.unpack(endian_sign + "H", bytes_)[0]
    print_("Tag number = {} = 0x{:04x}".format(tag.tag_num, tag.tag_num))

    tag.data_format = struct.unpack(endian_sign + "H", binary_file.read(2))[0]
    exif_format = exif_formats.get(tag.data_format)
    if exif_format is None:
        # Unknown type: the DNG SDK (TagTypeSize () == 0) ignores such tags. Skip the count and
        # value/offset fields and return an empty tag.
        tag.num_values = struct.unpack(endian_sign + count_code, binary_file.read(field))[0]
        binary_file.read(field)
        return tag
    print_("Data format = {} = {}".format(tag.data_format, exif_format.name))

    tag.num_values = struct.unpack(endian_sign + count_code, binary_file.read(field))[0]
    print_("Number of values = {}".format(tag.num_values))

    total_bytes = tag.num_values * exif_format.size
    print_("Total bytes = {}".format(total_bytes))

    data_is_offset = False
    current_offset = binary_file.tell()
    if total_bytes > field:
        print_("Total bytes > {}; the value field is an offset.".format(field))
        data_is_offset = True
        data_offset = struct.unpack(endian_sign + count_code, binary_file.read(field))[0]
        current_offset = binary_file.tell()
        print_("Current offset = {}".format(current_offset))
        print_("Seeking to data offset = {}".format(data_offset))
        binary_file.seek(data_offset)

    if tag.num_values == 1 and total_bytes < field:
        # a single value shorter than the value field is left-justified in it
        val_bytes = binary_file.read(field)
        val_bytes = val_bytes[:total_bytes]
        tag.values.append(struct.unpack(endian_sign + exif_format.short_name, val_bytes)[0])
    else:
        # Read the whole value block once and bulk-decode it.
        n = tag.num_values
        fmt_name = exif_format.name
        raw = binary_file.read(exif_format.size * n)

        if fmt_name == 'undefined':
            # Opaque blob (opcode lists, ProfileGainTableMap, ...), kept as raw bytes.
            tag.values = raw
        elif fmt_name == 'unsigned rational' or fmt_name == 'signed rational':
            signed = fmt_name == 'signed rational'
            code = 'l' if signed else 'L'
            ints = struct.unpack("{}{}{}".format(endian_sign, 2 * n, code), raw)
            append = tag.values.append
            for i in range(n):
                den = ints[2 * i + 1]
                append(Fraction(ints[2 * i], den if den != 0 else 1))
        elif fmt_name == 'ascii string':
            # One 1-byte bytes object per value, so b''.join(tag.values) gives the string.
            tag.values = [raw[i:i + 1] for i in range(n)]
        else:
            tag.values = list(
                struct.unpack("{}{}{}".format(endian_sign, n, exif_format.short_name), raw)
            )

        if total_bytes < field:
            # values shorter than the value field sit inside it; skip the padding
            binary_file.seek(field - total_bytes, 1)

    if verbose:
        if len(tag.values) > 100:
            print_("Got more than 100 values; printing first 100 only:")
            print_("Tag values = {}".format(tag.values[:100]))
        else:
            print_("Tag values = {}".format(tag.values))
    if verbose and tag.data_format == 2:
        print_("Tag values (string) = {}".format(b''.join(tag.values).decode(errors='replace')))

    if data_is_offset:
        # back to the next tag entry
        print_("Seeking back to current offset = {}".format(current_offset))
        binary_file.seek(current_offset)

    return tag


def get_tag_values_from_ifds(tag_num, ifds):
    """Values of the first IFD that has the tag (assumes it occurs once), else None."""
    for key, ifd in ifds.items():
        if tag_num in ifd.tags:
            return ifd.tags[tag_num].values
    return None


def eight_bytes_to_fraction(eight_bytes, endian_sign, signed):
    """Convert 8 bytes (numerator, denominator; zero denominator becomes 1) to a Fraction."""
    if signed:
        num = struct.unpack(endian_sign + "l", eight_bytes[:4])[0]
        den = struct.unpack(endian_sign + "l", eight_bytes[4:])[0]
    else:
        num = struct.unpack(endian_sign + "L", eight_bytes[:4])[0]
        den = struct.unpack(endian_sign + "L", eight_bytes[4:])[0]
    den = den if den != 0 else 1
    return Fraction(num, den)
