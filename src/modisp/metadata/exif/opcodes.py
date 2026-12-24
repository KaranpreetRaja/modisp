"""Parser for the DNG opcode lists (OpcodeList1, 2, 3)."""
import struct
import numpy as np
from .parser import get_tag_values_from_ifds


class Opcode:
    def __init__(self, id_, dng_spec_ver, option_bits, size_bytes, data, index=None):
        self.id = id_
        self.dng_spec_ver = dng_spec_ver
        self.size_bytes = size_bytes
        self.option_bits = option_bits
        self.data = data
        # Position within its opcode list. The reference implementation runs a list's opcodes in
        # this order (e.g. FixVignetteRadial > WarpRectilinear > GainMap), which
        # the {id: [opcodes]} grouping alone does not record.
        self.index = index

    @property
    def optional(self) -> bool:
        """Flag bit 0: a reader may skip the opcode."""
        return bool(int(self.option_bits) & 1)

    @property
    def skip_if_preview(self) -> bool:
        """Flag bit 1: only needed for full-quality processing (always applied here)."""
        return bool(int(self.option_bits) & 2)

    @property
    def min_version(self) -> tuple:
        """DNG version the opcode was defined in, e.g. (1, 3, 0, 0)."""
        return tuple(int(v) for v in self.dng_spec_ver)


# Photometric interpretations for a rendered raw image: CFA mosaic or LinearRaw.
_RAW_PHOTOMETRIC = {32803, 34892}


def _find_raw_ifd(ifds):
    """Return the main (full-resolution) raw image IFD, or None.

    A DNG carries the full-resolution CFA / LinearRaw image that is rendered plus reduced-resolution
    preview IFDs (NewSubfileType bit 0 set). Camera makers sometimes attach opcodes to the preview
    IFDs; those must not be applied to the full render, so read opcode lists from the rendered raw
    IFD only. Picks the largest full-resolution raw IFD.
    """
    best = None
    best_pixels = -1
    for ifd in ifds.values():
        tags = ifd.tags
        photo = tags[262].values[0] if 262 in tags and tags[262].values else None
        if photo not in _RAW_PHOTOMETRIC:
            continue
        # NewSubfileType (254): bit 0 set => reduced-resolution (preview/proxy).
        subfile = tags[254].values[0] if 254 in tags and tags[254].values else 0
        try:
            if int(subfile) & 1:
                continue
        except (TypeError, ValueError):
            pass
        w = tags[256].values[0] if 256 in tags and tags[256].values else 0
        h = tags[257].values[0] if 257 in tags and tags[257].values else 0
        try:
            pixels = int(w) * int(h)
        except (TypeError, ValueError):
            pixels = 0
        if pixels > best_pixels:
            best_pixels = pixels
            best = ifd
    return best


def parse_opcode_lists(ifds):
    # OpcodeList1, 51008, 0xC740
    # Applied to raw image as read directly from file

    # OpcodeList2, 51009, 0xC741
    # Applied to raw image after being mapped to linear reference values
    # That is, after linearization, black level subtraction, normalization, and clipping

    # OpcodeList3, 51022, 0xC74E
    # Applied to raw image after being demosaiced

    opcode_list_tag_nums = [51008, 51009, 51022]
    opcode_lists = {}

    # Only the rendered raw IFD's opcodes apply; preview IFDs may carry their own.
    raw_ifd = _find_raw_ifd(ifds)

    for tag_num in opcode_list_tag_nums:
        opcode_list_ = None
        if raw_ifd is not None:
            if tag_num in raw_ifd.tags:
                opcode_list_ = raw_ifd.tags[tag_num].values
        else:
            # No identifiable raw IFD: fall back to the first match.
            opcode_list_ = get_tag_values_from_ifds(tag_num, ifds)

        if opcode_list_ is not None:
            opcode_list_ = bytearray(opcode_list_)
            opcodes = parse_opcodes(opcode_list_)
            opcode_lists.update({tag_num: opcodes})

    return opcode_lists


def parse_opcodes(opcode_list):
    """Parse an opcode list.

    Args:
        opcode_list: the opcode list as a byte array.

    Returns:
        ``{opcode_id: [Opcode, ...]}``.
    """
    # opcode lists are always stored in big endian
    endian_sign = ">"

    if len(opcode_list) < 4:
        # Empty opcode-list tag: no opcodes.
        return {}

    i = 0
    num_opcodes = struct.unpack(endian_sign + "I", opcode_list[i:i + 4])[0]
    i += 4

    pass 

    opcodes = {}
    for j in range(num_opcodes):
        if i + 16 > len(opcode_list):
            from ...warnings import OpcodeWarning, warn as _warn
            _warn("parse_opcodes", f"opcode list declares {num_opcodes} opcodes but holds {j}; the rest is "
                  "truncated and ignored", category=OpcodeWarning)
            break

        opcode_id_ = struct.unpack(endian_sign + "I", opcode_list[i:i + 4])[0]
        i += 4
        dng_spec_ver = [struct.unpack(endian_sign + "B", opcode_list[i + k:i + k + 1])[0] for k in range(4)]
        i += 4
        option_bits = struct.unpack(endian_sign + "I", opcode_list[i:i + 4])[0]
        i += 4

        opcode_size_bytes = struct.unpack(endian_sign + "I", opcode_list[i:i + 4])[0]
        i += 4

        pass 

        opcode_data = opcode_list[i:i + opcode_size_bytes]
        i += opcode_size_bytes

        # Pass a copy of the data.
        original_data = opcode_data
        parsed_data = None
        
        try:
            if opcode_id_ == 1:
                parsed_data = parse_opcode_warp_rectilinear(bytes(opcode_data))
            elif opcode_id_ == 2:
                parsed_data = parse_opcode_warp_fisheye(bytes(opcode_data))
            elif opcode_id_ == 3:
                parsed_data = parse_opcode_fix_vignette_radial(bytes(opcode_data))
            elif opcode_id_ == 4:
                parsed_data = parse_opcode_fix_bad_pixels_constant(bytes(opcode_data))
            elif opcode_id_ == 5:
                parsed_data = parse_opcode_fix_bad_pixels_list(bytes(opcode_data))
            elif opcode_id_ == 6:
                parsed_data = parse_opcode_trim_bounds(bytes(opcode_data))
            elif opcode_id_ == 7:
                parsed_data = parse_opcode_map_table(bytes(opcode_data))
            elif opcode_id_ == 8:
                parsed_data = parse_opcode_polynomial(bytes(opcode_data))
            elif opcode_id_ == 9:
                parsed_data = parse_opcode_gain_map(bytes(opcode_data))
            elif opcode_id_ == 10:
                parsed_data = parse_opcode_delta_per_row(bytes(opcode_data))
            elif opcode_id_ == 11:
                parsed_data = parse_opcode_delta_per_column(bytes(opcode_data))
            elif opcode_id_ == 12:
                parsed_data = parse_opcode_scale_per_row(bytes(opcode_data))
            elif opcode_id_ == 13:
                parsed_data = parse_opcode_scale_per_column(bytes(opcode_data))
            elif opcode_id_ == 14:
                parsed_data = parse_opcode_warp_rectilinear2(bytes(opcode_data))
            else:
                pass 
                parsed_data = {"unknown_opcode": True, "raw_data_length": len(opcode_data)}
                
        except Exception as e:
            pass 
            parsed_data = {"parse_error": str(e), "raw_data_length": len(opcode_data)}

        # set opcode object
        opcode = Opcode(id_=opcode_id_, dng_spec_ver=dng_spec_ver, option_bits=option_bits,
                        size_bytes=opcode_size_bytes, data=parsed_data, index=j)
        
        if(opcode_id_ in opcodes.keys()):
            opcodes[opcode_id_].append(opcode)
        else:
            opcodes.update({opcode_id_: [opcode]})

        pass 

    return opcodes


_AREA_RECT = ("top", "left", "bottom", "right")


def parse_opcode_warp_rectilinear(data):
    """Parse WarpRectilinear opcode (ID: 1)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    try:
        N = struct.unpack(endian_sign + "L", data[i:i+4])[0]
        opcode_dict["N"] = N
        i += 4
        
        coefficient_sets = []
        for n in range(N):
            coeff_set = {}
            # 6 coefficients per set: kr0, kr1, kr2, kr3, kt0, kt1
            coeff_names = ["kr0", "kr1", "kr2", "kr3", "kt0", "kt1"]
            for coeff_name in coeff_names:
                if i + 8 <= len(data):
                    coeff_set[coeff_name] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
                    i += 8
                else:
                    pass 
                    break
            coefficient_sets.append(coeff_set)
        
        opcode_dict["coefficient_sets"] = coefficient_sets
        
        if i + 8 <= len(data):
            opcode_dict["cx_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
            i += 8
        if i + 8 <= len(data):
            opcode_dict["cy_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        
        return opcode_dict
        
    except Exception as e:
        pass 
        return {"error": str(e), "raw_data_length": len(data)}


def parse_opcode_warp_fisheye(data):
    """Parse WarpFisheye opcode (ID: 2)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    N = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["N"] = N
    i += 4
    
    coefficient_sets = []
    for n in range(N):
        coeff_set = {}
        # 4 coefficients per set: kr0, kr1, kr2, kr3
        for coeff_name in ["kr0", "kr1", "kr2", "kr3"]:
            coeff_set[coeff_name] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
            i += 8
        coefficient_sets.append(coeff_set)
    
    opcode_dict["coefficient_sets"] = coefficient_sets
    
    opcode_dict["cx_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    i += 8
    opcode_dict["cy_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    
    return opcode_dict


def parse_opcode_fix_vignette_radial(data):
    """Parse FixVignetteRadial opcode (ID: 3)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # 5 gain coefficients
    for k in range(5):
        opcode_dict[f"k{k}"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        i += 8
    
    opcode_dict["cx_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    i += 8
    opcode_dict["cy_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    
    return opcode_dict


def parse_opcode_fix_bad_pixels_constant(data):
    """Parse FixBadPixelsConstant opcode (ID: 4)"""
    endian_sign = ">"
    opcode_dict = {}
    
    opcode_dict["constant"] = struct.unpack(endian_sign + "L", data[0:4])[0]
    opcode_dict["bayer_phase"] = struct.unpack(endian_sign + "L", data[4:8])[0]
    
    return opcode_dict


def parse_opcode_fix_bad_pixels_list(data):
    """Parse FixBadPixelsList opcode (ID: 5)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    opcode_dict["bayer_phase"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    i += 4
    
    bad_point_count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["bad_point_count"] = bad_point_count
    i += 4
    
    bad_rect_count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["bad_rect_count"] = bad_rect_count
    i += 4
    
    # Parse bad points (int32, as the reference implementation reads them)
    bad_points = []
    for _ in range(bad_point_count):
        point = {
            "row": struct.unpack(endian_sign + "l", data[i:i+4])[0],
            "column": struct.unpack(endian_sign + "l", data[i+4:i+8])[0]
        }
        bad_points.append(point)
        i += 8
    opcode_dict["bad_points"] = bad_points
    
    # Parse bad rectangles
    bad_rects = []
    for _ in range(bad_rect_count):
        rect = {
            "top": struct.unpack(endian_sign + "l", data[i:i+4])[0],
            "left": struct.unpack(endian_sign + "l", data[i+4:i+8])[0],
            "bottom": struct.unpack(endian_sign + "l", data[i+8:i+12])[0],
            "right": struct.unpack(endian_sign + "l", data[i+12:i+16])[0]
        }
        bad_rects.append(rect)
        i += 16
    opcode_dict["bad_rects"] = bad_rects
    
    return opcode_dict


def parse_opcode_trim_bounds(data):
    """Parse TrimBounds opcode (ID: 6)"""
    endian_sign = ">"
    opcode_dict = {}
    
    opcode_dict["top"] = struct.unpack(endian_sign + "l", data[0:4])[0]
    opcode_dict["left"] = struct.unpack(endian_sign + "l", data[4:8])[0]
    opcode_dict["bottom"] = struct.unpack(endian_sign + "l", data[8:12])[0]
    opcode_dict["right"] = struct.unpack(endian_sign + "l", data[12:16])[0]
    
    return opcode_dict


def parse_opcode_map_table(data):
    """Parse MapTable opcode (ID: 7)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # Common area parameters (int32 rectangle)
    opcode_dict["top"] = struct.unpack(endian_sign + "l", data[i:i+4])[0]
    i += 4
    opcode_dict["left"] = struct.unpack(endian_sign + "l", data[i:i+4])[0]
    i += 4
    opcode_dict["bottom"] = struct.unpack(endian_sign + "l", data[i:i+4])[0]
    i += 4
    opcode_dict["right"] = struct.unpack(endian_sign + "l", data[i:i+4])[0]
    i += 4
    opcode_dict["plane"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    i += 4
    opcode_dict["planes"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    i += 4
    opcode_dict["row_pitch"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    i += 4
    opcode_dict["col_pitch"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    i += 4
    
    # Table size and entries
    table_size = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["table_size"] = table_size
    i += 4
    
    table_entries = []
    for _ in range(table_size):
        entry = struct.unpack(endian_sign + "H", data[i:i+2])[0]
        table_entries.append(entry)
        i += 2
    opcode_dict["table_entries"] = table_entries
    
    return opcode_dict


def parse_opcode_polynomial(data):
    """Parse MapPolynomial opcode (ID: 8)"""
    endian_sign = ">"
    opcode_dict = {}
    
    opcode_dict["top"] = struct.unpack(endian_sign + "l", data[0:4])[0]
    opcode_dict["left"] = struct.unpack(endian_sign + "l", data[4:8])[0]
    opcode_dict["bottom"] = struct.unpack(endian_sign + "l", data[8:12])[0]
    opcode_dict["right"] = struct.unpack(endian_sign + "l", data[12:16])[0]
    opcode_dict["plane"] = struct.unpack(endian_sign + "L", data[16:20])[0]
    opcode_dict["planes"] = struct.unpack(endian_sign + "L", data[20:24])[0]
    opcode_dict["RowPitch"] = struct.unpack(endian_sign + "L", data[24:28])[0]
    opcode_dict["ColPitch"] = struct.unpack(endian_sign + "L", data[28:32])[0]
    opcode_dict["Degree"] = struct.unpack(endian_sign + "L", data[32:36])[0]
    
    j = 36
    Coefficient = []
    for i in range(opcode_dict["Degree"] + 1):
        Coefficient.append(struct.unpack(endian_sign + "d", data[j:j+8])[0])
        j += 8
    opcode_dict["Coefficient"] = Coefficient
    
    return opcode_dict


def parse_opcode_gain_map(opcode_data):
    """Parse GainMap opcode (ID: 9)"""
    endian_sign = ">"
    opcode_dict = {}
    keys = ['top', 'left', 'bottom', 'right', 'plane', 'planes', 'row_pitch', 'col_pitch', 'map_points_v',
            'map_points_h', 'map_spacing_v', 'map_spacing_h', 'map_origin_v', 'map_origin_h', 'map_planes', 'map_gain']
    dtypes = ['l'] * 4 + ['L'] * 6 + ['d'] * 4 + ['L'] + ['f']
    dtype_sizes = [4] * 10 + [8] * 4 + [4] * 2
    counts = [1] * 15 + [0]  # 0 count means variable count

    i = 0
    for k in range(len(keys)):
        if counts[k] == 0:  # map_gain: one entry per (row, col, plane), plane innermost
            counts[k] = opcode_dict['map_points_v'] * opcode_dict['map_points_h'] * max(1, opcode_dict['map_planes'])

        if counts[k] == 1:
            vals = struct.unpack(endian_sign + dtypes[k], opcode_data[i:i + dtype_sizes[k]])[0]
            i += dtype_sizes[k]
        else:
            vals = []
            for j in range(counts[k]):
                vals.append(struct.unpack(endian_sign + dtypes[k], opcode_data[i:i + dtype_sizes[k]])[0])
                i += dtype_sizes[k]

        opcode_dict[keys[k]] = vals

    gains = np.reshape(opcode_dict['map_gain'], (opcode_dict['map_points_v'], opcode_dict['map_points_h'],
                                                 max(1, opcode_dict['map_planes'])))
    # map_gain_2d keeps its (V, H) meaning for single-plane maps; map_gain_3d is (V, H, MapPlanes).
    opcode_dict['map_gain_3d'] = gains
    opcode_dict['map_gain_2d'] = gains[:, :, 0]

    return opcode_dict


def parse_opcode_delta_per_row(data):
    """Parse DeltaPerRow opcode (ID: 10)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # Common area parameters (int32 rectangle, then uint32)
    for key in ["top", "left", "bottom", "right", "plane", "planes", "row_pitch", "col_pitch"]:
        opcode_dict[key] = struct.unpack(endian_sign + ("l" if key in _AREA_RECT else "L"), data[i:i+4])[0]
        i += 4
    
    count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["count"] = count
    i += 4
    
    deltas = []
    for _ in range(count):
        delta = struct.unpack(endian_sign + "f", data[i:i+4])[0]
        deltas.append(delta)
        i += 4
    opcode_dict["deltas"] = deltas
    
    return opcode_dict


def parse_opcode_delta_per_column(data):
    """Parse DeltaPerColumn opcode (ID: 11)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # Common area parameters (int32 rectangle, then uint32)
    for key in ["top", "left", "bottom", "right", "plane", "planes", "row_pitch", "col_pitch"]:
        opcode_dict[key] = struct.unpack(endian_sign + ("l" if key in _AREA_RECT else "L"), data[i:i+4])[0]
        i += 4
    
    count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["count"] = count
    i += 4
    
    deltas = []
    for _ in range(count):
        delta = struct.unpack(endian_sign + "f", data[i:i+4])[0]
        deltas.append(delta)
        i += 4
    opcode_dict["deltas"] = deltas
    
    return opcode_dict


def parse_opcode_scale_per_row(data):
    """Parse ScalePerRow opcode (ID: 12)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # Common area parameters (int32 rectangle, then uint32)
    for key in ["top", "left", "bottom", "right", "plane", "planes", "row_pitch", "col_pitch"]:
        opcode_dict[key] = struct.unpack(endian_sign + ("l" if key in _AREA_RECT else "L"), data[i:i+4])[0]
        i += 4
    
    count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["count"] = count
    i += 4
    
    scales = []
    for _ in range(count):
        scale = struct.unpack(endian_sign + "f", data[i:i+4])[0]
        scales.append(scale)
        i += 4
    opcode_dict["scales"] = scales
    
    return opcode_dict


def parse_opcode_scale_per_column(data):
    """Parse ScalePerColumn opcode (ID: 13)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    # Common area parameters (int32 rectangle, then uint32)
    for key in ["top", "left", "bottom", "right", "plane", "planes", "row_pitch", "col_pitch"]:
        opcode_dict[key] = struct.unpack(endian_sign + ("l" if key in _AREA_RECT else "L"), data[i:i+4])[0]
        i += 4
    
    count = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["count"] = count
    i += 4
    
    scales = []
    for _ in range(count):
        scale = struct.unpack(endian_sign + "f", data[i:i+4])[0]
        scales.append(scale)
        i += 4
    opcode_dict["scales"] = scales
    
    return opcode_dict


def parse_opcode_warp_rectilinear2(data):
    """Parse WarpRectilinear2 opcode (ID: 14)"""
    endian_sign = ">"
    opcode_dict = {}
    i = 0
    
    N = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    opcode_dict["N"] = N
    i += 4
    
    coefficient_sets = []
    for n in range(N):
        coeff_set = {}
        # 15 radial coefficients (kr0 to kr14)
        for k in range(15):
            coeff_set[f"kr{k}"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
            i += 8
        # 2 tangential coefficients
        coeff_set["kt0"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        i += 8
        coeff_set["kt1"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        i += 8
        # Valid radius range of this plane (read per plane)
        coeff_set["min_valid_radius"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        i += 8
        coeff_set["max_valid_radius"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
        i += 8
        coefficient_sets.append(coeff_set)
    
    opcode_dict["coefficient_sets"] = coefficient_sets
    if coefficient_sets:
        opcode_dict["min_valid_radius"] = coefficient_sets[0]["min_valid_radius"]
        opcode_dict["max_valid_radius"] = coefficient_sets[0]["max_valid_radius"]
    
    opcode_dict["cx_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    i += 8
    opcode_dict["cy_hat"] = struct.unpack(endian_sign + "d", data[i:i+8])[0]
    i += 8
    opcode_dict["reciprocal_radial"] = struct.unpack(endian_sign + "L", data[i:i+4])[0]
    
    return opcode_dict

