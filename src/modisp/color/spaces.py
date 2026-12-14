"""Output color spaces: primaries, transfer function, and the matrices from the ProPhoto working space.

color_space_transform and gamma_correction read only this registry, so a new space is one
register_output_space call.

Matrices follow the DNG SDK arithmetic: each space's nominal MatrixToPCS is rescaled so device white maps
to the PCS white (D50), and ProPhoto -> space is ``inverse(space.MatrixToPCS) @ ProPhoto.MatrixToPCS``,
in float64 with entries summed in order. The Bradford D50 -> D65 adaptation is implicit (the PCS is D50).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np

from ..metadata.color_spec import PCS_XYZ, sdk_invert

# Nominal MatrixToPCS of each space, before the white rescale.
SPACE_TO_PCS = {
    'srgb': ((0.4361, 0.3851, 0.1431), (0.2225, 0.7169, 0.0606), (0.0139, 0.0971, 0.7141)),
    'adobe': ((0.6097, 0.2053, 0.1492), (0.3111, 0.6257, 0.0632), (0.0195, 0.0609, 0.7446)),
    'prophoto': ((0.7977, 0.1352, 0.0313), (0.2880, 0.7119, 0.0001), (0.0000, 0.0000, 0.8249)),
    'p3': ((0.5151, 0.2920, 0.1571), (0.2412, 0.6922, 0.0666), (-0.0010, 0.0419, 0.7843)),
    'rec2020': ((0.6735, 0.1657, 0.1251), (0.2791, 0.6753, 0.0456), (-0.0019, 0.0300, 0.7971)),
}


def dng_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product in float64, each entry summed over k in order (matches the SDK)."""
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            s = 0.0
            for k in range(a.shape[1]):
                s += float(a[i, k]) * float(b[k, j])
            out[i, j] = s
    return out


def matrix_to_pcs(primaries: str) -> np.ndarray:
    """MatrixToPCS of ``primaries``, rows rescaled so device white maps to D50."""
    m = np.array(SPACE_TO_PCS[primaries], dtype=np.float64)
    w = dng_matmul(m, np.ones((3, 1)))[:, 0]
    return dng_matmul(np.diag(PCS_XYZ / w), m)


@dataclass(frozen=True)
class OutputSpace:
    """One output color space.

    primaries: key of ``SPACE_TO_PCS``, or ``None`` for non-RGB encodings.
    transfer:  "srgb" (IEC 61966-2-1), "gamma_1_8" (ROMM / ProPhoto, with the SDK's spline toe),
               "linear", or "lab" (the cube root is applied by color_space_transform).
    encoding:  "rgb" or "lab".
    """
    name: str
    primaries: Optional[str]
    transfer: str
    encoding: str = "rgb"
    description: str = ""


OUTPUT_SPACES: Dict[str, OutputSpace] = {}


def register_output_space(space: OutputSpace) -> None:
    """Add or replace an output space, valid afterwards as ``output_space``."""
    OUTPUT_SPACES[space.name] = space
    prophoto_to.cache_clear()


def get_output_space(name: str) -> OutputSpace:
    try:
        return OUTPUT_SPACES[name]
    except KeyError:
        raise ValueError(f"unknown output space {name!r}; available: {', '.join(OUTPUT_SPACES)}") from None


@lru_cache(maxsize=None)
def prophoto_to(name: str) -> Optional[Tuple[Tuple[float, ...], ...]]:
    """float64 3x3 matrix from linear ProPhoto to the space's linear primaries (None = identity).

    For ``lab`` this is ProPhoto -> XYZ D50; color_space_transform does the Lab step.
    """
    space = get_output_space(name)
    pp = matrix_to_pcs('prophoto')
    if space.encoding == "lab":
        m = pp
    elif space.primaries == 'prophoto':
        return None
    else:
        m = dng_matmul(sdk_invert(matrix_to_pcs(space.primaries)), pp)
    return tuple(tuple(float(v) for v in row) for row in m)


for _s in (
    OutputSpace("srgb", "srgb", "srgb", description="sRGB primaries, D65 white, sRGB curve (default)"),
    OutputSpace("p3", "p3", "srgb", description="Display P3: P3 primaries, D65 white, sRGB curve"),
    OutputSpace("prophoto", "prophoto", "gamma_1_8", description="ProPhoto (ROMM) RGB, D50 white, 1.8 gamma"),
    OutputSpace("linear_srgb", "srgb", "linear", description="linear sRGB primaries, no transfer function"),
    OutputSpace("linear_p3", "p3", "linear", description="linear Display P3, no transfer function"),
    OutputSpace("linear_prophoto", "prophoto", "linear", description="linear ProPhoto, no transfer function"),
    OutputSpace("lab", None, "lab", encoding="lab", description="CIELAB, D50 white; L in [0, 100]"),
):
    register_output_space(_s)
