"""Tone mapping stage: exposure tone function, then the profile tone curve, as a per-image lookup table."""

import numpy as np
import torch
from typing import List, Optional, Tuple

from ...core.base import Stage
from ..kernels.differentiable_ops import bounded
from ...metadata.batch import Metadata
from ...warnings import MetadataWarning, warn_once



# Tone-curve fallback warnings fire on every forward pass but depend only on the metadata, so warn once.
def _warn_once(key: str, what: str, hint: str) -> None:
    """Warn (as a `MetadataWarning`) the first time `key` is seen in this process."""
    warn_once(("tone_map", key), "ToneMap", what, hint, category=MetadataWarning)


def _thomas(a: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Solve the tridiagonal system a[j] x[j-1] + x[j] + c[j] x[j+1] = d[j] (unit diagonal)."""
    n = len(d)
    c2, d2 = np.zeros(n), np.zeros(n)
    c2[0], d2[0] = c[0], d[0]
    for j in range(1, n):
        m = 1.0 - a[j] * c2[j - 1]
        c2[j] = c[j] / m if j != n - 1 else 0.0
        d2[j] = (d[j] - d2[j - 1] * a[j]) / m
    x = d2.copy()
    for j in range(n - 2, -1, -1):
        x[j] = d2[j] - c2[j] * x[j + 1]
    return x


def _host_f64(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a differentiable float64 CPU tensor (Metal has no float64, so cast on the host)."""
    return t.cpu().to(torch.float64)


class _TridiagonalSolve(torch.autograd.Function):
    """Solve the unit-diagonal tridiagonal system (sub-diagonal e, super-diagonal f, right side g).

    Backward solves the adjoint system T^T lam = grad_x; grad_g = lam, grad_e/f = -lam * x[j -/+ 1].
    """

    @staticmethod
    def forward(ctx, e, f, g):
        x = torch.from_numpy(_thomas(e.detach().cpu().numpy(), f.detach().cpu().numpy(),
                                     g.detach().cpu().numpy())).to(g)
        ctx.save_for_backward(e, f, x)
        return x

    @staticmethod
    def backward(ctx, grad_x):
        e, f, x = ctx.saved_tensors
        e_np, f_np = e.detach().cpu().numpy(), f.detach().cpu().numpy()
        n = len(e_np)
        a_t, c_t = np.zeros(n), np.zeros(n)
        a_t[1:], c_t[:-1] = f_np[:-1], e_np[1:]
        lam = torch.from_numpy(_thomas(a_t, c_t, grad_x.detach().cpu().numpy())).to(x)
        grad_e, grad_f = torch.zeros_like(x), torch.zeros_like(x)
        grad_e[1:] = -lam[1:] * x[:-1]
        grad_f[:-1] = -lam[:-1] * x[1:]
        return grad_e, grad_f, lam


def spline_slopes_torch(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """``ToneMap._sdk_spline_slopes`` with a gradient.

    The value is the numpy solver's; the gradient comes from the same C2 spline written in torch
    (closed-form start slopes, tridiagonal system with an adjoint solve in the backward).
    """
    exact = torch.from_numpy(ToneMap._sdk_spline_slopes(X.detach().cpu().numpy(),
                                                            Y.detach().cpu().numpy())).to(X)
    n = X.shape[0]
    dx = X[1:] - X[:-1]
    dy = (Y[1:] - Y[:-1]) / dx
    if n == 2:
        s = torch.stack([dy[0], dy[0]])
    else:
        inner = (dy[:-1] * dx[1:] + dy[1:] * dx[:-1]) / (dx[:-1] + dx[1:])
        last = 2.0 * dy[-1] - inner[-1]
        first = 2.0 * dy[0] - inner[0]
        s0 = torch.cat([first.reshape(1), inner, last.reshape(1)])
        span = (X[2:] - X[:-2]) * 2.0
        zero = X.new_zeros(1)
        e = torch.cat([zero, (X[2:] - X[1:-1]) / span, X.new_full((1,), 0.5)])
        f = torch.cat([X.new_full((1,), 0.5), (X[1:-1] - X[:-2]) / span, zero])
        g = torch.cat([(0.75 * (s0[0] + s0[1])).reshape(1), 1.5 * s0[1:-1],
                       (0.75 * (s0[-2] + s0[-1])).reshape(1)])
        s = _TridiagonalSolve.apply(e, f, g)
    return exact + (s - s.detach())


class ToneMap(Stage):
    """Tone mapping with per-image tone curves.

    A tone table is built per image: the exposure tone function (on exposure + render_baseline_exposure;
    a shoulder only when that total is negative), then the profile tone curve (ACR3 default if
    missing or invalid). The table is applied with the DNG RGBTone logic.
    """
    receptive_field = 0
    in_space = "prophoto"
    out_space = "prophoto"
    # Per-pixel, so the pipeline may run it in row strips (see Pipeline.tile_rows).
    pointwise = True


    required_metadata = ['profile_tone_curve', 'render_baseline_exposure']
    optional_metadata = ['colorimetric_reference', 'exposure']
    
    # ACR3 default tone curve (1025 entries)
    ACR3_CURVE = [
        0.00000, 0.00078, 0.00160, 0.00242, 0.00314, 0.00385, 0.00460, 0.00539,
        0.00623, 0.00712, 0.00806, 0.00906, 0.01012, 0.01122, 0.01238, 0.01359,
        0.01485, 0.01616, 0.01751, 0.01890, 0.02033, 0.02180, 0.02331, 0.02485,
        0.02643, 0.02804, 0.02967, 0.03134, 0.03303, 0.03475, 0.03648, 0.03824,
        0.04002, 0.04181, 0.04362, 0.04545, 0.04730, 0.04916, 0.05103, 0.05292,
        0.05483, 0.05675, 0.05868, 0.06063, 0.06259, 0.06457, 0.06655, 0.06856,
        0.07057, 0.07259, 0.07463, 0.07668, 0.07874, 0.08081, 0.08290, 0.08499,
        0.08710, 0.08921, 0.09134, 0.09348, 0.09563, 0.09779, 0.09996, 0.10214,
        0.10433, 0.10652, 0.10873, 0.11095, 0.11318, 0.11541, 0.11766, 0.11991,
        0.12218, 0.12445, 0.12673, 0.12902, 0.13132, 0.13363, 0.13595, 0.13827,
        0.14061, 0.14295, 0.14530, 0.14765, 0.15002, 0.15239, 0.15477, 0.15716,
        0.15956, 0.16197, 0.16438, 0.16680, 0.16923, 0.17166, 0.17410, 0.17655,
        0.17901, 0.18148, 0.18395, 0.18643, 0.18891, 0.19141, 0.19391, 0.19641,
        0.19893, 0.20145, 0.20398, 0.20651, 0.20905, 0.21160, 0.21416, 0.21672,
        0.21929, 0.22185, 0.22440, 0.22696, 0.22950, 0.23204, 0.23458, 0.23711,
        0.23963, 0.24215, 0.24466, 0.24717, 0.24967, 0.25216, 0.25465, 0.25713,
        0.25961, 0.26208, 0.26454, 0.26700, 0.26945, 0.27189, 0.27433, 0.27676,
        0.27918, 0.28160, 0.28401, 0.28641, 0.28881, 0.29120, 0.29358, 0.29596,
        0.29833, 0.30069, 0.30305, 0.30540, 0.30774, 0.31008, 0.31241, 0.31473,
        0.31704, 0.31935, 0.32165, 0.32395, 0.32623, 0.32851, 0.33079, 0.33305,
        0.33531, 0.33756, 0.33981, 0.34205, 0.34428, 0.34650, 0.34872, 0.35093,
        0.35313, 0.35532, 0.35751, 0.35969, 0.36187, 0.36404, 0.36620, 0.36835,
        0.37050, 0.37264, 0.37477, 0.37689, 0.37901, 0.38112, 0.38323, 0.38533,
        0.38742, 0.38950, 0.39158, 0.39365, 0.39571, 0.39777, 0.39982, 0.40186,
        0.40389, 0.40592, 0.40794, 0.40996, 0.41197, 0.41397, 0.41596, 0.41795,
        0.41993, 0.42191, 0.42388, 0.42584, 0.42779, 0.42974, 0.43168, 0.43362,
        0.43554, 0.43747, 0.43938, 0.44129, 0.44319, 0.44509, 0.44698, 0.44886,
        0.45073, 0.45260, 0.45447, 0.45632, 0.45817, 0.46002, 0.46186, 0.46369,
        0.46551, 0.46733, 0.46914, 0.47095, 0.47275, 0.47454, 0.47633, 0.47811,
        0.47989, 0.48166, 0.48342, 0.48518, 0.48693, 0.48867, 0.49041, 0.49214,
        0.49387, 0.49559, 0.49730, 0.49901, 0.50072, 0.50241, 0.50410, 0.50579,
        0.50747, 0.50914, 0.51081, 0.51247, 0.51413, 0.51578, 0.51742, 0.51906,
        0.52069, 0.52232, 0.52394, 0.52556, 0.52717, 0.52878, 0.53038, 0.53197,
        0.53356, 0.53514, 0.53672, 0.53829, 0.53986, 0.54142, 0.54297, 0.54452,
        0.54607, 0.54761, 0.54914, 0.55067, 0.55220, 0.55371, 0.55523, 0.55673,
        0.55824, 0.55973, 0.56123, 0.56271, 0.56420, 0.56567, 0.56715, 0.56861,
        0.57007, 0.57153, 0.57298, 0.57443, 0.57587, 0.57731, 0.57874, 0.58017,
        0.58159, 0.58301, 0.58443, 0.58583, 0.58724, 0.58864, 0.59003, 0.59142,
        0.59281, 0.59419, 0.59556, 0.59694, 0.59830, 0.59966, 0.60102, 0.60238,
        0.60373, 0.60507, 0.60641, 0.60775, 0.60908, 0.61040, 0.61173, 0.61305,
        0.61436, 0.61567, 0.61698, 0.61828, 0.61957, 0.62087, 0.62216, 0.62344,
        0.62472, 0.62600, 0.62727, 0.62854, 0.62980, 0.63106, 0.63232, 0.63357,
        0.63482, 0.63606, 0.63730, 0.63854, 0.63977, 0.64100, 0.64222, 0.64344,
        0.64466, 0.64587, 0.64708, 0.64829, 0.64949, 0.65069, 0.65188, 0.65307,
        0.65426, 0.65544, 0.65662, 0.65779, 0.65897, 0.66013, 0.66130, 0.66246,
        0.66362, 0.66477, 0.66592, 0.66707, 0.66821, 0.66935, 0.67048, 0.67162,
        0.67275, 0.67387, 0.67499, 0.67611, 0.67723, 0.67834, 0.67945, 0.68055,
        0.68165, 0.68275, 0.68385, 0.68494, 0.68603, 0.68711, 0.68819, 0.68927,
        0.69035, 0.69142, 0.69249, 0.69355, 0.69461, 0.69567, 0.69673, 0.69778,
        0.69883, 0.69988, 0.70092, 0.70196, 0.70300, 0.70403, 0.70506, 0.70609,
        0.70711, 0.70813, 0.70915, 0.71017, 0.71118, 0.71219, 0.71319, 0.71420,
        0.71520, 0.71620, 0.71719, 0.71818, 0.71917, 0.72016, 0.72114, 0.72212,
        0.72309, 0.72407, 0.72504, 0.72601, 0.72697, 0.72794, 0.72890, 0.72985,
        0.73081, 0.73176, 0.73271, 0.73365, 0.73460, 0.73554, 0.73647, 0.73741,
        0.73834, 0.73927, 0.74020, 0.74112, 0.74204, 0.74296, 0.74388, 0.74479,
        0.74570, 0.74661, 0.74751, 0.74842, 0.74932, 0.75021, 0.75111, 0.75200,
        0.75289, 0.75378, 0.75466, 0.75555, 0.75643, 0.75730, 0.75818, 0.75905,
        0.75992, 0.76079, 0.76165, 0.76251, 0.76337, 0.76423, 0.76508, 0.76594,
        0.76679, 0.76763, 0.76848, 0.76932, 0.77016, 0.77100, 0.77183, 0.77267,
        0.77350, 0.77432, 0.77515, 0.77597, 0.77680, 0.77761, 0.77843, 0.77924,
        0.78006, 0.78087, 0.78167, 0.78248, 0.78328, 0.78408, 0.78488, 0.78568,
        0.78647, 0.78726, 0.78805, 0.78884, 0.78962, 0.79040, 0.79118, 0.79196,
        0.79274, 0.79351, 0.79428, 0.79505, 0.79582, 0.79658, 0.79735, 0.79811,
        0.79887, 0.79962, 0.80038, 0.80113, 0.80188, 0.80263, 0.80337, 0.80412,
        0.80486, 0.80560, 0.80634, 0.80707, 0.80780, 0.80854, 0.80926, 0.80999,
        0.81072, 0.81144, 0.81216, 0.81288, 0.81360, 0.81431, 0.81503, 0.81574,
        0.81645, 0.81715, 0.81786, 0.81856, 0.81926, 0.81996, 0.82066, 0.82135,
        0.82205, 0.82274, 0.82343, 0.82412, 0.82480, 0.82549, 0.82617, 0.82685,
        0.82753, 0.82820, 0.82888, 0.82955, 0.83022, 0.83089, 0.83155, 0.83222,
        0.83288, 0.83354, 0.83420, 0.83486, 0.83552, 0.83617, 0.83682, 0.83747,
        0.83812, 0.83877, 0.83941, 0.84005, 0.84069, 0.84133, 0.84197, 0.84261,
        0.84324, 0.84387, 0.84450, 0.84513, 0.84576, 0.84639, 0.84701, 0.84763,
        0.84825, 0.84887, 0.84949, 0.85010, 0.85071, 0.85132, 0.85193, 0.85254,
        0.85315, 0.85375, 0.85436, 0.85496, 0.85556, 0.85615, 0.85675, 0.85735,
        0.85794, 0.85853, 0.85912, 0.85971, 0.86029, 0.86088, 0.86146, 0.86204,
        0.86262, 0.86320, 0.86378, 0.86435, 0.86493, 0.86550, 0.86607, 0.86664,
        0.86720, 0.86777, 0.86833, 0.86889, 0.86945, 0.87001, 0.87057, 0.87113,
        0.87168, 0.87223, 0.87278, 0.87333, 0.87388, 0.87443, 0.87497, 0.87552,
        0.87606, 0.87660, 0.87714, 0.87768, 0.87821, 0.87875, 0.87928, 0.87981,
        0.88034, 0.88087, 0.88140, 0.88192, 0.88244, 0.88297, 0.88349, 0.88401,
        0.88453, 0.88504, 0.88556, 0.88607, 0.88658, 0.88709, 0.88760, 0.88811,
        0.88862, 0.88912, 0.88963, 0.89013, 0.89063, 0.89113, 0.89163, 0.89212,
        0.89262, 0.89311, 0.89360, 0.89409, 0.89458, 0.89507, 0.89556, 0.89604,
        0.89653, 0.89701, 0.89749, 0.89797, 0.89845, 0.89892, 0.89940, 0.89987,
        0.90035, 0.90082, 0.90129, 0.90176, 0.90222, 0.90269, 0.90316, 0.90362,
        0.90408, 0.90454, 0.90500, 0.90546, 0.90592, 0.90637, 0.90683, 0.90728,
        0.90773, 0.90818, 0.90863, 0.90908, 0.90952, 0.90997, 0.91041, 0.91085,
        0.91130, 0.91173, 0.91217, 0.91261, 0.91305, 0.91348, 0.91392, 0.91435,
        0.91478, 0.91521, 0.91564, 0.91606, 0.91649, 0.91691, 0.91734, 0.91776,
        0.91818, 0.91860, 0.91902, 0.91944, 0.91985, 0.92027, 0.92068, 0.92109,
        0.92150, 0.92191, 0.92232, 0.92273, 0.92314, 0.92354, 0.92395, 0.92435,
        0.92475, 0.92515, 0.92555, 0.92595, 0.92634, 0.92674, 0.92713, 0.92753,
        0.92792, 0.92831, 0.92870, 0.92909, 0.92947, 0.92986, 0.93025, 0.93063,
        0.93101, 0.93139, 0.93177, 0.93215, 0.93253, 0.93291, 0.93328, 0.93366,
        0.93403, 0.93440, 0.93478, 0.93515, 0.93551, 0.93588, 0.93625, 0.93661,
        0.93698, 0.93734, 0.93770, 0.93807, 0.93843, 0.93878, 0.93914, 0.93950,
        0.93986, 0.94021, 0.94056, 0.94092, 0.94127, 0.94162, 0.94197, 0.94231,
        0.94266, 0.94301, 0.94335, 0.94369, 0.94404, 0.94438, 0.94472, 0.94506,
        0.94540, 0.94573, 0.94607, 0.94641, 0.94674, 0.94707, 0.94740, 0.94774,
        0.94807, 0.94839, 0.94872, 0.94905, 0.94937, 0.94970, 0.95002, 0.95035,
        0.95067, 0.95099, 0.95131, 0.95163, 0.95194, 0.95226, 0.95257, 0.95289,
        0.95320, 0.95351, 0.95383, 0.95414, 0.95445, 0.95475, 0.95506, 0.95537,
        0.95567, 0.95598, 0.95628, 0.95658, 0.95688, 0.95718, 0.95748, 0.95778,
        0.95808, 0.95838, 0.95867, 0.95897, 0.95926, 0.95955, 0.95984, 0.96013,
        0.96042, 0.96071, 0.96100, 0.96129, 0.96157, 0.96186, 0.96214, 0.96242,
        0.96271, 0.96299, 0.96327, 0.96355, 0.96382, 0.96410, 0.96438, 0.96465,
        0.96493, 0.96520, 0.96547, 0.96574, 0.96602, 0.96629, 0.96655, 0.96682,
        0.96709, 0.96735, 0.96762, 0.96788, 0.96815, 0.96841, 0.96867, 0.96893,
        0.96919, 0.96945, 0.96971, 0.96996, 0.97022, 0.97047, 0.97073, 0.97098,
        0.97123, 0.97149, 0.97174, 0.97199, 0.97223, 0.97248, 0.97273, 0.97297,
        0.97322, 0.97346, 0.97371, 0.97395, 0.97419, 0.97443, 0.97467, 0.97491,
        0.97515, 0.97539, 0.97562, 0.97586, 0.97609, 0.97633, 0.97656, 0.97679,
        0.97702, 0.97725, 0.97748, 0.97771, 0.97794, 0.97817, 0.97839, 0.97862,
        0.97884, 0.97907, 0.97929, 0.97951, 0.97973, 0.97995, 0.98017, 0.98039,
        0.98061, 0.98082, 0.98104, 0.98125, 0.98147, 0.98168, 0.98189, 0.98211,
        0.98232, 0.98253, 0.98274, 0.98295, 0.98315, 0.98336, 0.98357, 0.98377,
        0.98398, 0.98418, 0.98438, 0.98458, 0.98478, 0.98498, 0.98518, 0.98538,
        0.98558, 0.98578, 0.98597, 0.98617, 0.98636, 0.98656, 0.98675, 0.98694,
        0.98714, 0.98733, 0.98752, 0.98771, 0.98789, 0.98808, 0.98827, 0.98845,
        0.98864, 0.98882, 0.98901, 0.98919, 0.98937, 0.98955, 0.98973, 0.98991,
        0.99009, 0.99027, 0.99045, 0.99063, 0.99080, 0.99098, 0.99115, 0.99133,
        0.99150, 0.99167, 0.99184, 0.99201, 0.99218, 0.99235, 0.99252, 0.99269,
        0.99285, 0.99302, 0.99319, 0.99335, 0.99351, 0.99368, 0.99384, 0.99400,
        0.99416, 0.99432, 0.99448, 0.99464, 0.99480, 0.99495, 0.99511, 0.99527,
        0.99542, 0.99558, 0.99573, 0.99588, 0.99603, 0.99619, 0.99634, 0.99649,
        0.99664, 0.99678, 0.99693, 0.99708, 0.99722, 0.99737, 0.99751, 0.99766,
        0.99780, 0.99794, 0.99809, 0.99823, 0.99837, 0.99851, 0.99865, 0.99879,
        0.99892, 0.99906, 0.99920, 0.99933, 0.99947, 0.99960, 0.99974, 0.99987,
        1.00000
    ]

    def __init__(self, trainable: bool = False, table_count: int = 4096, **kwargs):
        """
        Args:
            table_count: Table resolution (the table has table_count+1 entries).
        """
        super().__init__(trainable, **kwargs)
        self.table_count = table_count

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add ``_tm_tone_tables`` to metadata: (N, table_count+1), or (1, table_count+1) if uniform."""
        if '_tm_tone_tables' in metadata:
            return

        N = image_shape[0]
        device = metadata.device

        both_uniform = (metadata.is_uniform('profile_tone_curve')
                        and metadata.is_uniform('render_baseline_exposure')
                        and ('exposure' not in metadata or metadata.is_uniform('exposure'))
                        and ('colorimetric_reference' not in metadata
                             or metadata.is_uniform('colorimetric_reference')))

        if both_uniform:
            tone_curves = [metadata.per_image('profile_tone_curve')[0]]
        else:
            tone_curves = metadata.per_image('profile_tone_curve')
        total_exposures = self._total_exposures(metadata, len(tone_curves))

        output_referred = self._output_referred_flags(metadata, len(tone_curves))
        tone_tables = self._build_batched_tone_tables(
            tone_curves, total_exposures, device, output_referred)
        metadata.add('_tm_tone_tables', tone_tables, uniform=both_uniform)

    @staticmethod
    def _total_exposures(metadata: Metadata, n: int) -> List[float]:
        """Per-image exposure + render_baseline_exposure.

        The total feeds both the exposure ramp and the exposure tone function.
        """
        def as_float(v):
            if v is None:
                return 0.0
            if isinstance(v, torch.Tensor):
                return float(v.flatten()[0].item()) if v.numel() else 0.0
            return float(v)

        def as_tensor(v):
            if isinstance(v, torch.Tensor):
                return _host_f64(v.reshape(-1)[0]) if v.numel() else torch.zeros((), dtype=torch.float64)
            return torch.tensor(as_float(v), dtype=torch.float64)

        baseline = metadata.per_image('render_baseline_exposure')
        try:
            user = metadata.per_image('exposure')
        except (KeyError, AttributeError):
            user = []
        out = []
        for i in range(n):
            b = baseline[i] if i < len(baseline) else baseline[0]
            u = (user[i] if i < len(user) else user[0]) if user else 0.0
            if any(isinstance(v, torch.Tensor) and v.requires_grad for v in (b, u)):
                out.append(as_tensor(b) + as_tensor(u))      # learnable: same float64 sum, kept as a tensor
            else:
                out.append(as_float(b) + as_float(u))
        return out

    @staticmethod
    def _output_referred_flags(metadata: Metadata, n: int) -> List[bool]:
        """Per-image IsOutputReferred() = (ColorimetricReference != 0).

        For output-referred profiles the DNG SDK uses an identity tone curve, since the data is
        already tone-mapped.
        """
        try:
            refs = metadata.per_image('colorimetric_reference')
        except (KeyError, AttributeError):
            return [False] * n
        out = []
        for i in range(n):
            v = refs[i] if i < len(refs) else None
            if isinstance(v, torch.Tensor):
                v = v.flatten()[0].item() if v.numel() else 0
            try:
                out.append(int(v) != 0)
            except (TypeError, ValueError):
                out.append(False)
        return out

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Tone-map an (N, C, H, W) batch with per-image tone tables."""
        batch_size = x.shape[0]
        device = x.device

        if '_tm_tone_tables' in metadata:
            tone_tables = metadata.get('_tm_tone_tables')
            if tone_tables.shape[0] == 1 and batch_size > 1:
                tone_tables = tone_tables.expand(batch_size, -1)
        else:
            tone_curves = metadata.per_image('profile_tone_curve')
            total_exposures = self._total_exposures(metadata, len(tone_curves))
            output_referred = self._output_referred_flags(metadata, len(tone_curves))
            tone_tables = self._build_batched_tone_tables(
                tone_curves, total_exposures, device, output_referred)

        return self._apply_batched_tone_mapping(x, tone_tables)

    def _dng_function_exposure_tone_evaluate(
        self, x: torch.Tensor, exposure: torch.Tensor
    ) -> torch.Tensor:
        """DNG exposure tone function. x: (table_count+1, N), exposure: (N,)."""
        exposure = exposure.unsqueeze(0)

        # Identity for exposure >= 0
        is_nop = exposure >= 0.0

        slope = torch.pow(2.0, exposure)
        a = 16.0 / 9.0 * (1.0 - slope)
        b = slope - 0.5 * a
        c = 1.0 - a - b
        
        # x <= 0.25: x * slope; above: quadratic shoulder
        low_region = x * slope
        high_region = (a * x + b) * x + c
        
        result = torch.where(x <= 0.25, low_region, high_region)
        
        result = torch.where(is_nop, x, result)
        return result

    def _parse_profile_curve(self, profile_curve, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split a profile tone curve into (x_points, y_points).

        Accepts None (ACR3 default, y values at evenly spaced x), interleaved [x0, y0, x1, y1, ...],
        (x, y) tuples, or an (N, 2) array. Falls back to ACR3 if it cannot be parsed.
        """
        if profile_curve is None:
            y_points = torch.tensor(self.ACR3_CURVE, dtype=torch.float32, device=device)
            x_points = torch.linspace(0.0, 1.0, len(y_points), device=device)
            return x_points, y_points
        
        if isinstance(profile_curve, torch.Tensor):
            curve_data = profile_curve.to(device).float().reshape(-1)
        else:
            try:
                curve_data = torch.tensor(profile_curve, dtype=torch.float32, device=device).reshape(-1)
            except (ValueError, TypeError):
                _warn_once("parse", f"unable to parse the profile tone curve {profile_curve!r}",
                           "using the ACR3 default curve.")
                y_points = torch.tensor(self.ACR3_CURVE, dtype=torch.float32, device=device)
                x_points = torch.linspace(0.0, 1.0, len(y_points), device=device)
                return x_points, y_points
        
        if curve_data.numel() < 4:  # need at least 2 points
            _warn_once("insufficient", f"the profile tone curve has too few points ({curve_data.numel() // 2})",
                       "using the ACR3 default curve.")
            y_points = torch.tensor(self.ACR3_CURVE, dtype=torch.float32, device=device)
            x_points = torch.linspace(0.0, 1.0, len(y_points), device=device)
            return x_points, y_points
        
        x_points = curve_data[0::2]
        y_points = curve_data[1::2]
        return x_points, y_points

    def _build_batched_tone_tables(
        self, 
        tone_curves: List, 
        baseline_exposures: List,
        device: torch.device,
        output_referred: Optional[List[bool]] = None,
    ) -> torch.Tensor:
        """Build the (N, table_count+1) tone tables: exposure tone function, clip to [0, 1], profile tone curve.

        Args:
            tone_curves: per-image profile tone curves (None allowed).
            baseline_exposures: per-image total exposure (exposure + render_baseline_exposure).
            output_referred: per-image IsOutputReferred() flags; where True the profile curve is
                identity and only the exposure tone function applies.
        """
        batch_size = len(tone_curves)
        if output_referred is None:
            output_referred = [False] * batch_size
        
        exposure_vals = []
        for exp in baseline_exposures:
            if exp is None:
                exposure_vals.append(0.0)
            elif isinstance(exp, torch.Tensor):
                exposure_vals.append(float(exp.detach().reshape(-1)[0]))
            else:
                exposure_vals.append(float(exp))
        
        if any(isinstance(e, torch.Tensor) and e.requires_grad for e in baseline_exposures):
            exposures = torch.stack([_host_f64(e).reshape(-1)[0] if isinstance(e, torch.Tensor)
                                     else torch.tensor(float(e or 0.0), dtype=torch.float64)
                                     for e in baseline_exposures]).to(dtype=torch.float32).to(device)
        else:
            exposures = torch.tensor(exposure_vals, dtype=torch.float32, device=device)
        
        # Table positions in [0, 1], shape (table_count+1,), expanded to (table_count+1, N)
        x_table = torch.linspace(0.0, 1.0, self.table_count + 1, device=device)
        x_expanded = x_table.unsqueeze(1).expand(-1, batch_size)

        y1 = self._dng_function_exposure_tone_evaluate(x_expanded, exposures)
        y1_clamped = bounded(y1, 0.0, 1.0)

        # Per image: curves differ in their number of control points.
        tone_tables = torch.zeros(batch_size, self.table_count + 1, dtype=torch.float32, device=device)

        for i in range(batch_size):
            if output_referred[i]:
                # Output-referred: identity profile curve, only the exposure tone remains.
                tone_tables[i] = y1_clamped[:, i]
                continue
            pts = self._curve_points_host(tone_curves[i])
            curve = tone_curves[i]
            if (pts is not None and self._sdk_curve_is_valid(*pts) and isinstance(curve, torch.Tensor)
                    and curve.requires_grad):
                # A learnable ProfileToneCurve: the same spline with a gradient to its points.
                flat = _host_f64(curve).reshape(-1)
                X, Y = flat[0::2], flat[1::2]
                tone_tables[i] = self._sdk_spline_evaluate(X, Y, spline_slopes_torch(X, Y), y1_clamped[:, i])
            elif pts is not None and self._sdk_curve_is_valid(*pts):
                # ProfileToneCurve: the DNG SDK fits a C2 cubic spline through the points, not a polyline.
                X, Y = pts
                tone_tables[i] = self._sdk_spline_evaluate(X, Y, self._sdk_spline_slopes(X, Y),
                                                           y1_clamped[:, i])
            else:
                # ACR3 default table (the DNG SDK also falls back to it for an invalid curve), linearly interpolated.
                x_points, y_points = self._parse_profile_curve(None, device)
                tone_tables[i] = self._torch_interp(y1_clamped[:, i], x_points, y_points)

        return tone_tables

    @staticmethod
    def _curve_points_host(profile_curve) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """ProfileToneCurve control points as float64 host arrays, or None if absent or malformed.

        The points are host data from the DNG tag; at most a tiny copy, done in metadata preprocessing.
        """
        if profile_curve is None:
            return None
        if isinstance(profile_curve, torch.Tensor):
            flat = _host_f64(profile_curve.detach()).reshape(-1).numpy()
        else:
            try:
                flat = np.asarray(profile_curve, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                return None
        if flat.size < 4 or flat.size % 2:
            return None
        return flat[0::2], flat[1::2]

    @staticmethod
    def _sdk_curve_is_valid(xs: np.ndarray, ys: np.ndarray) -> bool:
        """Validity check: >= 2 finite points in [0, 1], x strictly increasing."""
        if xs.size < 2 or xs.size != ys.size:
            return False
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            return False
        if (xs < 0).any() or (xs > 1).any() or (ys < 0).any() or (ys > 1).any():
            return False
        return bool((xs[1:] > xs[:-1]).all())

    @staticmethod
    def _sdk_spline_slopes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Slopes of the C2 cubic spline through (X, Y), zero second derivative at both ends (float64)."""
        n = len(X)
        S = np.zeros(n)
        A = X[1] - X[0]
        B = (Y[1] - Y[0]) / A
        S[0] = B
        for j in range(2, n):
            C = X[j] - X[j - 1]
            D = (Y[j] - Y[j - 1]) / C
            S[j - 1] = (B * C + D * A) / (A + C)
            A, B = C, D
        S[n - 1] = 2.0 * B - S[n - 2]
        S[0] = 2.0 * S[0] - S[1]
        if n > 2:
            E = np.zeros(n)
            F = np.zeros(n)
            G = np.zeros(n)
            F[0] = 0.5
            E[n - 1] = 0.5
            G[0] = 0.75 * (S[0] + S[1])
            G[n - 1] = 0.75 * (S[n - 2] + S[n - 1])
            for j in range(1, n - 1):
                A = (X[j + 1] - X[j - 1]) * 2.0
                E[j] = (X[j + 1] - X[j]) / A
                F[j] = (X[j] - X[j - 1]) / A
                G[j] = 1.5 * S[j]
            for j in range(1, n):
                A = 1.0 - F[j - 1] * E[j]
                if j != n - 1:
                    F[j] /= A
                G[j] = (G[j] - G[j - 1] * E[j]) / A
            for j in range(n - 2, -1, -1):
                G[j] = G[j] - F[j] * G[j + 1]
            S = G
        return S

    @staticmethod
    def _sdk_spline_evaluate(X: np.ndarray, Y: np.ndarray, S: np.ndarray,
                             query: torch.Tensor) -> torch.Tensor:
        """Evaluate the spline on ``query``.

        Segment j (X[j-1] < x <= X[j]) is the cubic Bezier with control values
        Y0, Y0 + S0*A, Y1 - S1*A, Y1; outside [X0, Xn] the end values are held.
        """
        dev = query.device
        # float64 math stays on the host (no MPS float64); only the result goes back to the device.
        Xt = torch.as_tensor(X, dtype=torch.float64).contiguous()
        Yt = torch.as_tensor(Y, dtype=torch.float64)
        St = torch.as_tensor(S, dtype=torch.float64)
        q = _host_f64(query)
        j = torch.clamp(torch.searchsorted(Xt, q.contiguous(), right=False), 1, len(X) - 1)
        x0, x1 = Xt[j - 1], Xt[j]
        y0, y1 = Yt[j - 1], Yt[j]
        s0, s1 = St[j - 1], St[j]
        A = x1 - x0
        B = (q - x0) / A
        C = (x1 - q) / A
        D = ((y0 * (2.0 - C + B) + (s0 * A * B)) * (C * C)) + \
            ((y1 * (2.0 - B + C) - (s1 * A * C)) * (B * B))
        D = torch.where(q <= Xt[0], Yt[0], torch.where(q >= Xt[-1], Yt[-1], D))
        return D.to(dtype=query.dtype).to(dev)   # cast on the host: MPS has no float64, also in backward

    def _torch_interp(
        self, x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor
    ) -> torch.Tensor:
        """1D linear interpolation like ``np.interp``. x: (M,) queries, xp: sorted knots, fp: values."""
        # Branchless (no boolean-mask scatter, which forces a host sync on CUDA): interpolate
        # everything, then overwrite the out-of-range points with torch.where.
        # x is the (table_count+1,) table-build input, so the contiguous() copy searchsorted needs is cheap.
        indices = torch.searchsorted(xp, x.contiguous(), right=False)
        indices = torch.clamp(indices, 1, len(xp) - 1)

        x0 = xp[indices - 1]
        x1 = xp[indices]
        y0 = fp[indices - 1]
        y1 = fp[indices]

        # Safe denominator: degenerate (x1 == x0) intervals must not give inf/NaN in forward or backward.
        span_valid = x1 != x0
        safe_span = torch.where(span_valid, x1 - x0, torch.ones_like(x1))
        t = torch.where(span_valid, (x - x0) / safe_span, torch.zeros_like(x))
        result = y0 + t * (y1 - y0)

        # Hold the end values outside the knots; low then high, so a degenerate xp resolves to fp[-1].
        result = torch.where(x <= xp[0], fp[0], result)
        result = torch.where(x >= xp[-1], fp[-1], result)

        return result

    def _batched_table_interpolate(
        self, values: torch.Tensor, tone_tables: torch.Tensor
    ) -> torch.Tensor:
        """Linear table lookup matching the DNG SDK 1D table interpolation. values: (N, ...), tone_tables: (N, table_count+1)."""
        # Clip first: out-of-range values give wild fractional indices.
        # Backward: true derivative, or identity in straight_through; same output in every case. In soft
        # mode the callers pass in-range values (the continuation is added around the whole tone map), so
        # this is a plain clip.
        vals = bounded(values, 0.0, 1.0) if self.leaky else self._clip(values)

        table_count = tone_tables.shape[1] - 1
        y = vals * table_count

        index = torch.floor(y).int()
        fract = y - index.float()

        # x = 1.0 reads the last entry; the DNG SDK table carries a copy of it so index + 1 stays valid.
        index = torch.clamp(index, 0, table_count)
        index_high = torch.clamp(index + 1, 0, table_count)

        batch_size = tone_tables.shape[0]

        # Gather without a full-resolution int64 batch-index tensor.
        if batch_size == 1:
            table = tone_tables[0]
            values_low = table[index]
            values_high = table[index_high]
        else:
            # Per-image tables: fold the batch index into a flat offset, one 1-D gather.
            n_entries = tone_tables.shape[1]
            view_shape = (-1,) + (1,) * (values.dim() - 1)
            offsets = (torch.arange(batch_size, device=values.device, dtype=torch.int32)
                       * n_entries).view(view_shape)
            flat_table = tone_tables.reshape(-1)
            values_low = flat_table[(index + offsets).reshape(-1)].view_as(values)
            values_high = flat_table[(index_high + offsets).reshape(-1)].view_as(values)

        # No at_end branch: at x = 1 fract = 0 and both entries are the last.
        result = values_low + fract * (values_high - values_low)

        return result

    def _batched_rgb_tone_case(
        self, 
        r: torch.Tensor, 
        g: torch.Tensor, 
        b: torch.Tensor,
        tone_tables: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """RGBTone for the ordering where r and b are the extremes and g lies between. r, g, b: (N, H, W)."""
        rr = self._batched_table_interpolate(r, tone_tables)
        bb = self._batched_table_interpolate(b, tone_tables)
        
        # gg = bb + (rr - bb) * (g - b) / (r - b)
        # Safe denominator: torch.where evaluates both branches in backward, and 0/0 at r == b would give NaN gradients.
        safe_denom = torch.where(r != b, r - b, torch.ones_like(r))
        ratio = torch.where(r != b, (g - b) / safe_denom, torch.zeros_like(r))
        gg = bb + (rr - bb) * ratio

        return rr, gg, bb

    def _batched_rgb_tone_canonical(
        self,
        rgb: torch.Tensor,
        tone_tables: torch.Tensor,
    ) -> torch.Tensor:
        """The DNG SDK ``RGBTone`` macro in canonical (sorted) form. rgb: clipped (N, 3, H, W).

        The max and min channels go through the table and the middle one keeps its relative position,

            mid' = min' + (max' - min') * (mid - min) / (max - min)

        The SDK spells this out as seven cases, one per ordering of (R, G, B). Ranking the channels per
        pixel collapses them into one evaluation with the same formula and operation order, and only
        two table interpolations.
        """
        # Rank the channels in closed form instead of sorting (same as a stable descending sort, earlier
        # channel wins ties). It is elementwise and avoids a large index tensor; ranks fit in int8.
        #     rank_r = (g > r) + (b > r)
        #     rank_g = (r >= g) + (b > g)
        #     rank_b = (r >= b) + (g >= b)
        r = rgb[:, 0]
        g = rgb[:, 1]
        b = rgb[:, 2]
        r_ge_g = r >= g
        r_ge_b = r >= b
        g_ge_b = g >= b
        rank_r = (~r_ge_g).to(torch.int8) + (~r_ge_b).to(torch.int8)
        rank_g = r_ge_g.to(torch.int8) + (~g_ge_b).to(torch.int8)
        rank_b = r_ge_b.to(torch.int8) + g_ge_b.to(torch.int8)

        def _pick(k: int) -> torch.Tensor:
            """The channel whose rank is k (0 = max, 1 = mid, 2 = min)."""
            return torch.where(rank_r == k, r, torch.where(rank_g == k, g, b))

        mx = _pick(0)
        mid = _pick(1)
        mn = _pick(2)

        mx_t = self._batched_table_interpolate(mx, tone_tables)
        mn_t = self._batched_table_interpolate(mn, tone_tables)

        # Safe denominator: torch.where evaluates both branches in backward, and 0/0 at max == min would give NaN gradients.
        spread_valid = mx != mn
        safe_denom = torch.where(spread_valid, mx - mn, torch.ones_like(mx))
        ratio = torch.where(spread_valid, (mid - mn) / safe_denom, torch.zeros_like(mx))
        mid_t = mn_t + (mx_t - mn_t) * ratio
        if self.leaky:
            # Where max == min the ratio is undefined and mid would get no gradient although it equals them;
            # use the table value of its own input there.
            mid_t = torch.where(spread_valid, mid_t, self._batched_table_interpolate(mid, tone_tables))

        # Put (max', mid', min') back on their source channels via the ranks.
        def _place(rank: torch.Tensor) -> torch.Tensor:
            return torch.where(rank == 0, mx_t, torch.where(rank == 1, mid_t, mn_t))

        return torch.stack([_place(rank_r), _place(rank_g), _place(rank_b)], dim=1)

    def _soft_tables(self, tone_tables: torch.Tensor) -> torch.Tensor:
        """Soft mode: tone tables with slope eps (= soft_tail) on the flat segments of the curve.

        ``T_soft(v) = T(v) + eps * G(v)`` where G is the length of the flat part of the curve up to v, minus the
        length of the flat start (a segment is flat when two neighbouring table entries are equal).
        G is piecewise linear with knots at the table entries, so the table of ``T_soft`` is exact.
        * Flat start (output constant from v = 0): G < 0 below its end, so the curve continues with slope eps
          downwards from the end of the flat part; nothing above it changes.
        * Flat end (output constant up to v = 1): the curve continues with slope eps upwards from its start.
        * A flat segment in the interior: slope eps inside it, and everything above it moves up by
          eps * (its length); the curve stays continuous and monotone.
        A table without flat segments is returned unchanged (bit for bit). The flat-segment mask carries no gradient.
        """
        from ..kernels.differentiable_ops import soft_params
        eps = soft_params(self.clip_softness, self.soft_tail)[1]
        t = tone_tables.detach()
        count = t.shape[1] - 1
        flat = t[:, 1:] == t[:, :-1]                                               # (N, count)
        if flat.device.type == 'mps':
            flat = flat.cpu()                      # float64 math on the host: Metal has no float64 (tables are small)
        h = torch.cat([torch.zeros_like(flat[:, :1], dtype=torch.float64),
                       torch.cumsum(flat.to(torch.float64), dim=1)], dim=1) / count
        lead = torch.cumprod(flat.to(torch.float64), dim=1).sum(dim=1, keepdim=True) / count
        g = (h - lead).to(tone_tables.dtype).to(tone_tables.device)
        return tone_tables + eps * g

    def _apply_batched_tone_mapping(
        self, images: torch.Tensor, tone_tables: torch.Tensor
    ) -> torch.Tensor:
        """Apply per-image tone tables to (N, C, H, W) images (RGBTone when C == 3)."""
        if self.leaky:
            # Soft mode: tone map of the clipped soft value plus its tail per channel, flat curve parts get slope eps (see _soft_tables).
            from ..kernels.differentiable_ops import leaky_wrap
            tables = self._soft_tables(tone_tables)
            if images.dim() == 4 and images.shape[1] == 3:
                g = lambda c: self._batched_rgb_tone_canonical(c, tables)
            else:
                g = lambda c: self._batched_table_interpolate(c, tables)
            return leaky_wrap(g, images, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
        if images.dim() == 4 and images.shape[1] == 3:
            # Exact clip; its gradient follows the mode.
            rgb = self._clip(images)
            out = self._batched_rgb_tone_canonical(rgb, tone_tables)
        else:
            pinned_images = self._clip(images)
            out = self._batched_table_interpolate(pinned_images, tone_tables)
        if not self.clip_grad:
            # straight_through: the curve holds its end values below 0 and from 1 on (the table's last entry
            # is repeated, so its slope at 1 is 0); pass the gradient through these ends per channel too.
            ends = (images < 0.0) | (images >= 1.0)
            out = torch.where(ends, self._keep_gradient(images, out), out)
        return out

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(trainable={self.trainable}, '
                f'table_count={self.table_count})')


def create_tone_mapping_module(trainable: bool = False, table_count: int = 4096) -> ToneMap:
    """Create a ToneMap module."""
    return ToneMap(trainable=trainable, table_count=table_count)