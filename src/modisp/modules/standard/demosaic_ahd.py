"""AHD demosaic (Hirakawa & Parks 2005, after dcraw's ``ahd_interpolate``) for 2x2 Bayer mosaics.

Used by ``Demosaic(algorithm="ahd")``, the default for Bayer CFAs. (N, 1, H, W) Bayer mosaic in [0, 1]
-> (N, 3, H, W) camera RGB in [0, 1].

The mosaic is white-balanced before interpolation and un-balanced afterwards, so neutral detail has
color differences near 0, as color-difference interpolation assumes.

AHD works in float; only the bilinear demosaic rounds to the 16-bit grid. The result is clipped to [0, 1]
through ``Stage._clip``.
"""

from typing import List, Tuple

import torch
from torch import Tensor

from ...crops.geometry import Geometry
from ...crops.planner import crop_plans
from ...metadata.batch import Metadata
from ..supplemental._spatial import reflect_pad, taps
from . import demosaic as _dm
from ..kernels.differentiable_ops import bounded

# Linear sRGB (D65) -> XYZ, used only for the CIELAB homogeneity test.
_RGB_TO_XYZ = (
    (0.412453, 0.357580, 0.180423),
    (0.212671, 0.715160, 0.072169),
    (0.019334, 0.119193, 0.950227),
)
_WHITE_D65 = (0.950456, 1.0, 1.088754)

# Large no-grad renders run in strips; this only bounds memory, the result is identical.
_STRIP_ROWS = 512
_STRIP_MIN_PIXELS = 4_000_000

# Receptive field: green 2, color differences 1, homogeneity 1, 3x3 sum 1.
AHD_MARGIN = 5


class AHDInterpolation:
    """The AHD methods of ``Demosaic``.

    Input and output are clipped to [0, 1] through ``Stage._clip``. The mosaic is reflect-padded by 5 px,
    keeping the CFA phase, so a crop with a 5 px margin matches the full render.

    Gradients: only through the selected interpolation; the homogeneity map is piecewise constant and ties
    split evenly.
    """

    _PAD = AHD_MARGIN

    def _ahd_forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """(N, 1, H, W) Bayer -> (N, 3, H, W)."""
        N = x.shape[0]
        if '_cfa_pattern_ids' in metadata:
            cfa_ids = metadata.get('_cfa_pattern_ids')
            if cfa_ids.shape[0] == 1 and N > 1:
                cfa_ids = cfa_ids.expand(N)
        else:
            cfa_ids = self._extract_cfa_ids(metadata, N, x.device)
        cfa_ids = cfa_ids.to(x.device)
        plans = crop_plans(metadata)
        if plans is not None:
            rows = torch.tensor([p.window.top & 1 for p in plans], device=x.device)
            cols = torch.tensor([p.window.left & 1 for p in plans], device=x.device)
            cfa_ids = _dm._CFA_ID_SHIFTED_CPU.to(x.device)[cfa_ids, rows, cols]

        gains = self._wb_gains(metadata, N, x) if self.balance_mosaic else None

        # Per-image extents, so padded mixed-size batches match single renders.
        H, W = x.shape[-2:]
        extents = Geometry.of(metadata, N).input_extents(H, W)
        if all(e == (H, W) for e in extents):
            return self.ahd(x, cfa_ids, gains)
        out = x.new_zeros((N, 3, H, W))
        for i, (h, w) in enumerate(extents):
            out[i, :, :h, :w] = self.ahd(x[i:i + 1, :, :h, :w], cfa_ids[i:i + 1],
                                         None if gains is None else gains[i:i + 1])[0]
        return out

    @staticmethod
    def _wb_gains(metadata: Metadata, N: int, x: Tensor):
        """(N, 3) gains (G/R, 1, G/B) from the camera neutral, or None if there is none."""
        for key in ('camera_neutral', 'as_shot_neutral'):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                continue
            if not vals or len(vals) < N or any(v is None for v in vals[:N]):
                continue
            rows = [v.flatten()[:3].to(x) if isinstance(v, torch.Tensor)
                    else torch.as_tensor([float(c) for c in list(v)[:3]], dtype=x.dtype, device=x.device)
                    for v in vals[:N]]
            if any(r.numel() != 3 for r in rows):
                return None
            neutral = bounded(torch.stack(rows), 1e-6)
            return neutral[:, 1:2] / neutral
        return None

    def ahd(self, x: Tensor, cfa_ids: Tensor, gains=None) -> Tensor:
        """AHD of (N, 1, H, W) Bayer data.

        Args:
            cfa_ids: (N,) CFA of pixel (0, 0): 0 RGGB, 1 BGGR, 2 GRBG, 3 GBRG.
            gains: (N, 3) applied to the mosaic and divided out of the result.
        """
        P = self._PAD
        m = self._clip(x[:, 0], 0.0, 1.0)      # the clip follows the mode
        H, W = m.shape[-2:]
        if gains is not None:
            roles = _dm._position_roles(cfa_ids.to(m.device), H, W, m.device).long()   # 0 R, 1-2 G, 3 B
            colour = torch.tensor([0, 1, 1, 2], device=m.device)[roles]
            m = m * torch.gather(gains, 1, colour.flatten(1)).view_as(m)
        if H > P and W > P:
            mp = reflect_pad(m.unsqueeze(1), P)[:, 0]
        else:                                         # too small to reflect
            mp = self._cfa_aware_pad(m, P)
        ids = _dm._CFA_ID_SHIFTED_CPU.to(m.device)[cfa_ids, P & 1, P & 1]   # CFA id of padded pixel (0, 0)

        if torch.is_grad_enabled() and (m.requires_grad or any(p.requires_grad for p in self.parameters())) \
                or H * W * m.shape[0] < _STRIP_MIN_PIXELS:
            rgb = self._ahd_padded(mp, ids)
        else:
            rgb = m.new_empty((m.shape[0], 3, H, W))
            for top in range(0, H, _STRIP_ROWS):
                bottom = min(H, top + _STRIP_ROWS)
                strip_ids = _dm._CFA_ID_SHIFTED_CPU.to(m.device)[ids, top & 1, 0]
                rgb[:, :, top:bottom] = self._ahd_padded(mp[:, top:bottom + 2 * P], strip_ids)

        if gains is not None:
            rgb = rgb / gains.view(-1, 3, 1, 1)
        return self._clip(rgb, 0.0, 1.0)

    def _ahd_padded(self, mp: Tensor, ids: Tensor) -> Tensor:
        """AHD of a padded mosaic (N, H + 2P, W + 2P); returns the unpadded (N, 3, H, W)."""
        P = self._PAD
        Hp, Wp = mp.shape[-2:]
        roles = _dm._position_roles(ids, Hp, Wp, mp.device)
        is_r, g_r_row, g_b_row, is_b = roles == 0, roles == 1, roles == 2, roles == 3
        is_g = g_r_row | g_b_row

        # Green per direction: gradient-corrected, clipped to the range of its two neighbors.
        t = taps(mp, 2)
        greens = []
        for (a, b), (aa, bb) in ((((0, -1), (0, 1)), ((0, -2), (0, 2))),
                                 (((-1, 0), (1, 0)), ((-2, 0), (2, 0)))):
            n1, n2 = t(*a), t(*b)
            g = (n1 + n2) * 0.5 + (2.0 * mp - t(*aa) - t(*bb)) * 0.25
            g = self._keep_gradient(g, torch.minimum(torch.maximum(g, torch.minimum(n1, n2)), torch.maximum(n1, n2)))
            greens.append(torch.where(is_g, mp, g))

        # Red/blue from color differences, per direction.
        rgbs = [self._fill_red_blue(mp, g, is_r, is_b, g_r_row, g_b_row) for g in greens]

        # Selection by homogeneity; ties average both directions.
        with torch.no_grad():
            hom_h, hom_v = self._homogeneity([self._lab(rgb) for rgb in rgbs])
        pick_h = (hom_h > hom_v).unsqueeze(1)
        pick_v = (hom_v > hom_h).unsqueeze(1)
        rgb = torch.where(pick_h, rgbs[0], torch.where(pick_v, rgbs[1], (rgbs[0] + rgbs[1]) * 0.5))
        return rgb[:, :, P:Hp - P, P:Wp - P]

    @staticmethod
    def _fill_red_blue(mp: Tensor, g: Tensor, is_r: Tensor, is_b: Tensor,
                       g_r_row: Tensor, g_b_row: Tensor) -> Tensor:
        """RGB from the mosaic and one directional green, interpolating R-G and B-G."""
        zero = mp.new_zeros(())
        channels = []
        for own, own_row, other_row in ((is_r, g_r_row, g_b_row), (is_b, g_b_row, g_r_row)):
            d = taps(torch.where(own, mp - g, zero), 1)
            horiz = (d(0, -1) + d(0, 1)) * 0.5
            vert = (d(-1, 0) + d(1, 0)) * 0.5
            diag = (d(-1, -1) + d(-1, 1) + d(1, -1) + d(1, 1)) * 0.25
            channels.append(torch.where(own, mp, g + torch.where(own_row, horiz,
                                                                 torch.where(other_row, vert, diag))))
        return torch.stack([channels[0], g, channels[1]], dim=1)

    def _lab(self, rgb: Tensor) -> Tensor:
        """CIELAB of linear RGB, via the sRGB matrix."""
        m = (torch.tensor(_RGB_TO_XYZ) / torch.tensor(_WHITE_D65).view(3, 1)).to(rgb)
        xyz = torch.einsum('ij,njhw->nihw', m, rgb)
        eps = 216.0 / 24389.0
        f = torch.where(xyz > eps, bounded(xyz, eps).pow(1.0 / 3.0), xyz * (841.0 / 108.0) + 4.0 / 29.0)
        fx, fy, fz = f.unbind(1)
        return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)

    def _homogeneity(self, labs: List[Tensor]) -> Tuple[Tensor, Tensor]:
        """3x3-summed homogeneity of the horizontal and vertical images, (N, H, W) each.

        Per pixel it counts the 4 neighbors within adaptive L and ab thresholds: the smaller of the
        horizontal image's horizontal spread and the vertical image's vertical spread.
        """
        neighbours = ((0, -1), (0, 1), (-1, 0), (1, 0))
        ldiff, abdiff = [], []
        for lab in labs:
            t = taps(lab, 1)
            dl, dab = [], []
            for dy, dx in neighbours:
                n = t(dy, dx)
                dl.append((lab[:, 0] - n[:, 0]).abs())
                dab.append((lab[:, 1] - n[:, 1]).pow(2) + (lab[:, 2] - n[:, 2]).pow(2))
            ldiff.append(dl)
            abdiff.append(dab)
        leps = torch.minimum(torch.maximum(ldiff[0][0], ldiff[0][1]), torch.maximum(ldiff[1][2], ldiff[1][3]))
        abeps = torch.minimum(torch.maximum(abdiff[0][0], abdiff[0][1]),
                              torch.maximum(abdiff[1][2], abdiff[1][3]))
        homs = []
        for d in range(2):
            hom = sum(((ldiff[d][k] <= leps) & (abdiff[d][k] <= abeps)).to(leps.dtype) for k in range(4))
            t = taps(hom, 1)
            homs.append(sum(t(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)))
        return homs[0], homs[1]
