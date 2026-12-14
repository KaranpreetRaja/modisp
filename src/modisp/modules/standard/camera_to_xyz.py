"""Stage 7 (camera_to_xyz: white balance, camera -> XYZ D50) and stage 8 (XYZ D50 -> linear ProPhoto).

``CameraToXYZ`` clips each camera channel at the scene white and maps camera RGB to XYZ D50 (the PCS).
``XYZToProPhoto`` maps XYZ D50 to linear ProPhoto and clips to [0, 1]. Together they equal the single
camera -> ProPhoto matrix of ``WhiteBalanceColorTransform`` (their base class) up to float32 rounding.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Union, Optional
import warnings
from ...warnings import MetadataWarning, warn as _warn

from ...core.base import Stage
from ...metadata.batch import Metadata
from ...metadata.derived import CAMERA_TO_RGB_INDEX, CAMERA_TO_XYZ_INDEX
from ..kernels.differentiable_ops import bounded
from ..kernels.scene_gain import get_scene_gain


# Target space of the camera matrix.
#   "prophoto": linear ProPhoto / RIMM RGB, the working space the downstream stages expect (default).
#   "xyz":      XYZ D50 (the ICC PCS), scene white mapped to D50. Terminal: the ProPhoto-space stages
#               (HueSatMap, ProfileLookTable, tone mapping, the final CST) must not run on it. See XYZPipeline.
MATRIX_SPACES = ("prophoto", "xyz")


class WhiteBalanceColorTransform(Stage):
    """White-point clip, then a 3x3 camera -> RGB matrix, then a clip to [0, 1].

    Per image (A, B, C are the camera channels):
        A, B, C = min(A, clipA), min(B, clipB), min(C, clipC)
        (r, g, b) = M @ (A, B, C)
        r, g, b = clip(r, g, b, 0, 1)

    ``matrix_space`` selects which half of the ``camera_to_rgb_matrix`` pair (fCameraToPCS,
    fCameraToRGB) is applied:

    - ``"prophoto"`` (default): fCameraToRGB, linear ProPhoto / RIMM RGB, what the rest of
      StandardPipeline consumes.
    - ``"xyz"``: fCameraToPCS, XYZ D50 (the ICC PCS); scene white maps to D50 (0.9642, 1.0, 0.8252).
      Terminal: the ProPhoto-based stages must not follow. Use ``CameraToXYZ`` /
      ``XYZPipeline`` rather than wiring it by hand.

    Both spaces clip the same way (hard clip in hard mode, the soft-mode slope in soft mode).

    If the optional ``scene_gain`` (linear k) is set, the white-point clip level is scaled by
    min(1, 1/k); camera_neutral and the matrix are untouched. In the "xyz" space the gain is also
    applied after the clip, since no exposure curve follows. See ``modisp.modules.kernels.scene_gain``.
    """
    # Per-pixel, so the pipeline may run it in row strips (see Pipeline.tile_rows).
    pointwise = True

    required_metadata = ['as_shot_neutral', 'camera_to_rgb_matrix']
    # Preferred source for the XYZ matrix; optional because _matrix_source_key falls back to the matrix pair.
    optional_metadata = ['camera_to_xyz_matrix', 'camera_neutral', 'scene_gain']

    # Clip the matrix output to [0, 1] (the soft-mode slope in soft mode).
    clamp_output: bool = True
    # The XYZ matrix stage applies scene_gain itself unless a later stage (the exposure curve) does.
    defer_gain: bool = False

    receptive_field = 0
    in_space = "camera_rgb"

    @property
    def out_space(self) -> str:
        """Space tag of the output: "prophoto", or "xyz_d50" when the matrix targets XYZ."""
        return "xyz_d50" if self.matrix_space == "xyz" else "prophoto"

    def __init__(self, trainable: bool = False, matrix_space: str = "prophoto", **kwargs):
        """
        Args:
            matrix_space: "prophoto" (default) or "xyz" (XYZ D50, terminal); see the class docstring.
        """
        super().__init__(trainable, **kwargs)

        if matrix_space not in MATRIX_SPACES:
            raise ValueError(
                f"matrix_space must be one of {MATRIX_SPACES}, got '{matrix_space}'"
            )
        self.matrix_space = matrix_space

    @property
    def _matrix_key(self) -> str:
        """Derived-metadata key of the precomputed matrix; per output space so a ProPhoto and an XYZ instance can coexist."""
        return '_wb_color_matrix' if self.matrix_space == "prophoto" else '_wb_color_matrix_xyz'

    def _matrix_source_key(self, metadata: Metadata) -> str:
        """Metadata field the matrix is read from.

        ProPhoto reads the (fCameraToPCS, fCameraToRGB) pair. XYZ prefers 'camera_to_xyz_matrix' and
        falls back to the pair's first half.
        """
        if self.matrix_space == "xyz" and 'camera_to_xyz_matrix' in metadata:
            return 'camera_to_xyz_matrix'
        return 'camera_to_rgb_matrix'

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add ``_wb_camera_white`` (N, C) and the matrix under ``_matrix_key`` (N, 3, C); leading dim 1 if uniform.

        C is the number of camera channels: 3, or 4 for CMYG / RGBE sensors (the SDK's ABCD -> RGB path).
        """
        matrix_key = self._matrix_key
        if matrix_key in metadata and '_wb_camera_white' in metadata:
            return

        N = image_shape[0]
        device = metadata.device
        dtype = torch.float32

        both_uniform = (metadata.is_uniform('as_shot_neutral')
                        and metadata.is_uniform(self._matrix_source_key(metadata)))
        extract_n = 1 if both_uniform else N

        camera_white = self._extract_batched_camera_white(metadata, extract_n, device, dtype)
        color_matrix = self._extract_batched_color_matrix(metadata, extract_n, device, dtype)

        metadata.add('_wb_camera_white', camera_white, uniform=both_uniform)
        metadata.add(matrix_key, color_matrix, uniform=both_uniform)

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """White-balance and transform (N, C, H, W) camera RGB; C is 1 (mono), 3 or 4."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        if x.shape[1] == 1:
            # Monochrome: the SDK copies the gray plane into R, G, B (DoCopyBytes), no clip or matrix.
            return x.expand(-1, 3, -1, -1)

        if x.shape[1] not in (3, 4):
            raise ValueError(f"Input tensor must have 1, 3 or 4 channels, got {x.shape[1]} channels")

        matrix_key = self._matrix_key
        if '_wb_camera_white' in metadata and matrix_key in metadata:
            as_shot_neutral = metadata.get('_wb_camera_white').to(dtype=dtype)
            camera_to_rgb = metadata.get(matrix_key).to(dtype=dtype)
            if as_shot_neutral.shape[0] == 1 and batch_size > 1:
                as_shot_neutral = as_shot_neutral.expand(batch_size, -1)
                camera_to_rgb = camera_to_rgb.expand(batch_size, -1, -1)
        else:
            as_shot_neutral = self._extract_batched_camera_white(metadata, batch_size, device, dtype)
            camera_to_rgb = self._extract_batched_color_matrix(metadata, batch_size, device, dtype)

        # scene_gain scales only the clip level, never the neutral or the matrix. The gain itself
        # is applied by ExposureCurve, or here in the XYZ space.
        gain = get_scene_gain(metadata, device, dtype)
        if gain is not None:
            as_shot_neutral = as_shot_neutral * bounded(1.0 / gain, None, 1.0).view(-1, 1)
            if self.matrix_space != "xyz" or self.defer_gain:
                gain = None

        return self._apply_batched_transform(x, as_shot_neutral, camera_to_rgb, gain)
    
    def _extract_batched_camera_white(
        self, 
        metadata: Metadata, 
        batch_size: int, 
        device: torch.device,
        dtype: torch.dtype
    ) -> torch.Tensor:
        """Per-image camera white (the clip point), shape (N, C).

        Prefers the derived 'camera_neutral' (the SDK's fCameraWhite): it equals AsShotNeutral when
        that tag exists and is derived from AsShotWhiteXY when only that is given. Falls back to
        as_shot_neutral.
        """
        try:
            camera_white_list = metadata.per_image('camera_neutral')
            if not camera_white_list or all(v is None for v in camera_white_list):
                camera_white_list = metadata.per_image('as_shot_neutral')
        except (KeyError, AttributeError):
            camera_white_list = metadata.per_image('as_shot_neutral')

        channels = self._camera_channels(camera_white_list)
        result = torch.ones(batch_size, channels, dtype=torch.float32, device=device)

        # Per image, since entries may be tensors, arrays or lists. The default 1.0 means no clipping.
        for i in range(batch_size):
            if i >= len(camera_white_list):
                continue

            cw = camera_white_list[i]

            if cw is None:
                continue
            elif isinstance(cw, torch.Tensor):
                cw = cw.to(device=device, dtype=torch.float32).flatten()
                if cw.numel() >= channels:
                    result[i] = cw[:channels]
                else:
                    _warn("camera_to_xyz", f"as_shot_neutral for image {i} has {cw.numel()} elements, expected 3",
                          "the missing entries stay 0; pass 3 values.", MetadataWarning)
                    result[i, :cw.numel()] = cw
            elif hasattr(cw, '__array__'):
                import numpy as np
                cw_np = np.asarray(cw, dtype=np.float32).flatten()
                if len(cw_np) >= channels:
                    result[i] = torch.tensor(cw_np[:channels], dtype=torch.float32, device=device)
                else:
                    _warn("camera_to_xyz", f"as_shot_neutral for image {i} has {len(cw_np)} elements, expected 3",
                          "the missing entries stay 0; pass 3 values.", MetadataWarning)
                    result[i, :len(cw_np)] = torch.tensor(cw_np, dtype=torch.float32, device=device)
            elif isinstance(cw, (list, tuple)):
                if len(cw) >= channels:
                    result[i] = torch.tensor([float(v) for v in cw[:channels]], dtype=torch.float32, device=device)
                else:
                    _warn("camera_to_xyz", f"as_shot_neutral for image {i} has {len(cw)} elements, expected 3",
                          "the missing entries stay 0; pass 3 values.", MetadataWarning)
                    result[i, :len(cw)] = torch.tensor(cw, dtype=torch.float32, device=device)
            else:
                _warn("camera_to_xyz", f"as_shot_neutral has unrecognized type {type(cw)}; using the default",
                      "pass a list, tuple, array or tensor of 3 values.", MetadataWarning)
        
        # the clip level is a divisor downstream, so it must stay positive
        if torch.any(result <= 0):
            _warn("camera_to_xyz", "as_shot_neutral contains non-positive values; they are raised to 1e-6",
                  "check the camera neutral in the metadata.", MetadataWarning)
            result = bounded(result, 1e-6)

        return result.to(dtype=dtype)

    @staticmethod
    def _camera_channels(values) -> int:
        """Camera channel count (3, or 4 for CMYG / RGBE) from a per-image value list."""
        for v in values or []:
            if v is not None:
                try:
                    n = int(v.numel() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=object).size)
                except (TypeError, ValueError):
                    continue
                return 4 if n == 4 else 3
        return 3

    def _extract_batched_color_matrix(
        self, 
        metadata: Metadata, 
        batch_size: int, 
        device: torch.device,
        dtype: torch.dtype
    ) -> torch.Tensor:
        """Per-image camera -> output matrices, shape (N, 3, C); identity where missing or invalid."""
        source_key = self._matrix_source_key(metadata)
        color_matrix_list = metadata.per_image(source_key)
        channels = 3
        for m in color_matrix_list:
            if m is not None:
                shape = tuple(m.shape) if hasattr(m, 'shape') else tuple(np.shape(m))
                channels = 4 if shape and shape[-1] == 4 else 3
                break

        result = torch.eye(3, channels, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, -1, -1).clone()

        # Per image, since entries may be tensors, arrays or lists.
        for i in range(batch_size):
            if i >= len(color_matrix_list):
                continue

            mat = color_matrix_list[i]

            if mat is None:
                continue

            try:
                if isinstance(mat, torch.Tensor):
                    mat = mat.to(device=device, dtype=torch.float32)
                    mat = self._normalize_matrix_shape(mat, i, source_key)
                    result[i] = mat
                elif hasattr(mat, '__array__'):
                    import numpy as np
                    mat_np = np.asarray(mat, dtype=np.float32)
                    mat = torch.tensor(mat_np, dtype=torch.float32, device=device)
                    mat = self._normalize_matrix_shape(mat, i, source_key)
                    result[i] = mat
                elif isinstance(mat, (list, tuple)):
                    mat = torch.tensor(mat, dtype=torch.float32, device=device)
                    mat = self._normalize_matrix_shape(mat, i, source_key)
                    result[i] = mat
                else:
                    _warn("camera_to_xyz", f"{source_key} of image {i} has unrecognized type {type(mat)}; using the identity",
                           "pass a 3x3 matrix.", MetadataWarning)
            except ValueError as e:
                _warn("camera_to_xyz", f"{source_key} of image {i} is invalid ({e}); using the identity",
                       "pass a 3x3 matrix.", MetadataWarning)

        return result.to(dtype=dtype)

    def _normalize_matrix_shape(self, mat: torch.Tensor, image_idx: int = -1,
                                field_name: str = 'camera_to_rgb_matrix') -> torch.Tensor:
        """Normalize to a (3, C) matrix; image_idx and field_name are for the error message.

        Accepts (2, 3, 3), the (fCameraToPCS, fCameraToRGB) pair, of which the half for this
        matrix_space is taken (index 1 for ProPhoto, 0 for XYZ); (3, 3) or (3, 4); and flat (9,).
        Raises ValueError for any other shape.
        """
        if mat.dim() == 3 and mat.shape[0] == 2 and mat.shape[1] == 3 and mat.shape[2] in (3, 4):
            pair_index = (CAMERA_TO_XYZ_INDEX if self.matrix_space == "xyz"
                          else CAMERA_TO_RGB_INDEX)
            return mat[pair_index]
        elif mat.dim() == 2 and mat.shape[0] == 3 and mat.shape[1] in (3, 4):
            return mat
        elif mat.dim() == 1 and mat.numel() == 9:
            return mat.reshape(3, 3)
        else:
            idx_str = f" for image {image_idx}" if image_idx >= 0 else ""
            raise ValueError(
                f"{field_name}{idx_str} must be (3, 3), (2, 3, 3), or flat (9,) tensor, "
                f"got shape {tuple(mat.shape)}"
            )
    
    def _apply_batched_transform(
        self, 
        x: torch.Tensor, 
        camera_white: torch.Tensor, 
        camera_to_rgb: torch.Tensor,
        gain: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """White-point clip, matrix, optional output clip (see the class docstring).

        Args:
            x: (N, C, H, W)
            camera_white: clip limits, (N, C)
            camera_to_rgb: matrices, (N, 3, C)
            gain: optional linear gain (N,) applied after the white-point clip
        """
        camera_white_broadcast = camera_white.view(camera_white.shape[0], -1, 1, 1)
        # White-point minimum (soft mode keeps a slope past it).
        x_clipped = self._clip(x, None, camera_white_broadcast)
        if gain is not None:
            x_clipped = x_clipped * gain.view(-1, 1, 1, 1)

        # out[n,o,h,w] = sum_c M[n,o,c] * x[n,c,h,w]
        if torch.compiler.is_compiling() and x_clipped.shape[1] == 3:
            # Explicit sums so the compiler can fuse this with the neighbours. The sum order may differ
            # from a matmul in the last bit.
            m = camera_to_rgb.view(camera_to_rgb.shape[0], 3, 3, 1, 1)
            c0, c1, c2 = x_clipped[:, 0:1], x_clipped[:, 1:2], x_clipped[:, 2:3]
            x_transformed = m[:, :, 0] * c0 + m[:, :, 1] * c1 + m[:, :, 2] * c2
        else:
            x_transformed = torch.einsum('nchw,noc->nohw', x_clipped, camera_to_rgb)

        if not self.clamp_output:
            return x_transformed

        x_clamped = self._clip(x_transformed)

        return x_clamped

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}("
                f"trainable={self.trainable}, "
                f"matrix_space={self.matrix_space}, "
                f"required_metadata={self.required_metadata})")


class CameraToXYZ(WhiteBalanceColorTransform):
    """Stage 7: white-point clip, then camera RGB -> XYZ D50 (fCameraToPCS), the ICC PCS.

    The output is linear, scene-referred XYZ D50 and is not clipped: stage 8 (``XYZToProPhoto``) clips
    after its matrix, so the pair equals the single camera -> ProPhoto matrix followed by one clip.
    Scene white lands on D50 (0.9642, 1.0, 0.8252). Monochrome input is copied to three channels with
    no clip or matrix, and stage 8 passes it through.

    ``scene_gain`` lowers the clip level. With ``defer_gain=True`` (the default, as in
    ``StandardPipeline``) the gain itself is applied later, by the exposure curve (stage 11); with
    ``defer_gain=False`` (as in ``XYZPipeline``, where no exposure curve follows) it is applied here
    after the clip.

    Terminal in ``XYZPipeline``: the ProPhoto-space stages must not follow it there.
    """
    clamp_output = False

    def __init__(self, trainable: bool = False, defer_gain: bool = True, **kwargs):
        """``**kwargs`` go to WhiteBalanceColorTransform; the matrix space is always XYZ."""
        kwargs['matrix_space'] = "xyz"
        super().__init__(trainable=trainable, **kwargs)
        self.defer_gain = bool(defer_gain)


class XYZToProPhoto(Stage):
    """Stage 8: XYZ D50 -> linear ProPhoto (RIMM) RGB, then the [0, 1] clip.

    A constant 3x3 matrix (ProPhoto's MatrixFromPCS); the clip has the soft-mode slope in soft mode.
    Monochrome images (``color_channels == 1``) pass through.
    """
    pointwise = True
    receptive_field = 0
    in_space = "xyz_d50"
    out_space = "prophoto"
    required_metadata = []
    optional_metadata = ['color_channels']

    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)
        from ...metadata.derived import compute_matrix_from_pcs_prophoto
        matrix = torch.tensor(compute_matrix_from_pcs_prophoto(), dtype=torch.float32)
        if self.trainable:
            self.matrix = nn.Parameter(matrix)
        else:
            self.register_buffer('matrix', matrix)

    @staticmethod
    def _monochrome(metadata: Metadata, n: int) -> Optional[List[bool]]:
        """Per-image monochrome flags, or None when no image is monochrome."""
        try:
            values = metadata.per_image('color_channels')
        except (KeyError, AttributeError):
            return None
        flags = []
        for i in range(n):
            v = values[i] if values and i < len(values) else None
            try:
                flags.append(v is not None and int(np.asarray(v.detach().cpu() if isinstance(v, torch.Tensor) else v).reshape(-1)[0]) == 1)
            except (TypeError, ValueError, IndexError):
                flags.append(False)
        return flags if any(flags) else None

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        mono = self._monochrome(metadata, x.shape[0])
        if mono is not None and all(mono):
            return x
        m = self.matrix.to(device=x.device, dtype=x.dtype)
        a, b, c = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        out = torch.cat([m[0, 0] * a + m[0, 1] * b + m[0, 2] * c,
                         m[1, 0] * a + m[1, 1] * b + m[1, 2] * c,
                         m[2, 0] * a + m[2, 1] * b + m[2, 2] * c], dim=1)
        out = self._clip(out)
        if mono is not None:
            keep = torch.tensor(mono, device=x.device).view(-1, 1, 1, 1)
            out = torch.where(keep, x, out)
        return out

    def extra_repr(self) -> str:
        return f'trainable={self.trainable}'


def create_white_balance_color_transform_module(
    trainable: bool = False,
    matrix_space: str = "prophoto",
) -> WhiteBalanceColorTransform:
    """Create a WhiteBalanceColorTransform module (``matrix_space`` "prophoto" or "xyz")."""
    return WhiteBalanceColorTransform(trainable=trainable, matrix_space=matrix_space)


def create_camera_to_xyz_module(trainable: bool = False) -> CameraToXYZ:
    """Create a CameraToXYZ module."""
    return CameraToXYZ(trainable=trainable)