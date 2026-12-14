"""Scene gain: a metadata-only, clip-aware raw gain.

``scene_gain`` is a user control (linear multiplier k > 0, k = 2**EV; 1 by default, and an absent
field also means 1). It renders the image as if the linearized raw had been multiplied by k before white
balance, with sensor saturation handled correctly:

    camera RGB  ->  k * min(x, camera_white * min(1, 1/k))

It acts in two places at forward time, so changing it never requires re-running preprocessing:

1. CameraToXYZ: the white-point clip level is scaled by min(1, 1/k). Nothing else
   changes (neutral, white xy and the camera->XYZ / camera->ProPhoto matrices are untouched), so
   color is unaffected. For k > 1 this reproduces sensor clipping at 1/k; for k < 1 the clip is
   unchanged, so clipped highlights stay neutral and get darker (a plain raw gain turns them magenta).
2. ExposureCurve: k is folded into the exposure ramp (black / k, white / k, slope * k, toe radius / k).
   The ramp, including its quadratic toe, is exactly scale-equivariant under this.

In the XYZ output space (CameraToXYZ / XYZPipeline) no exposure curve follows, so camera_to_xyz
applies k itself after the clip.

Tone mapping is not affected: scene_gain models a change in captured light, not the DNG SDK's
Exposure slider (use ``exposure`` for that). It differs slightly from multiplying the raw by k: for k > 1 a raw gain saturates photosites before
demosaicing, while this clips after it, so the edges of clipped highlights differ.
"""

from typing import Optional

import torch

from ...metadata.batch import Metadata


SCENE_GAIN_KEY = 'scene_gain'


def get_scene_gain(
    metadata: Metadata, device: torch.device, dtype: torch.dtype
) -> Optional[torch.Tensor]:
    """Per-image linear scene gain as an (N,) or (1,) tensor, or None when it is absent or 1 for every
    image (and needs no gradient).

    Accepts a float, a list of floats/0-d tensors, or a tensor of shape
    (), (1,), (N,) or (N, 1). Gradients w.r.t. a tensor value are kept.
    """
    if SCENE_GAIN_KEY not in metadata:
        return None
    k = metadata.get(SCENE_GAIN_KEY)
    if isinstance(k, (list, tuple)) and k and isinstance(k[0], torch.Tensor):
        k = torch.stack([v.reshape(()) for v in k])
    k = torch.as_tensor(k).to(device=device, dtype=dtype).reshape(-1)
    if not torch.all(k > 0):
        raise ValueError(f"'{SCENE_GAIN_KEY}' must be > 0, got {k.detach().cpu().tolist()}")
    if not k.requires_grad and bool(torch.all(k == 1)):
        return None
    return k
