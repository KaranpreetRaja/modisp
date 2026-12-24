"""Top-level entry points: ``render`` (also ``modisp(...)``), ``load_raw``, ``read_metadata`` and ``linearize``.

    import modisp
    srgb = modisp("img.dng")
    srgb, inter = modisp("img.dng", return_intermediates=True)
    raw, meta = modisp.load_raw("img.dng")     # pipe(raw, meta) == pipe("img.dng"), bit-exact; raw is stored / 65535
    raws, meta = modisp.load_raw(["a.dng", "b.dng"])    # a list of tensors, one Metadata
    lin = modisp.linearize(raw, meta)          # black level 0, white level 1
"""
import os
import weakref

import types
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .core.base import (
    _default_metadata_cache_dir, _input_device, _load_raw_planes, default_instance, normalize_raw_batch,
    split_call_kwargs,
)
from .metadata.batch import Metadata


def _standard_pipeline_class():
    from .pipelines.standard import StandardPipeline
    return StandardPipeline


def render(
    input,
    metadata=None,
    *,
    output_space: str = "srgb",
    demosaic: Optional[str] = None,
    spec: Optional[str] = None,
    crop=None,
    input_origin=None,
    return_intermediates: Union[bool, Sequence[str]] = False,
    device=None,
    grad: Optional[bool] = None,
    **pipeline_kwargs,
):
    """Render raw input to ``output_space`` with a StandardPipeline (``"xyz_d50"``: with an XYZPipeline).

    Args:
        input: a DNG path or a (N, C, H, W) / (C, H, W) tensor; or a list of paths or tensors.
        metadata: None (read from the file), a Metadata, dict(s), or a DNG path.
        output_space: "srgb", "p3", "prophoto", ... (see modisp.color), or "xyz_d50" for linear scene-referred
            XYZ (D50), which uses XYZPipeline.
        demosaic: "ahd" or "bilinear" (None: AHD on Bayer CFAs). "bilinear" reproduces the DNG SDK exactly.
        spec: DNG SDK version to follow (None: the default, "1.7.1").
        crop: a Crop (output pixels), a Crop.raw (raw-plane pixels), or a list of them.
        input_origin: for a raw tensor cut from a larger image: its (top, left) in the raw plane, or
            ``"unknown"`` (then ``cfa_phase=(row, col)`` may be given too).
        return_intermediates: True returns ``(output, StageOutputs)``, as
            ``StandardPipeline().trace(...)`` does; a list of stage names keeps only those.
        device: None uses the input tensor's device, or CPU for paths.
        grad: None records the graph only if something can receive a gradient (see
            modisp.runtime.graph_needed); True/False force it.
        **pipeline_kwargs: pipeline constructor options (``mode``, ``exclude``, ...)
            and call options (``cfa_phase``, ``num_workers``).

    Returns:
        A (N, C, H, W) tensor for one input; a list of (C, h, w) tensors for a list of inputs or crops.

    One pipeline is cached per configuration, device and thread.
    """
    if str(output_space).lower() in ('xyz_d50', 'xyz'):
        from .pipelines.xyz import XYZPipeline as cls
    else:
        cls = _standard_pipeline_class()
    ctor, call = split_call_kwargs(cls, pipeline_kwargs)
    if cls is _standard_pipeline_class():
        ctor['output_space'] = output_space
    if demosaic is not None:
        ctor['demosaic'] = demosaic
    if spec is not None:
        ctor['spec'] = spec
    device = torch.device(device) if device is not None else _input_device(input)
    pipe = default_instance(cls, ctor, device)
    return pipe(input, metadata, crop=crop, input_origin=input_origin,
                return_intermediates=return_intermediates, grad=grad, **call)


def read_metadata(path_or_paths: Union[str, Sequence[str]], *, pipeline=None) -> Metadata:
    """Encoded metadata of one or more DNGs, one entry per file.

    Reads the same fields ``pipeline`` (default StandardPipeline) reads from a path, so
    ``pipe(raw, read_metadata(path))`` equals ``pipe(path)`` exactly.
    """
    from .metadata.encoder import MetadataEncoder
    from .metadata.extractor import MetadataExtractor

    paths = [os.fspath(path_or_paths)] if _is_one_path(path_or_paths) \
        else [os.fspath(p) for p in path_or_paths]
    if pipeline is None:
        pipeline = default_instance(_standard_pipeline_class(), {}, torch.device('cpu'))
    keys = pipeline._extraction_keys()
    extractor = MetadataExtractor(cache_dir=pipeline.metadata_cache_dir or _default_metadata_cache_dir(),
                                  memory_cache=True)
    metas = [extractor.extract_from_file(p, desired_keys=keys) for p in paths]
    return MetadataEncoder().encode_batch(metas, device=torch.device('cpu'))


def _is_one_path(x) -> bool:
    return isinstance(x, str) or hasattr(x, '__fspath__')


_RAW_VALUES = ("scaled", "stored", "linear")


def load_raw(path_or_paths, *, values="scaled", device="cpu", pipeline=None):
    """Return ``(raw, meta)`` for a DNG, or ``(list of raw, meta)`` for a list of DNGs.

    ``raw`` is (1, C, H, W) (C = 1 for CFA). ``values`` says what the numbers are:

    - ``"scaled"`` (default): float32, the stored values divided by 65535. Not yet linearized: black is
      above 0 and white is often far below 1 (a 12-bit sensor peaks near 0.0625).
    - ``"stored"``: the integers exactly as stored in the DNG, uint16 .
      A pipeline takes them directly: an integer tensor is read as stored values.
    - ``"linear"``: ``linearize(raw, meta)``, black at 0 and white at 1, with the linearization table and
      OpcodeList1 applied. ``meta`` carries a private marker, so ``pipe(raw, meta)`` passes through
      every stage up to and including ``linearization`` and the result equals the other two. With
      ``crop=`` the window is cut from this linearized raw.

    ``meta`` is ``read_metadata(path_or_paths)``, one entry per file. A list gives one tensor per file,
    because the sizes may differ.
    """
    from .metadata.encoder import MetadataEncoder
    from .metadata.extractor import MetadataExtractor

    if values not in _RAW_VALUES:
        raise ValueError(f"load_raw: values={values!r} is not one of {', '.join(repr(v) for v in _RAW_VALUES)}")
    one = _is_one_path(path_or_paths)
    paths = [os.fspath(path_or_paths)] if one else [os.fspath(p) for p in path_or_paths]
    if pipeline is None:
        pipeline = default_instance(_standard_pipeline_class(), {}, torch.device('cpu'))
    extractor = MetadataExtractor(cache_dir=pipeline.metadata_cache_dir or _default_metadata_cache_dir(),
                                  memory_cache=True)
    keys = pipeline._extraction_keys()
    raws, metas = [], []
    for path in paths:
        planes = _load_raw_planes(path)
        metas.append(extractor.extract_from_file(path, desired_keys=keys,
                                                 known_shape=(int(planes.shape[-2]), int(planes.shape[-1]))))
        if values == "stored" and not planes.is_floating_point():
            if planes.dtype == torch.int16:     # uint16 held as int16 (see _planes_from_array)
                planes = torch.bitwise_and(planes.to(torch.int32), 0xFFFF)
            raws.append(planes.to(torch.uint16).unsqueeze(0).to(device))
        else:
            raws.append(normalize_raw_batch(planes.unsqueeze(0).to(device)))
    meta = MetadataEncoder().encode_batch(metas, device=torch.device(device))
    if values == "linear":
        from .modules.standard.linearization import LINEAR_MARKER
        raws = [linearize(r, meta.select([i])) for i, r in enumerate(raws)]
        # Set on a copy, so the extractor's cache keeps the originals. Metadata.select drops "_" tensors
        # but keeps the source dicts, so it goes in both.
        meta = MetadataEncoder().encode_batch([{**m, LINEAR_MARKER: True} for m in metas], device=torch.device(device))
    return (raws[0] if one else raws), meta


_LINEARIZE = weakref.WeakKeyDictionary()


def linearize(raw, metadata=None, *, crop=None) -> Tensor:
    """The raw CFA with the black level subtracted and the white level at 1, clipped to [0, 1].

    Equals rendering through the stages up to and including ``linearization``
    (``StandardPipeline()[:"linearization"](raw, meta)``), so OpcodeList1 runs first. ``raw`` is a
    ``load_raw`` tensor (code / 65535) or a DNG path. Gradients flow as in a full render.

    With ``crop`` (a rectangle of the rendered image) only the raw window that crop needs is linearized,
    margin included: pass it to ``StandardPipeline()["post_linearization_operations":]`` with the same crop.
    """
    device = _input_device(raw)
    pipe = default_instance(_standard_pipeline_class(), {}, device)
    front = _LINEARIZE.get(pipe)
    if front is None:
        front = _LINEARIZE[pipe] = pipe[:"linearization"]
    return front(raw, metadata, crop=crop)


_SAVE_8BIT = (".png", ".jpg", ".jpeg")
_SAVE_16BIT = (".tif", ".tiff")


def save(image: Tensor, path) -> str:
    """Save one rendered image, (3, H, W) or (1, 3, H, W), as a file and return the path.

    The format follows the extension: ``.png``, ``.jpg`` and ``.jpeg`` write 8 bits, ``.tif`` and ``.tiff``
    write 16 bits. Values are clipped to [0, 1] and rounded; NaN becomes 0 and a warning says so. Pass floats in
    [0, 1]: integer tensors (e.g. uint8 0-255) are an error. A batch of more than one image, or a list, is an
    error: pass one image, e.g. ``images[0]``.
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in _SAVE_8BIT + _SAVE_16BIT:
        raise ValueError(f"cannot save to {ext or 'a path without an extension'!r}: supported extensions are "
                         + ", ".join(_SAVE_8BIT + _SAVE_16BIT))
    if not isinstance(image, Tensor):
        raise TypeError("modisp.save takes one image tensor; for a list pass one image, e.g. images[0]")
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"modisp.save takes a (3, H, W) or (1, 3, H, W) tensor, got {tuple(image.shape)}; "
                         "for a batch pass one image, e.g. images[0]")
    if not image.dtype.is_floating_point:
        raise ValueError(f"modisp.save takes floats in [0, 1], got dtype {image.dtype}; "
                         "convert first, e.g. image.float() / 255 for uint8")
    x = image.detach().cpu().float()
    bad = ~torch.isfinite(x)
    if bad.any():
        from .warnings import warn
        warn("save", f"the image has {int(bad.sum())} NaN or infinite values",
             "NaN is written as 0 and infinities as 0 or 1; find where they come from.")
    x = torch.nan_to_num(x, nan=0.0).clip(0, 1).permute(1, 2, 0)
    if ext in _SAVE_16BIT:
        import tifffile
        tifffile.imwrite(path, (x * 65535 + 0.5).to(torch.int32).numpy().astype("uint16"), photometric="rgb")
    else:
        from PIL import Image
        Image.fromarray((x * 255 + 0.5).to(torch.int32).numpy().astype("uint8")).save(path)
    return path


class _CallableModule(types.ModuleType):
    """Module type of the ``modisp`` package, so ``modisp(...)`` calls ``render``."""

    def __call__(self, *args, **kwargs):
        return self.render(*args, **kwargs)


__all__ = ["render", "read_metadata", "load_raw", "linearize", "save"]
