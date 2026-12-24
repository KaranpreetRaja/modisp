# Optional stages

This page is for adding to a render: denoising, blur, sharpening and color or tone edits. Besides the 17 standard
stages, MOD-ISP ships seven optional ones: two spatial filters, a sharpening stage and four color and tone edits.
They are ordinary stages, subclasses of `modisp.Stage`. Insert them like any other stage
([02-pipelines.md](02-pipelines.md#remove-insert-and-replace-stages)). None of them is part of `StandardPipeline`, so a
default render does not change.

| Class | Registry name | Goes | Parameters (default) |
|---|---|---|---|
| `BilateralDenoise` | `bilateral_denoise` | after `demosaic` | `sigma_spatial` (1.0), `sigma_range` (0.02), `radius` |
| `GaussianBlur` | `gaussian_blur` | anywhere | `sigma` (1.0), `radius` |
| `UnsharpMask` | `unsharp_mask` | after `xyz_to_prophoto` or `tone_map` | `radius` (1.0), `amount` (0.5), `threshold` (0.0), `channels` |
| `HighlightRecovery` | `highlight_recovery` | before `tone_map` | `strength` (0.0), `knee` (0.8) |
| `Saturation` | `saturation` | after `xyz_to_prophoto` or `tone_map` | `saturation` (1.0) |
| `Vibrance` | `vibrance` | after `xyz_to_prophoto` or `tone_map` | `amount` (0.0) |
| `LocalContrast` | `local_contrast` | after `tone_map` | `amount` (0.0), `sigma` (20.0), `radius` |

All classes are in `modisp.modules`. `modisp.stage_class("saturation")` returns a class by name, and
`modisp.list_stages(optional=True)` lists the seven registry names. The defaults of `Saturation`, `Vibrance`,
`HighlightRecovery` and `LocalContrast` are the identity, so a stage inserted with no arguments leaves the image
unchanged.

## Denoise or blur

`BilateralDenoise` and `GaussianBlur` accept any number of channels and any color space. Raw sensor data has one
channel, and the filters would mix its CFA positions. Put them after `demosaic`, on camera RGB.

```python
import modisp
from modisp.modules import BilateralDenoise, GaussianBlur

raw, meta = modisp.load_raw("photo.dng")
pipe = modisp.StandardPipeline()
pipe.insert_after("demosaic", BilateralDenoise(sigma_spatial=1.0, sigma_range=0.02))
print(pipe.names()[3:6])
# ['demosaic', 'bilateral_denoise', 'post_demosaic_operations']

denoised = pipe(raw, meta, crop=modisp.Crop(1000, 1000, 256, 256))
```

`sigma_range` is in the units of the input, here linear camera RGB in [0, 1]. A value between 0.01 and 0.05 is a
reasonable range. Sensor noise grows with the signal, so one value smooths the shadows more than the highlights.

`radius` is the half-width of the window in pixels. It defaults to `ceil(2 * sigma_spatial)` for the bilateral
filter and `ceil(3 * sigma)` for the blur, and is fixed when the stage is built.

## Sharpen

`UnsharpMask` adds back the difference between the image and its Gaussian blur.

- `channels="luminance"` (the default) takes the detail from luminance and adds it to every channel, so colors do
  not shift.
- `channels="per_channel"` sharpens each channel on its own.
- `threshold` fades the effect out for details smaller than the given magnitude.

```python
from modisp.modules import UnsharpMask

pipe = modisp.StandardPipeline()
pipe.insert_after("tone_map", UnsharpMask(radius=1.0, amount=0.5))
srgb = pipe(raw, meta)        # (1, 3, H, W)
```

The output is not clipped, so halos next to strong edges can leave [0, 1] until the later stages clip them.

## Edit color and tone

These four stages take and return linear or tone-mapped ProPhoto RGB with three channels. They are valid anywhere
between `xyz_to_prophoto` and `color_space_transform`.

```python
from modisp.modules import Saturation, Vibrance, HighlightRecovery, LocalContrast

pipe = modisp.StandardPipeline()
pipe.insert("tone_map", HighlightRecovery(strength=1.0, knee=0.8))
pipe.insert_after("tone_map", Saturation(1.2))
pipe.insert_after("saturation", Vibrance(0.5))             # stages are addressed by name
pipe.insert_after("vibrance", LocalContrast(amount=0.5, sigma=20))
srgb = pipe(raw, meta)        # (1, 3, H, W)
```

- `Saturation` scales the chroma around the luminance of the pixel. 0 gives gray, and values above 1 give more color.
- `Vibrance` does the same with a gain that is largest for dull colors and falls to zero for vivid ones. A negative
  amount mutes dull colors first.
- `HighlightRecovery` compresses luminance above `knee` with a common gain on all channels, which keeps the hue. It
  is most useful before `tone_map`, where scene-referred values can exceed 1.
- `LocalContrast` is a clarity control: a gain from the difference between the log luminance and its blur. A large
  `sigma` gives mid-scale contrast. Use `UnsharpMask` for fine detail.

A stage in the wrong place raises a `modisp.StageCompatibilityWarning` that names the stage and the space it
received. The render still runs.

## Build a pipeline with optional stages

`modisp.Pipeline(modules=[...])` takes registered names and `(name, kwargs)` pairs
([02-pipelines.md](02-pipelines.md#build-a-pipeline-from-stage-names)).

```python
pipe = modisp.Pipeline(modules=[
    "linearization", "demosaic", ("bilateral_denoise", {"sigma_range": 0.05}), "default_crop",
    "camera_to_xyz", "xyz_to_prophoto", ("saturation", {"saturation": 1.3}),
    "color_space_transform", "gamma_correction",
])
srgb = pipe(raw, meta)
```

A name that is not registered raises `modisp.UnknownStageError` with the closest name. To register a stage of your
own, see [02-pipelines.md](02-pipelines.md#write-a-custom-stage).

## Train the parameters

The parameters of every optional stage are `nn.Parameter`s. Pass `trainable=True` to give them gradients. Without it
they are constants. `trainable` only sets `requires_grad`. It does not change `train()` or `eval()` mode
([05-gradients.md](05-gradients.md#what-trainable-and-train-do)).

```python
import torch

sat = Saturation(1.0, trainable=True)
pipe = modisp.StandardPipeline().insert_after("tone_map", sat)
crop = modisp.Crop(1000, 1000, 128, 128)
target = modisp(raw, meta, crop=crop)
loss = (pipe(raw, meta, crop=crop) - 0.9 * target).square().mean()
loss.backward()
print(sat.saturation.grad is not None)
# True
```

## Describe a stage

Every optional stage has `describe()`, a dictionary of its name, group, color spaces, channel counts and the
parameters with their default, range and step. `modisp.modules.supplemental.describe_all()` returns the list for all
seven. Use it to build controls for the parameters.

```python
print(Saturation.describe()["params"])
# [{'name': 'saturation', 'default': 1.0, 'min': 0.0, 'max': 2.0, 'step': 0.01}]

print(BilateralDenoise(sigma_spatial=1.5).receptive_field)
# 3
```

## Receptive field and crops

The spatial stages declare `receptive_field`, the number of neighboring pixels an output pixel depends on. It is the
window radius for the filters and `LocalContrast`, and 0 for the pointwise color and tone stages. The crop planner
reads it, so a crop rendered through a filter after `demosaic` equals the same pixels of the full render:

```python
pipe = modisp.StandardPipeline()
pipe.insert_after("demosaic", BilateralDenoise())
raw, meta = modisp.load_raw("im1.dng")
full = pipe(raw, meta)
part = pipe(raw, meta, crop=modisp.Crop(300, 500, 128, 128))
print(float((part - full[..., 300:428, 500:628]).abs().max()))
# 0.0
```

A spatial stage placed after `post_demosaic_operations`, such as `UnsharpMask` or `LocalContrast` after `tone_map`,
also gives the exact crop, but each crop then renders the full image first and issues a `CropFallbackWarning`. This
is slower and uses more memory, which matters when you train on crops.

## Demosaicing

Demosaicing is not an optional stage. The standard `demosaic` stage has an `algorithm` option, `"ahd"` or
`"bilinear"`. See [02-pipelines.md](02-pipelines.md#choose-the-demosaic-algorithm-and-spec).

```python
from modisp.modules import Demosaic

srgb = modisp("photo.dng", demosaic="bilinear")                       # SDK-exact
pipe = modisp.StandardPipeline(demosaic="ahd")
pipe.replace("demosaic", Demosaic(algorithm="bilinear"))              # or edit an existing pipeline
```
