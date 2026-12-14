# Rendering

This page is for getting images out of DNG files: one file or many, a crop of one, the output of a single stage,
and other output color spaces. To change what the pipeline does, see [02-pipelines.md](02-pipelines.md). For gradients,
see [05-gradients.md](05-gradients.md).

## Render a DNG

```python
import torch
import modisp

srgb = modisp("photo.dng")
# (1, 3, H, W), float32 in [0, 1]
```

A list of paths renders in one call and returns a list with one `(3, h, w)` tensor per file. The files can come
from different cameras, with different sizes and metadata.

```python
outs = modisp(["phone.dng", "dslr.dng", "xtrans.dng"])
# [(3, h1, w1), (3, h2, w2), (3, h3, w3)]
batch = torch.stack(modisp(["im1.dng", "im2.dng"]))     # stack only when the sizes match: (2, 3, H, W)
```

The rule is the same everywhere. One input (a path, a tensor or an array) gives one tensor, and a list of inputs
gives a list. An `(N, C, H, W)` tensor is one input and gives an `(N, 3, H, W)` tensor. For hundreds of files, see
[06-datasets.md](06-datasets.md).

A path can be a string or a `pathlib.Path`. A tuple of inputs works like a list, and an item of a list of tensors
may be `(1, C, H, W)`. A 3-D NumPy array is read as `(H, W, C)` when its last axis is 1, 3 or 4, and as `(C, H, W)`
otherwise. A float64 array is cast to float32.

Paths render on the CPU, and tensors render on the device they are on. `device="cuda"` renders on the GPU, and
raises `ModispDeviceError` on a machine without CUDA ([07-runtime.md](07-runtime.md#choose-a-device)).

## Render a crop

A crop renders only part of the image and equals the same pixels of the full render.

```python
full = modisp("photo.dng")
part = modisp("photo.dng", crop=modisp.Crop(1000, 1000, 256, 256))
# part equals full[..., 1000:1256, 1000:1256]
```

`Crop(top, left, height, width)` is always a rectangle of the rendered image. For a rectangle of the raw plane
(the ActiveArea, before the default crop and the orientation), use `Crop.raw`:

```python
part = modisp("photo.dng", crop=modisp.Crop.raw(1000, 1000, 256, 256))
```

A list of crops returns a list:

```python
crops = [modisp.Crop(t, l, 256, 256) for t, l in [(0, 0), (500, 700), (2000, 3000)]]
# the last crop needs a rendered image of at least 2256 x 3256 pixels
parts = modisp("photo.dng", crop=crops)            # [(3, 256, 256)] * 3
```

A crop can be small, down to a few pixels, and it can sit at the origin of the image. A crop must lie inside the
rendered image, or a `ValueError` names the rendered size.

### Render a window you cut yourself

A raw tensor you cut out yourself is not a crop. Say where it came from with `input_origin`, its (top, left) in the
raw plane. The whole tensor is rendered. If you do not know where it came from, pass `input_origin="unknown"` and
the CFA phase. Spatial operations (lens shading, vignetting, warps, gain maps, bad pixel lists) are then skipped.

```python
raw, meta = modisp.load_raw("photo.dng")
window = raw[..., 1000:1256, 1000:1256]
out = modisp(window, meta, input_origin=(1000, 1000))
out = modisp(window, meta, input_origin="unknown", cfa_phase=(0, 0))
```

A custom pipeline without a `default_crop` stage takes `input_origin` too, on DNGs that have no opcode lists.

A tensor smaller than the image its metadata describes raises a `CropError` unless you pass one of these. A window
cut without a margin renders its border from the nearest pixels it has, with one `CropPlanningWarning`. `tile_dng`
([Cut a DNG into tiles](#cut-a-dng-into-tiles)) saves windows with their margin.

## Choose the output color space

sRGB is the default. Display P3, ProPhoto RGB and CIELAB are also available:

```python
p3 = modisp("photo.dng", output_space="p3")
prophoto = modisp("photo.dng", output_space="prophoto")
lab = modisp("photo.dng", output_space="lab")
xyz = modisp("photo.dng", output_space="xyz_d50")      # linear, scene-referred XYZ (D50), from XYZPipeline

pipe = modisp.StandardPipeline(output_space="p3")      # or set it on a pipeline
```

## Get the output of a stage

`pipe.trace` renders and keeps the output of every stage, by name, in pipeline order. `.output` is the final image,
the same as the call returns.

```python
pipe = modisp.StandardPipeline()
tr = pipe.trace("photo.dng")
srgb = tr.output

for name, x in tr.items():
    print(name, tuple(x.shape))
```

To keep only some stages:

```python
tr = pipe.trace("photo.dng", stages=["demosaic", "camera_to_xyz"])
camera_rgb = tr["demosaic"]        # (1, 3, H, W) camera RGB, before the default crop
```

`return_intermediates=True` (or a list of names) on any render call returns `(output, trace)`:

```python
srgb, stages = modisp("photo.dng", return_intermediates=True)
```

`return_intermediates=[]` keeps no stage: it returns `(output, stages)` with an empty `StageOutputs`.

To watch a render, pass `on_stage=fn`. It is called as `fn(name, x, meta)` after every stage, with that stage's
output (do not change it in place). `modisp.debug` has ready-made helpers:

```python
tr = pipe.trace("photo.dng", on_stage=modisp.debug.print_stage)   # prints each stage as it runs
modisp.debug.print_shapes(tr)                                     # one line per stage
modisp.debug.save_stages(tr, "stages")                            # stages/00_pre_linearization_operations.png, ...
```

To render with only part of the pipeline, slice it. A name end is included, an integer stop is not
([slicing rules](02-pipelines.md#slice-split-and-combine-pipelines)).

```python
front = modisp.StandardPipeline()[:"xyz_to_prophoto"]    # stages 1-8, the same as [:8]
prophoto_linear = front("photo.dng")
```

### Stage outputs of a crop

`trace` works with a crop, and each output is cut to it:

- From `default_crop` on, the output is exactly the crop (before `orientation_flip`, in the image's unrotated frame).
- From `post_demosaic_operations` up to `default_crop`, it is the rectangle `default_crop` reads for the crop.
- Before `post_demosaic_operations` the stages work on the raw planes. The output is the raw window the crop is
  computed from: the crop's raw rectangle plus the margin that later stages read (demosaicing, warps, bad pixel
  repair). It is larger than the crop. From `demosaic` on, it is on the demosaiced grid.

The same rectangles come back whether the crop renders on its raw window or is cut from a full render (which happens when
a stage cannot render a crop on its own). Near the window's edge, the margin's own pixels are computed with less context and can
differ from the full render. The crop itself never does.

## Render from a raw tensor

`load_raw` gives you the raw image and its metadata separately. Rendering them is the same as rendering the path.

```python
raw, meta = modisp.load_raw("photo.dng")        # raw: (1, 1, H, W)
out = modisp.StandardPipeline()(raw, meta)      # same as pipe("photo.dng")
```

`raw` is the stored values divided by 65535, as float32, not yet linearized. Black is above 0, and white is often far
below 1. That is the input of the pipeline. `values=` chooses another form:

| `values=` | `raw` | Use |
|---|---|---|
| `"scaled"` (default) | float32, stored / 65535 | the usual pipeline input |
| `"stored"` | uint16, the integers in the file | a pipeline takes it as it is |
| `"linear"` | float32, black at 0 and white at 1 (the same as `modisp.linearize(raw, meta)`) | noise models, raw networks |

With `"linear"`, `pipe(raw, meta)` skips the stages that were already applied, up to and including
`linearization`. Always pass the `meta` that came back with it.

A pipeline reads the scale of a raw tensor from its type. An integer tensor holds stored values. A float tensor is
stored / 65535, unless its largest value is above 2, in which case it holds stored values. A network output that
overshoots 1.0 is therefore still read as scaled.

For values with black at 0 and white at 1, use `linearize`. It is the render up to and including the `linearization` stage:

```python
lin = modisp.linearize(raw, meta)               # (1, 1, H, W) in [0, 1]
# lin equals modisp.StandardPipeline()[:"linearization"](raw, meta)

crop_lin = modisp.linearize(raw, meta, crop=modisp.Crop(1000, 1000, 256, 256))
# only the raw window this crop needs, with its margin
```

To put a network on the linearized raw, split the pipeline
([Render a crop on part of a pipeline](02-pipelines.md#render-a-crop-on-part-of-a-pipeline)).

A list of `Metadata` for a list of images is stacked with `Metadata.stack` when the images have one shape, and
raises a `ValueError` otherwise. Render images of different shapes separately.

A list of raw tensors with different plane counts (1-plane Bayer, 3-plane LinearRaw) renders with one `Metadata`:
`pipe([raw_bayer, raw_linear], modisp.Metadata.stack([m1, m2]))`. The images are split by plane count, each group
is rendered with its own part of the metadata, and the list comes back in input order. This also works with a crop
per image and with a `LearnableMetadata`.

`modisp.read_metadata` reads only the metadata ([04-metadata.md](04-metadata.md)).

## Cut a DNG into tiles

`tile_dng` cuts a DNG into tiles of the output, each with the raw margin it needs. You can render the tiles later,
in any order, without the DNG, and stitch them back. Pass `out_dir` to save the tiles to disk and open them again
with `modisp.load_tiles`.

```python
tiles = modisp.tile_dng("photo.dng", tile_size=1024)
pipe = modisp.StandardPipeline()
image = tiles.stitch([pipe(batch) for batch in tiles.batches(4)])
# (1, 3, H, W), equal to modisp("photo.dng")
```
