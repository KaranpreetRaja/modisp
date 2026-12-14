# Pipelines

This page is for changing what a render does: removing, replacing and inserting stages, using a neural network or a
stage of your own, splitting a pipeline in two, and overriding metadata. To render with the standard pipeline as it
is, see [01-rendering.md](01-rendering.md).

A pipeline is an ordered list of named stages. Each stage maps an image tensor `(N, C, H, W)` to another one and may
read metadata. Any `nn.Module` can be a stage, and `modisp.Stage` is the base class for stages that use the metadata
or the rendering modes. `modisp.StandardPipeline()` has the 17 stages of the DNG specification (the table is in the
[README](https://github.com/KaranpreetRaja/modisp/blob/main/README.md#stages)).

## List the stages

`names()` returns the stage names in order, and indexing by name returns a stage. `pipe.stages` is the same view as
a mapping (`pipe.stages["tone_map"]`, `list(pipe.stages)`). `pipe.modules` is an alias of it, kept because the
paper's Figure 3(c) uses it.

```python
import modisp
import torch
import torch.nn as nn

pipe = modisp.StandardPipeline()
print(pipe.names())
# ['pre_linearization_operations', 'linearization', ..., 'orientation_flip'], 17 names

tone = pipe["tone_map"]        # the stage named "tone_map"
idx = pipe.index("tone_map")   # its position, 12
```

`pipe.modules` also takes `del`, as in the paper: `del pipe.modules["tone_map"]` removes a stage by name, and
`pipe.insert(idx, stage)` puts a new one back at that position.

## Remove, insert and replace stages

These methods change the pipeline in place and return it.

- `insert(where, stage)` puts a stage before the stage called `where`, or before position `where` if it is an
  integer.
- `insert_after(anchor, stage)` puts a stage after the stage `anchor`.
- `replace(old, stage)` swaps a stage. The new one keeps the name of the old one.
- `remove(*names)` takes several names, and `append(stage)` adds a stage at the end.
- `insert`, `insert_after`, `append` and `replace` take `name=` for the new stage.

A stage is a module instance, a registered name (`"saturation"`) or a `(name, kwargs)` pair, as in `modules=`.
`pipe.copy()` returns an independent deep copy. If a `set_metadata` override holds a tensor that is part of an
autograd graph, the copy stores it as a detached value.

```python
pipe = modisp.StandardPipeline()
pipe.remove("profile_lut", "rgb_tables")
pipe.insert_after("demosaic", nn.Conv2d(3, 3, 3, padding=1), name="my_denoiser")
pipe.insert("tone_map", "saturation")                                     # goes right before tone_map
pipe.replace("demosaic", modisp.modules.Demosaic(algorithm="bilinear"))
pipe.append(nn.Identity(), name="last")
```

A pipeline can also leave out stages when it is created:

```python
no_tone = modisp.StandardPipeline(exclude=["tone_map", "profile_lut"])      # 15 stages
```

A name that is not a stage of the pipeline raises `modisp.UnknownStageError` (a `KeyError`) that suggests the closest
name and lists the valid ones. `"tone_map" in pipe` tests for a stage. Aliases work, and so does a stage object.

Building or editing a pipeline warns with `StageCompatibilityWarning` when a stage would receive a color space
other than its `in_space`, for example a demosaic placed after `tone_map`. The warning points at the line that built
the pipeline.

## Use a neural network as a stage

A network can replace any stage. Here it replaces the tone curve and receives the same ProPhoto RGB image.

```python
my_tone_net = nn.Sequential(nn.Conv2d(3, 16, 1), nn.ReLU(), nn.Conv2d(16, 3, 1), nn.Sigmoid())
pipe = modisp.StandardPipeline().replace("tone_map", my_tone_net)
srgb = pipe("photo.dng")        # (1, 3, H, W)
```

The parameters of the network are part of `pipe.parameters()` and can be trained
([05-gradients.md](05-gradients.md#train-a-stage)).

## Add an optional stage

The optional stages (denoising, blur, sharpening, color and tone edits) are registered by name. They are described
in [03-optional-stages.md](03-optional-stages.md). `modisp.list_stages(optional=True)` lists them, and `modisp.list_stages()` lists every
registered name once, with no aliases. `modisp.stage_class("saturation")` returns the class of a stage by name, and
raises `modisp.UnknownStageError` with a "did you mean" hint for a name that does not exist.

```python
pipe = modisp.StandardPipeline()
pipe.insert_after("demosaic", "bilateral_denoise")
pipe.insert_after("tone_map", modisp.stage_class("saturation")(1.2))
srgb = pipe("photo.dng")
```

## Build a pipeline from stage names

`modisp.Pipeline` builds a pipeline from a list of registered names, or `(name, kwargs)` pairs that pass constructor
arguments.

```python
small = modisp.Pipeline(modules=["linearization", "demosaic", "default_crop", "camera_to_xyz",
                                 "xyz_to_prophoto", "color_space_transform", "gamma_correction"])
srgb = small("photo.dng")       # sRGB from these 7 stages only

tuned = modisp.Pipeline(modules=["linearization", "demosaic", ("bilateral_denoise", {"sigma_range": 0.05}),
                                 "default_crop", "camera_to_xyz", "xyz_to_prophoto",
                                 ("saturation", {"saturation": 1.3}), "color_space_transform",
                                 "gamma_correction"])
```

## Write a custom stage

Subclass `modisp.Stage` and define `forward(self, x)` or `forward(self, x, meta)`. `x` is the image `(N, C, H, W)`
and `meta` is the `Metadata` of the batch. Set `required_metadata`, a list of the metadata fields the stage reads
(`[]` for none). A field does not have to come from the DNG: add it with `replace`. If you define `__init__`, pass
`**kw` on to `super().__init__` so the stage accepts `trainable`, `softness` and the other options of a stage.
A `forward` you write behaves the same when you call the stage alone and when a pipeline calls it: the metadata
check and the mode apply in both.

These class attributes tell the pipeline what the stage does. They are optional:

- `receptive_field`: how many neighboring pixels on each side an output pixel depends on.
- `in_space`, `out_space`: the color space the stage expects and produces.

A stage is named after its class in snake case (`Brightness` is `brightness`, and a name that is taken gets `_2`).
Pass `name=` to choose another. A stage runs in the mode of the pipeline that runs it, so it needs no `mode` of its
own ([05-gradients.md](05-gradients.md#clip-in-a-custom-stage)).

```python
import torch.nn.functional as F

class Brightness(modisp.Stage):
    required_metadata = ["brightness"]           # a custom field
    receptive_field = 0                          # each output pixel depends only on the same input pixel
    in_space = out_space = "prophoto"

    def forward(self, x, meta):
        return x * meta["brightness"].view(-1, 1, 1, 1)


class BoxBlur(nn.Module):                        # a plain nn.Module works too
    receptive_field = 1                          # reads a 3 x 3 neighborhood

    def forward(self, x):
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


pipe = modisp.StandardPipeline()
pipe.insert_after("tone_map", Brightness())
pipe.insert_after("demosaic", BoxBlur())

raw, meta = modisp.load_raw("photo.dng")
srgb = pipe(raw, meta.replace(brightness=1.2))      # (1, 3, H, W)
```

A plain `nn.Module` has no clips of its own, so it runs the same in every mode.

A stage with parameters should create them with `requires_grad=self.trainable`. `trainable` is a setting of the
stage (`False` by default), and a stage you pass to a pipeline keeps the value it was built with. Only the stages a
pipeline builds itself, from names or classes, take the pipeline's `trainable`. So
`modisp.Pipeline(modules=[Learned], trainable=True)` builds `Learned` with `trainable=True`, while
`modisp.Pipeline(modules=[Learned()], trainable=True)` and `pipe.append(Learned())` leave the instance as it was. To change
it later, call `pipe.set_trainable(...)` or `stage.set_trainable(...)`.

```python
class Scale(modisp.Stage):
    required_metadata = []

    def __init__(self, **kw):
        super().__init__(**kw)
        self.weight = nn.Parameter(torch.ones(1), requires_grad=self.trainable)

    def forward(self, x, meta):
        return x * self.weight

print(Scale().weight.requires_grad, Scale(trainable=True).weight.requires_grad)
# False True
```

To use a stage by name in `modules=[...]`, register it:

```python
modisp.register_stage("brightness", Brightness)
```

`register_stage` refuses a built-in name or one that is already registered, so a typo cannot replace `demosaic` for
every later pipeline. Pass `overwrite=True` to do it on purpose.

If a stage reads a field the metadata does not have, `modisp.errors.MissingMetadataError` names the stage and the
field: `Stage 'brightness' requires metadata field 'brightness'; add it with meta.replace(brightness=...) or
pipe.set_metadata(brightness=...)`. The check runs before a stage of your own runs, so it also covers a stage that
reads the field with `meta.get(...)`. The standard stages are not checked this way, since some list fields that are
optional for them.

### Custom stages and crops

`receptive_field` tells the crop planner how many extra pixels the stage needs, so a crop of a pipeline with custom
stages still equals the full render.

```python
crop = modisp.Crop(1000, 1000, 256, 256)
full = pipe(raw, meta.replace(brightness=1.2))
part = pipe(raw, meta.replace(brightness=1.2), crop=crop)
# part equals full[..., 1000:1256, 1000:1256]

print(pipe.caps("box_blur").describe())        # the declared capabilities of the stage
```

When `receptive_field` is not set, MOD-ISP derives it for stages built from standard layers (convolutions, pooling,
activations), and measures it once for image-only stages when they are added. It can also be set from outside the
class:

```python
pipe.set_caps("box_blur", receptive_field=1)
```

A stage that needs the whole image (a mean, a histogram) declares `global_stage = True`. A crop then renders the
full image and is cut from it.

`in_space` and `out_space` are checked against the neighboring stages. Inserting `Brightness` right after
`demosaic`, where the image is still in camera RGB, issues a `modisp.StageCompatibilityWarning`.

## Slice, split and combine pipelines

Slicing, `split` and `+` build new pipelines that share the stage objects. A slice end can be a position or a stage
name, and the two follow different rules:

| End | Rule | Example | Stages |
|---|---|---|---|
| integer | as in Python: the stop is excluded, negative counts from the end | `pipe[:3]`, `pipe[2:5]`, `pipe[-2:]` | 1-3, 3-5, 16-17 |
| name | the named stage is included, at either end | `pipe[:"demosaic"]`, `pipe["demosaic":"default_crop"]` | 1-4, 4-6 |
| mixed | each end keeps its own rule | `pipe[2:"tone_map"]` | 3-13 |

A slice with a step, such as `pipe[::2]`, raises a `TypeError`.

```python
pipe = modisp.StandardPipeline()
raw_part = pipe[:"demosaic"]                      # stages 1-4
rest = pipe["post_demosaic_operations":]          # stages 5-17
both = raw_part + rest                            # the full pipeline again

front, back = pipe.split(before="post_linearization_operations")    # or before=2
# front is pipe[:2] (stages 1-2), back is pipe[2:] (stages 3-17); front + back is pipe again
```

### Render a crop on part of a pipeline

A crop passed to a slice means the same rectangle of the output of the **whole** pipeline, so every part of a split
renders the crop. Pass the same crop to both halves. This is how a network goes on the linearized raw: put it between
the halves.

```python
front, back = pipe.split(before="post_linearization_operations")
lin = front(raw, meta, crop=crop)        # the raw window the crop needs, with the margin the later stages read
out = back(lin, meta, crop=crop)         # (1, 3, 256, 256)
# out equals pipe(raw, meta, crop=crop)

raw_net = nn.Conv2d(1, 1, 3, padding=1)                       # must keep the window's size
out = back(raw_net(lin), meta, crop=crop)
```

The front half returns the window of its last stage's output that the back half needs, in the frame of that stage:
the raw window (raw stages), then the same window on the demosaiced grid, then the rectangle `default_crop` reads,
then the crop before `orientation_flip`, then the crop. The back half takes that window, or the whole image at that
point, and cuts the window itself. Anything of another size raises a `CropError`.

The front half returns the whole image, and the back half cuts the crop from its full render, in two cases. One is
a stage of the whole pipeline that cannot render a crop on its own ([Custom stages and crops](#custom-stages-and-crops)). The
other is an opcode list before the split that moves the image under the crop (a TrimBounds or a warp in OpcodeList1
or 2). The result is the same, and a `CropPlanningWarning` names the reason. A pipeline you build from stage names
is not a slice, so a crop on it is a rectangle of its own output.

## Choose the demosaic algorithm and spec

`StandardPipeline` and `XYZPipeline` take two options. `modisp.render(...)` and `modisp(...)` pass them through.

```python
pipe = modisp.StandardPipeline(demosaic="bilinear", spec="1.7.1")
print(pipe.spec)
# 1.7.1
srgb = modisp("photo.dng", demosaic="bilinear", spec="1.7.1")
```

- `demosaic` is `"ahd"` or `"bilinear"`. The default (None) is AHD on 2 x 2 Bayer files, and a generic
  interpolation on X-Trans, staggered and four-color files, without a warning. `"bilinear"` is the DNG SDK's
  interpolation, including its 16-bit integer steps. The paper's reported PSNR was measured with it. AHD clips its
  output to [0, 1] but does not round it to 16 bits. An explicit `"ahd"` on a non-Bayer file issues one `FallbackWarning` and
  uses the generic interpolation.
- `spec` is the DNG SDK version the pipeline follows, shown by `pipe.spec` and `pipe.summary()`. `"1.7.1"` is the
  default and the only supported value. Any other value raises `ValueError` that lists the supported ones. It does
  not choose the demosaic algorithm.
- `output_space="xyz_d50"` in `modisp.render(...)` renders with `XYZPipeline`. The class takes no `output_space` of
  its own (it always outputs XYZ D50) and stays available for editing.

To change the algorithm of an existing pipeline, replace the stage with `Demosaic(algorithm=...)`:

```python
from modisp.modules import Demosaic

pipe = modisp.StandardPipeline()
pipe.replace("demosaic", Demosaic(algorithm="bilinear", balance_mosaic=False))
```

The output clip of the demosaic follows the mode of the pipeline. In `exact_hard` a value that the clip cuts off
gets a gradient of zero, and in `straight_through` the gradient passes through ([05-gradients.md](05-gradients.md#rendering-modes)).

AHD reads 5 px around each output pixel (bilinear 1 px), so crops stay equal to the full render for both. By default
it interpolates a white-balanced mosaic, using `camera_neutral` or `as_shot_neutral`. `balance_mosaic=False`
interpolates the raw values. Monochrome and linear raw images pass through.

## Set metadata on a pipeline or a stage

`pipe.set_metadata` overrides a field for every stage that reads it, in every call. It is the same as passing
`meta.replace(...)`: fields derived from the one you set are recomputed, and it applies to paths, dicts, `Metadata`
and crops alike. `exposure` is read by both the exposure curve and the tone map, so both see +0.5 EV.

```python
pipe = modisp.StandardPipeline()
pipe.set_metadata(exposure=0.5)
srgb = pipe("photo.dng")                         # +0.5 EV, same as meta.replace(exposure=0.5)
pipe.clear_metadata()
```

`set_metadata` overrides are not saved in `state_dict`. Set them again after loading a checkpoint.

A stage's own `set_metadata` applies to that stage only and wins over the pipeline's value for it.

```python
pipe["exposure_curve"].set_metadata(exposure=0.5)      # only the exposure curve sees this value
pipe["exposure_curve"].clear_metadata()
```

To change the metadata of a single render instead, edit a `Metadata` ([04-metadata.md](04-metadata.md#edit-fields)).
