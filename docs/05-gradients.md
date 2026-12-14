# Gradients

This page is for training and optimizing through the pipeline: gradients to the raw image, fitting metadata to a
target, training a stage or a network, and the modes that decide what a clip does to the gradient. Most tasks need
only the default mode, `exact_hard`.

Gradients flow from any stage back to earlier stages, to the raw input and to the metadata. A call records the
autograd graph only when something can receive a gradient: an input that requires grad, a learnable metadata field,
or a stage with trainable parameters. Other calls run without a graph.

A crop gives the same gradient for its pixels as the full image and needs much less memory.

## Get the gradient of the raw image

Set `requires_grad` on the raw tensor and call `backward` on any function of the output.

```python
import modisp
import torch
import torch.nn as nn
import torch.nn.functional as F

raw, meta = modisp.load_raw("photo.dng")
raw.requires_grad_()
srgb = modisp(raw, meta, crop=modisp.Crop(1000, 1000, 256, 256))
srgb.mean().backward()
# raw.grad is (1, 1, H, W), non-zero only around the crop
```

## Fit metadata to a target image

`meta.learnable(...)` returns a `LearnableMetadata`, an `nn.Module` whose parameters are the chosen fields (float64,
or float32 on MPS). `meta` itself does not change. Pass the module wherever a `Metadata` goes: to a pipeline or to
`modisp(...)`, with or without a crop. The render equals the file's until the parameters change.
Derived fields are recomputed in every forward pass, so the gradient reaches the chosen field.
`modisp.LEARNABLE_FIELDS` lists the fields that can be learned.

This example fits the white point and the exposure of a render to a target image.

```python
raw, meta = modisp.load_raw("photo.dng")
crop = modisp.Crop(1000, 1000, 256, 256)
target = modisp(raw, meta.replace(as_shot_neutral=[0.55, 1.0, 0.5], exposure=0.5), crop=crop)

fit = meta.learnable("as_shot_neutral", "exposure")
opt = torch.optim.Adam(fit.parameters(), lr=1e-2)
for step in range(200):
    loss = F.mse_loss(modisp(raw, fit, crop=crop), target)
    opt.zero_grad()
    loss.backward()
    opt.step()

fitted = fit.freeze()                 # a plain Metadata with the fitted values, same field shapes as meta
print(fitted["as_shot_neutral"], fitted["exposure"])
# a multiple of [0.55, 1.0, 0.5] (the white point is defined up to scale), and about 0.5
```

`fit` is a module: it moves with `fit.to(device)` and saves with `fit.state_dict()`. `fit.metadata` is the live view
of the metadata with the current parameter values. In a batch, each image gets its own parameter, and
`meta.learnable(..., shared=True)` learns one value for the whole batch.

## Train a stage

A stage with trainable parameters trains like any PyTorch module. Here a small network replaces the tone curve and
learns to reproduce the default render.

```python
tone_net = nn.Sequential(nn.Conv2d(3, 16, 1), nn.ReLU(), nn.Conv2d(16, 3, 1), nn.Sigmoid())
pipe = modisp.StandardPipeline(mode="soft").replace("tone_map", tone_net)
opt = torch.optim.Adam(tone_net.parameters(), lr=1e-2)

for step in range(200):
    top, left = torch.randint(0, 2700, (2,)).tolist()      # needs a rendered image of 2956 px or more per side
    crop = modisp.Crop(top, left, 256, 256)
    loss = F.mse_loss(pipe(raw, meta, crop=crop), modisp(raw, meta, crop=crop))
    opt.zero_grad()
    loss.backward()
    opt.step()
```

This pipeline uses `mode="soft"` because `tone_net` works on each pixel on its own. In the default mode, a pixel
clipped by a later stage gets no gradient. `mode="surrogate"` also works and keeps the exact image
([Rendering modes](#rendering-modes)). A network with spatial context, such as a U-Net, usually trains well in the
default mode.

A network on the linearized raw (denoising, demosaicing research) goes between the two halves of `pipe.split`. Pass
the same crop to both ([02-pipelines.md](02-pipelines.md#render-a-crop-on-part-of-a-pipeline)).

```python
raw_net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 3, padding=1), nn.ReLU())
front, back = modisp.StandardPipeline().split(before="post_linearization_operations")
crop = modisp.Crop(1000, 1000, 256, 256)
lin = front(raw, meta, crop=crop)                            # black at 0, white at 1
loss = F.mse_loss(back(raw_net(lin), meta, crop=crop), modisp(raw, meta, crop=crop))
loss.backward()
```

### What trainable and train() do

Three separate things decide what is learned and how a module behaves:

- `trainable=True` (or `pipe.set_trainable(...)`) sets `requires_grad` on the parameters of the stages. It does not
  call `train()` or `eval()`, so a BatchNorm or Dropout layer of your own keeps the mode you gave it. A stage
  instance you add keeps its own `trainable`. Stages a pipeline builds itself take the pipeline's
  ([02-pipelines.md](02-pipelines.md#write-a-custom-stage)).
- Metadata is made learnable with `meta.learnable(...)`, as above. `trainable` does not affect it.
- `pipe.train()` and `pipe.eval()` are the standard PyTorch switches for training and evaluation behavior.

```python
net = nn.Sequential(nn.Conv2d(3, 3, 1), nn.BatchNorm2d(3))
pipe = modisp.Pipeline(modules=[net, "gamma_correction"])
pipe.train()
pipe.set_trainable(False)
print(net[1].training, net[0].weight.requires_grad)
# True False
```

## Rendering modes

The pipeline clips in many places: at the black and white levels, at the edges of color tables, at the ends of the
tone curve. The `mode` of a pipeline sets what a clip does to the gradient. There are four.

- `exact_hard` (the default, alias `"hard"`) renders the exact DNG image with its true gradient. A pixel that a clip
  cuts off, and a pixel on a flat part of the tone curve, gets a gradient of zero.
- `soft` replaces each clip with a smooth one that keeps a small slope past the limit. The image differs a little
  from the exact one near and past the limits, and every pixel gets a gradient. Values well inside the valid range
  render exactly as in `exact_hard`.
- `surrogate` renders the exact image and uses the gradient of `soft`. When a gradient is needed, each
  stage runs twice, once as `exact_hard` for the value and once as `soft` for the gradient. A training step costs
  about as much as `exact_hard` plus `soft`. Without a gradient it costs the same as `exact_hard`.
- `straight_through` renders the exact image and passes the gradient through each clip as if the clip were not there.
  That includes the clips of opcode results and the ends of the tone curve. A flat part of a curve that is not a
  clip, such as a flat tone-curve segment inside the range or the exposure toe, keeps its zero gradient.

```python
pipe = modisp.StandardPipeline(mode="exact_hard")              # the default
pipe = modisp.StandardPipeline(mode="soft")                    # softness=1.0 by default
pipe = modisp.StandardPipeline(mode="surrogate")               # exact image, soft gradient
pipe = modisp.StandardPipeline(mode="straight_through")        # exact image, gradient passed through the clips

sched = modisp.SoftnessSchedule(pipe, start=1.0, end=0.0, steps=1000)
sched.step()                                                   # once per training step
```

The output clip of the demosaic follows the mode too: in `exact_hard` it gives a gradient of zero where it binds, and
in `straight_through` it passes the gradient through. AHD rounds nothing to 16 bits. The bilinear demosaic keeps the
SDK's 16-bit integer steps.

`softness` (0 to 1) sets the width of the smooth part of each clip in `soft` and `surrogate`, and `soft_tail` sets the
slope past a limit. Annealing to `softness=0` gives the exact default render at the end of training.

In `surrogate`, the gradient of each stage is the soft one taken at the exact input of the stage, because the stage
before it returned exact values. It is not the gradient of any single image function, but a clip never cuts it to
zero.

The mode belongs to the pipeline and is decided when it runs. A pipeline gives its `mode`, `softness` and
`soft_tail` to the stages it runs for the length of the call, and nothing is written on the stages. Two threads can
render with one shared stage in different modes at the same time. Every stage in the pipeline runs in the pipeline's
mode: a stage you pass in or add later (`insert`, `append`, `replace`, `pipe.stages["name"] = ...`, `+`), a stage
inside it and a nested pipeline. The same holds for `softness` and `soft_tail`. There are no per-stage modes inside a
pipeline. A stage's own `mode=` applies only when you call the stage on its own, outside a pipeline.
MOD-ISP warns when you add a stage built with a different `mode=` to a pipeline.

### Clip in a custom stage

A custom stage (a subclass of `modisp.Stage`) supports all four modes if it clips through the helpers of the base
class. The pipeline sets the mode. The stage only has to clip through these:

- `self._clip(x, lo, hi)` clips to `[lo, hi]`. `lo=None` clips from above only.
- `self._opcode_clip(x, lo, hi)` is the clip of an opcode result.
- `self._wrap_leaky(g, x, lo, hi)` computes `g(x)` for a function `g` that needs an input in `[lo, hi]`, such as a
  table lookup.

For soft behavior that the helpers do not cover, branch on `self.leaky`, which is True while the stage runs its soft
code. The stage writes only the exact and the soft behavior. `surrogate` and `straight_through` follow from them: the
pipeline runs the stage with the clips set to `exact_hard` and to `soft` for `surrogate`, and the helpers pass the
gradient through for `straight_through`.

```python
class Gain(modisp.Stage):
    required_metadata = []

    def __init__(self, gain=2.0, **kw):
        super().__init__(**kw)
        self.gain = gain

    def forward(self, x, meta):
        return self._clip(x * self.gain)          # exact, soft or passed through, by mode


pipe = modisp.StandardPipeline(mode="surrogate")
pipe.insert_after("tone_map", Gain())              # runs in the pipeline's mode, here surrogate
```

A plain `nn.Module` has no clips of its own: it runs once in every mode and gets its true gradient. A clip written
directly with torch ops gets neither the soft nor the passed-through behavior. Use `self._clip`. For a clip that
stays exact in `soft` mode too, use `self._keep_gradient(x, clipped)`, which passes the gradient through in
`straight_through`.

In `surrogate`, the forward of a stage runs twice. A stage whose forward has side effects, or one that can compute
both passes more cheaply, overrides `surrogate_forward(self, run, x, meta)`. `run(t)` runs the stage on `t`, and
`return run(x)` opts out and gives the `exact_hard` gradient. The returned value must be the `exact_hard` one.

## Reduce memory

`checkpoint=True` keeps only the input of each stage during the forward pass and recomputes the rest in the backward
pass. The gradients are the same.

```python
pipe = modisp.StandardPipeline(checkpoint=True)
```
