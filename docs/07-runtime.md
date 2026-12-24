# Runtime

This page is for running a render on a device, making it faster, and understanding the warnings and errors the
library raises. Nothing here is needed for a first render: `modisp("photo.dng")` runs on the CPU.

## Choose a device

A call renders on the device of its input. A DNG path renders on the CPU unless you pass `device=`. A pipeline
moved with `.to(device)` renders on that device.

```python
import torch
import modisp

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
raw, meta = modisp.load_raw("im1.dng")
crop = modisp.Crop(300, 500, 256, 256)

cpu = modisp(raw, meta, crop=crop)                              # raw is on the CPU
moved = modisp(raw.to(device), meta.to(device), crop=crop)      # renders where the tensors are
by_name = modisp(raw, meta, crop=crop, device=device)           # moves the inputs for you

pipe = modisp.StandardPipeline().to(device)                     # a pipeline on a device
srgb = pipe("im1.dng", crop=crop)
print(srgb.device.type == torch.device(device).type)
# True
print(float((moved.cpu() - cpu).abs().max()) < 1e-5)
# True: the device changes the result by float rounding only
```

`Metadata` has `.to(device)` too, and moves everything it holds. A pipeline remembers the device it was moved to,
even one with no parameters, so `pipe.to("mps")` is not lost. The raw tensor and the metadata can be on different
devices: CPU inputs into a pipeline on MPS render on MPS, and MPS inputs into a pipeline on the CPU render on the CPU.

Tensors in a render are float32. A float64 raw tensor is accepted and gives a float64 output (a float64 NumPy
array is cast to float32 first). A float16 or bfloat16
raw tensor raises `ModispError`, and float64 on MPS raises `ModispDeviceError`.

## Control the autograd graph

A call records an autograd graph only when an input, a metadata tensor or a stage parameter can receive a gradient
([05-gradients.md](05-gradients.md)). `grad=True` or `grad=False` on the call overrides this: `grad=True` forces a graph even inside `torch.no_grad()`,
and `grad=False` never records one. Without `grad=`, `torch.no_grad()` turns recording off as it does everywhere. `modisp.graph_needed(x, meta, stages)` answers the question the call asks.

```python
r = raw.clone().requires_grad_()
print(modisp(r, meta, crop=crop).requires_grad)
# True
print(modisp(r, meta, crop=crop, grad=False).requires_grad)
# False
print(modisp(raw, meta, crop=crop).requires_grad)
# False
print(modisp.graph_needed(r, meta), modisp.graph_needed(raw, meta))
# True False
```

A call without a graph takes faster inference paths, so do not request gradients you do not need.

## Make a render faster

Four things matter in practice.

- Render a crop, not the whole image, when the loss or the display needs only a part of it
  ([01-rendering.md](01-rendering.md#render-a-crop)). The cost grows with the number of pixels.
- Reuse the pipeline. `modisp(...)` keeps one for each configuration, device and thread, and a pipeline you build
  yourself can be called any number of times.
- Cache the metadata. Reading the tags of a DNG takes a noticeable part of the time of a small render. The results
  are kept in memory by path, size and modification time. To keep them on disk between runs, set
  `metadata_cache_dir="cache"` on the pipeline, `modisp.options.metadata_cache_dir`, or the environment variable
  `MODISP_METADATA_CACHE_DIR`.
- Render many files with the tools of [06-datasets.md](06-datasets.md) instead of a long list of paths in one call. A call
  with 50 or more paths issues a `PerformanceHint`.

```python
pipe = modisp.StandardPipeline(metadata_cache_dir="cache")
pipe("im1.dng", crop=crop)
# the first read of a file in a process stores its metadata in cache/, as a pickle named after the file
```

### Set options

`modisp.options` holds the switches of this page. Read and set them as attributes, or set them for one block:

```python
print(modisp.options)
# modisp.options(optimize_runtime=True, metadata_cache_dir=None)
modisp.options.optimize_runtime = False
with modisp.options(optimize_runtime=True, metadata_cache_dir="cache"):
    print(modisp.options.metadata_cache_dir)
# cache
print(modisp.options.optimize_runtime)
# False
modisp.options.optimize_runtime = True
```

| Option | Default | Meaning |
|---|---|---|
| `optimize_runtime` | `True` | the scheduling optimizations below |
| `metadata_cache_dir` | `None` | the on-disk metadata cache that pipelines and datasets built afterwards use |

The environment variables `MODISP_OPTIMIZE_RUNTIME` and `MODISP_METADATA_CACHE_DIR` give the initial values. A
change is passed on to DataLoader and renderer workers started afterwards. A `with modisp.options(...)` block
applies to the current thread only (other threads keep their values) and to the workers that `RawLoader` and
`render_many` start inside it. For your own DataLoader or other processes, assign the option
(`modisp.options.metadata_cache_dir = ...`). If any value in the call is invalid, nothing changes. Calling `modisp.options(...)` without `with` has no
effect and warns; assign the attribute to change an option for the whole process. `modisp.options.status()` returns each
option with its value and source (`"set"` for an environment variable or an assignment, else `"default"`). Under
`"active"` it shows which optimizations are on.

### Turn off the runtime optimizations

The library schedules work in ways that do not change the output. CPU renders without a graph run in strips of rows
to keep intermediates small, files are decoded on a background thread while the previous one renders, and the
memory allocator is tuned on Linux. They are on by default. To run the plain whole-image path, turn them off for
this process and the workers it starts:

```python
with modisp.options(optimize_runtime=False):
    plain = modisp(raw, meta, crop=crop)
print(float((plain - modisp(raw, meta, crop=crop)).abs().max()))
# 0.0
print(modisp.options.status()["active"]["row_strips"])
# True
```

`MODISP_OPTIMIZE_RUNTIME=0 python script.py` does the same from the environment.

### Compile a pipeline

`pipe.compile()` compiles the stages with `torch.compile`. A stage is compiled when it sees the same input shape for
the second time, and at most eight shapes are compiled per stage. Calls with a new shape run eagerly until they
repeat. This suits training on fixed-size patches and long runs on one image size. For a few calls, the compile time
is not recovered. Keyword arguments go on to `torch.compile`, and `pipe.compile(False)` returns to eager execution.

```python
fast = modisp.StandardPipeline().compile()
for _ in range(3):
    out = fast(raw, meta, crop=crop)        # the second call compiles, the third runs compiled
print(float((out - cpu).abs().max()) < 1e-5)
# True
```

A compiled render matches the eager one to float rounding.

## Watch a render

`pipe.trace` keeps the output of every stage, and its `on_stage` hook is called after each stage as
`on_stage(name, x, meta)` ([01-rendering.md](01-rendering.md#get-the-output-of-a-stage)). `modisp.debug` prints and saves
what a trace holds.

```python
pipe = modisp.StandardPipeline()

tr = pipe.trace("im1.dng", crop=crop)
modisp.debug.print_shapes(tr)
# [ 0] pre_linearization_operations   (1, 1, 266, 266)
#  ...
# [16] orientation_flip               (1, 3, 256, 256)

def watch(name, x, metadata):
    print(name, float(x.mean()))

pipe.trace(raw, meta, crop=crop, stages=[], on_stage=watch)     # called after every stage; keeps no outputs

modisp.debug.save_stages(tr, "stages")
# writes stages/00_pre_linearization_operations.png ... stages/16_orientation_flip.png
```

The shapes are those of a crop render. The stages before `post_demosaic_operations` hold the raw window with the
margin that later stages need ([01-rendering.md](01-rendering.md#stage-outputs-of-a-crop)). `stages=[]` keeps no outputs,
so a hook alone costs no memory. `pipe.summary()` lists the stages with their parameter counts and the metadata they
read.

## Warnings

Every warning of the library is a `modisp.ModispWarning`. It names the stage, what happened and what you can do, and
it points at the line of your code that made the call.

| Class | Meaning |
|---|---|
| `StageCompatibilityWarning` | a pipeline edit, or building a pipeline, gave a stage a color space other than its `in_space` |
| `CropPlanningWarning` | a crop was planned around something estimated or left out: a stage whose receptive field was measured, not declared, a raw crop without a margin, intermediates with no fixed window, tiles planned for another pipeline |
| `CropFallbackWarning` | a crop was cut from a full render, because a stage cannot render a crop on its own; this costs the full render |
| `PerformanceHint` | a call would be faster another way, for example a long list of paths |
| `FallbackWarning` | a call ran differently than requested, such as an inference render that moved to the CPU |
| `MetadataWarning` | a metadata field was missing or malformed and a default was used, or has different shapes across a batch and is kept per image |
| `OpcodeWarning` | a DNG opcode could not be parsed or is not supported, and was skipped |

Silence one kind, or all of them, with the standard filters:

```python
import warnings

warnings.filterwarnings("ignore", category=modisp.StageCompatibilityWarning)
warnings.filterwarnings("ignore", category=modisp.ModispWarning)
```

## Errors

- A render without a graph that fails on a GPU, from running out of memory or from an operation the device lacks, is
  run again on the CPU. The output is the CPU result on the original device, and a `FallbackWarning` says so.
- A render with a graph does not fall back, because moving a training step to another device changes where the
  outputs live. It raises `modisp.ModispMemoryError` for out-of-memory and `modisp.ModispDeviceError` for other
  device failures. Both are subclasses of `modisp.ModispError`, and `ModispMemoryError` is also a `MemoryError`. The
  message names the stage. Crops, a smaller batch, or `StandardPipeline(checkpoint=True)` reduce the memory of a
  training step ([05-gradients.md](05-gradients.md#reduce-memory)).
- A raw tensor smaller than the image its metadata describes raises `modisp.CropError` (a `ModispError` and a
  `ValueError`), because the pipeline cannot know where the tensor sits in the image. Pass `input_origin=(top, left)`,
  or `input_origin="unknown"` to skip the spatial operations
  ([01-rendering.md](01-rendering.md#render-a-window-you-cut-yourself)).
- A stage that reads a metadata field the `Metadata` does not have raises `modisp.errors.MissingMetadataError` (a
  `KeyError` and a `ModispError`). The message names the stage and the field
  ([02-pipelines.md](02-pipelines.md#write-a-custom-stage)).
- A stage name that does not exist raises `modisp.UnknownStageError`.
