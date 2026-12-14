# MOD-ISP documentation

One page for each kind of task. The [top-level README](https://github.com/KaranpreetRaja/modisp/blob/main/README.md) has the install steps, a quick start and the
table of the 17 stages with their names.

```python
import modisp

srgb = modisp("photo.dng")        # (1, 3, H, W), float32 in [0, 1]
print(modisp.StandardPipeline().names()[:3])
# ['pre_linearization_operations', 'linearization', 'post_linearization_operations']
```

## Which page do I need

| I want to | Page |
|---|---|
| render a file, a list of files or a crop, keep the output of a stage, choose the output color space | [01-rendering.md](01-rendering.md) |
| remove, replace or insert a stage, use a network as a stage, write a stage (`modisp.Stage`), set the exposure | [02-pipelines.md](02-pipelines.md) |
| add denoising, blur, sharpening, saturation or tone edits | [03-optional-stages.md](03-optional-stages.md) |
| read or edit the metadata of a DNG, use a batch of metadata, read opcodes | [04-metadata.md](04-metadata.md) |
| get gradients, fit metadata, train a stage, choose a mode (`exact_hard`, `soft`, `surrogate`, `straight_through`) | [05-gradients.md](05-gradients.md) |
| train on many files, sample patches, render a directory | [06-datasets.md](06-datasets.md) |
| choose a device, speed a render up, handle a warning or an error | [07-runtime.md](07-runtime.md) |

## Terms used on every page

- **Stage**: one step of a pipeline. Stages have names (`demosaic`, `tone_map`, ...), and the names address them.
- **Pipeline**: an ordered list of named stages. `modisp.StandardPipeline` has the 17 standard ones. Its stages
  are in `pipeline.modules`, a name kept from the paper.
- **`modisp.Stage`**: the class to subclass for a stage of your own. Any `nn.Module` also works as a stage.
- **Metadata**: the DNG values the stages read, held by a `modisp.Metadata`. `modisp.read_metadata` and
  `modisp.load_raw` give you one.
- **Crop**: any rectangle of the rendered image that you ask the pipeline to render, `modisp.Crop(top, left, height, width)`.
- **Tile**: one piece of a grid that covers a whole image, made by `modisp.tile_dng` to render a large image in
  parts or save it to disk.
- **Patch**: one training sample of a `PatchDataset`, a fixed-size crop of a rendered image.
- **Mode**: what the clips of a pipeline do to the gradient. It is `exact_hard` unless you change it.

The examples use `photo.dng`, `im1.dng`, `im2.dng` and so on. Use any DNG. Sizes and values in comments come from
the author's files, so yours will differ.
