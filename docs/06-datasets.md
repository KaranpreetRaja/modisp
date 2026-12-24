# Datasets and batch rendering

[01-rendering.md](01-rendering.md) renders a list of paths in one call. This page is for larger sets of DNGs: a dataset
that groups files by camera and size, a loader that prefetches batches, patch sampling for training, and a renderer
that spreads a directory over worker processes and devices.

Pick the tool for the job:

- To render a folder of DNGs to image files, use `render_many` ([Render a directory](#render-a-directory)).
- To train on random patches with your own PyTorch loop, use `PatchDataset` with `DataLoader(collate_fn=collate)`
  ([Batch with a DataLoader](#batch-with-a-dataloader), [Sample patches](#sample-patches)).
- To render or evaluate mixed cameras in large batches, use `RawLoader` ([Load batches](#load-batches)).

Everything is in `modisp.data`: `RawDataset`, `PatchDataset`, `RawLoader`, `collate`, `render_many` and
`RenderReport`.

Three arguments mean the same everywhere:

- `devices` is `"auto"` by default (every CUDA device, else MPS, else CPU), a single name such as `"cpu"`, or a
  sequence such as `("cuda:0", "cuda:1")`.
- `num_workers` is a number of worker processes. For a dataset constructor it is the number of threads that scan the
  headers. `0` runs in the calling process.
- `cache_dir` is a directory for cached results (metadata and the header scan).

## Make a dataset

`RawDataset` is a map-style dataset of DNG files. Build it from a directory (`from_directory`), a list of paths
(`from_paths`) or explicit raw and metadata sources (`from_pairs`). It reads each file's header and groups the files
that share camera make and model, raw size, CFA pattern, plane count and whether the EXIF orientation swaps height
and width. A loader builds every batch from one group, so a batch never needs padding.

An item is unbatched, like the item of any PyTorch dataset: `(raw, meta)`, a float32 `(C, H, W)` tensor of
`code / 65535` and a `Metadata` of batch size 1. (`modisp.load_raw` returns the same with a leading batch dimension
of 1.) It renders directly:

```python
import modisp
from modisp.data import RawDataset

pipe = modisp.StandardPipeline()
paths = ["im1.dng", "im2.dng", "photo.dng"]
dataset = RawDataset.from_paths(paths)
print(dataset)
# RawDataset(3 samples, 3 groups, sizes [1, 1, 1])

raw, meta = dataset[0]
print(raw.shape, raw.dtype)
# torch.Size([1, 1536, 2048]) torch.float32
print(pipe(raw, meta).shape)
# torch.Size([1, 3, 1512, 2016])
```

`desired_keys=[...]` limits the metadata extraction to a list of field names. Without it, every field is read.

`raw_dtype="uint16"` is an advanced option. An item is then the raw codes as the file stores them, `(C, H, W)`, and
the metadata as a plain dictionary. The loader uses this form internally, because moving 16-bit integers to the
device and converting there costs half the transfer of float32.

## Batch with a DataLoader

There are two ways to batch items, and both give a pipeline what it takes.

- `RawLoader` ([below](#load-batches)) is the fast path. It groups the dataset by camera and raw size, so any
  dataset works, decodes in worker processes, and moves 16-bit integers to the device. Use it for rendering and for
  datasets with mixed sizes.
- A stock `torch.utils.data.DataLoader` with `collate_fn=modisp.data.collate` fits code that already has a PyTorch
  training loop (samplers, `DistributedSampler`, your own workers). `collate` stacks the raws into `(N, C, H, W)` and
  the metadata with `Metadata.stack`. All items of a batch must have one raw size, which patches always do. A mix of
  sizes raises a `ValueError` that points to `RawLoader`.

```python
from torch.utils.data import DataLoader
from modisp.data import PatchDataset, collate

patches = PatchDataset(dataset, 128, patches_per_image=4, seed=0)
loader = DataLoader(patches, batch_size=4, collate_fn=collate, num_workers=0)
for raws, meta in loader:
    print(tuple(raws.shape), tuple(pipe(raws, meta).shape))
    break
# (4, 1, 138, 138) (4, 3, 128, 128)
```

## Load batches

`RawLoader` yields batches of one camera group at a time. It decodes the next batches while the current one renders,
moves them to the device and returns them in the form a pipeline takes.

```python
from modisp.data import RawLoader

loader = RawLoader(dataset, batch_size=4, devices="cpu", num_workers=0)
for batch in loader:
    out = pipe(batch.images, batch.metadata)
    print(batch.sample_ids, tuple(batch.images.shape), tuple(out.shape))
# ['im1.dng'] (1, 1, 1536, 2048) (1, 3, 1512, 2016)
# ['photo.dng'] (1, 3, 3024, 4032) (1, 3, 3024, 4032)
# ['im2.dng'] (1, 1, 3024, 4032) (1, 3, 3008, 4016)
```

A batch has `images` (float32 raw, `(N, C, H, W)`), `metadata` (a `Metadata`), `sample_ids`, `indices` and a
`padding_info`. The three files here come from different cameras, so each is a batch of its own.

- `shuffle=True` shuffles the samples within each group. The order depends on `seed` (0 by default) and is the same
  every time you iterate the loader. For a new order each epoch, build the loader again with another seed, for example
  `RawLoader(..., shuffle=True, seed=epoch)`.
- `group_order` sets the order of the groups. `"size_desc"` (the default) goes from the group with the most images
  to the one with the fewest, ties in camera-key order. `"key"` orders by camera and shape, and is the default when
  `optimize_processing=False`. `"shuffle"` randomizes the order with `seed`.

A batch that fails to load is skipped with a `ModispWarning`, and its message is added to `loader.errors`.
`RawLoader(..., on_error="raise")` raises a `RuntimeError` at the first failed batch instead. `loader.map` follows the
same rule for a batch whose `fn` or forward raises. `pipeline(batch.images, batch.metadata, crop=...)` works on a
batch from the loader.

`num_workers` is the number of processes that decode and encode the files. By default the loader plans the number
from the host and starts the workers with the `spawn` method, so a script that iterates it needs the usual
`if __name__ == "__main__":` guard. `num_workers=0` runs everything in the calling process, which is the setting for
debugging. `decode_workers` is the one thread setting: the threads that decode the stored blocks (TIFF tiles) of one file.

`loader.map(fn, num_streams=...)` runs `fn(batch, pipeline, device)` over all batches with several forwards in
flight. It needs a `pipeline_factory` that builds one pipeline per device. It returns the results in completion
order unless `ordered=True`:

```python
loader = RawLoader(dataset, batch_size=4, devices="cpu", num_workers=0,
                   pipeline_factory=lambda device: modisp.StandardPipeline())
sizes = loader.map(lambda batch, pipeline, device: tuple(pipeline(batch.images, batch.metadata).shape))
print(sizes)
# [(1, 3, 1512, 2016), (1, 3, 3024, 4032), (1, 3, 3008, 4016)]
```

## Sample patches

`PatchDataset` turns every image of a base dataset into fixed-size patches. A patch is a crop of the rendered image,
so it equals the same crop of the full render for every EXIF orientation, including the ones that swap height and
width. The patch size is the size of the output patch.

A sample reads only the raw window of its patch, with the margin the pipeline needs. It carries the plan that places
the window in the image (the same plan `tile_dng` makes), so `pipe(raw, meta)` renders the patch. All patches have
the same shape, so batches are large and shapes stay stable.

```python
from modisp.data import PatchDataset

patches = PatchDataset(dataset, 128, patches_per_image=4, seed=0)
print(len(patches), patches.samples[0].identifier())
# 12 im1.dng#p0

raw, meta = patches[0]
print(raw.shape, pipe(raw, meta).shape)
# torch.Size([1, 138, 138]) torch.Size([1, 3, 128, 128])

loader = RawLoader(patches, batch_size=4, devices="cpu", num_workers=0, shuffle=True)
for batch in loader:
    out = pipe(batch.images, batch.metadata)
    print(tuple(batch.images.shape), tuple(out.shape))
    break
# (4, 1, 138, 138) (4, 3, 128, 128)
```

The raw window is larger than the output patch by the margin of the stages that read neighboring pixels.

- `strategy="random"` (the default) picks a position for each patch. `strategy="grid"` lays patches out in rows from
  the top left corner of the rendered output. The patches are distinct, and a `ValueError` says how many fit if
  `patches_per_image` is larger.
- `pipeline=` is the pipeline that will render the items. It defaults to `StandardPipeline`, so pass your own when
  it differs: the raw window, the output size and the grid are planned with it, and a stage with a larger receptive
  field gets a larger window.
- A patch size is an integer or a `(height, width)` pair.
- `cache_bytes` is the size of the per-worker cache of decoded images, 8 GiB by default. Patches of one image are
  batched together, so the file is decoded once. `cache_bytes=0` turns the cache off, and each patch then decodes
  only the stored blocks under its window.

## Render a directory

`render_many` renders every DNG under a directory, or a list of paths. It starts one or more worker processes per
device and returns a `RenderReport`.

```python
from modisp.data import render_many

if __name__ == "__main__":
    report = render_many(["im1.dng", "im2.dng"], out_dir="rendered", format="jpg", devices="cpu", num_workers=1)
    # writes rendered/im1.jpg and rendered/im2.jpg
    print(report)
    # 2/2 images in 2.0s (0.98 img/s) on 1 workers x 1 device(s); startup 1.7s, compile 0.7s
    print(report.n_ok, report.n_failed, report.devices)
    # 2 0 ('cpu',)
```

The guard is required. Workers start with `spawn` and import the main script again, so code outside the guard runs
in every worker. Each file is written to `out_dir` under its own name. The output format limits the
throughput: PNG compression can take longer than the render, and JPEG and TIFF are much faster.

The same render runs from a shell:

```bash
python -m modisp.data /data/raws -o /data/rendered --format jpg
```

The arguments of `render_many` are `out_dir`, `format`, `pipeline`, `on_batch`, `devices`, `num_workers`,
`batch_size` (raise it only for a set of one resolution), `compile` and `limit` (the first `n` files).

- `output_space`, `mode` and `demosaic` go to the standard pipeline, for example `output_space="p3"` or
  `demosaic="bilinear"`.
- Other keyword arguments are those of the renderer behind it (`modules`, a list of stage names instead of the
  standard 17, `writer_threads` and `verbose`, among others).
- The shell command has `--devices`, `--num-workers`, `--batch-size`, `--limit` and `--compile`.
- `compile=True` traces every shape each worker will see before it starts. That takes minutes and pays off on large
  sets or on a single camera.

## Handle the output yourself

With no `out_dir`, the renderer discards the output. To keep it in another form, pass `on_batch`. It is a function
called in the worker, once per batch, with the batch and the output tensor, so the images need not travel back to
the parent process.

```python
# sink.py
import torch

def save(batch, output):
    for i, sample_id in enumerate(batch.sample_ids):
        torch.save(output[i].cpu(), f"features/{sample_id.replace('.dng', '')}.pt")
```

```python
import os
from modisp.data import render_many

if __name__ == "__main__":
    os.makedirs("features", exist_ok=True)
    report = render_many(["im1.dng", "im2.dng"], on_batch="sink:save", devices="cpu", num_workers=1, verbose=False)
    print(report.n_ok, sorted(os.listdir("features")))
    # 2 ['im1.pt', 'im2.pt']
```

`on_batch` is the string `"module:function"`, or the function itself if it is defined at the top level of an
importable module (`on_batch=sink.save` after `import sink`). The workers start with `spawn` and import it by name,
so a lambda or a function defined inside another function raises a `ValueError`.

`pipeline=` works the same way. `factory(device)` returns the `Pipeline` a worker renders with, for example one with
an optional stage inserted.
