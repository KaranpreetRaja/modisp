<div align="center">

# MOD-ISP: A Modular, Open, and Differentiable Image Signal Processor

**Karanpreet Raja<sup>1,*</sup> &nbsp;&middot;&nbsp; SaiKiran Tedla<sup>2,*</sup> &nbsp;&middot;&nbsp; Michael S. Brown<sup>1</sup>**

<sup>1</sup>York University &nbsp;&nbsp; <sup>2</sup>University of Toronto &nbsp;&nbsp; <sup>*</sup>Equal contribution

arXiv 2026

<p>
<img src="https://img.shields.io/badge/Paper-arXiv%20(coming%20soon)-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper: arXiv, coming soon">
<a href="https://modisp.github.io/"><img src="https://img.shields.io/badge/Project%20Page-modisp.github.io-1f6feb?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
<a href="https://github.com/KaranpreetRaja/modisp/tree/main/docs"><img src="https://img.shields.io/badge/Docs-read%20the%20docs-2da44e?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation"></a>
<img src="https://img.shields.io/badge/Release-v0.1.1-6e40c9?style=for-the-badge&logo=github&logoColor=white" alt="Latest release v0.1.1">
<img src="https://img.shields.io/badge/License-MIT-444d56?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT license">
</p>

<img src="https://raw.githubusercontent.com/KaranpreetRaja/modisp/main/assets/teaser.png" alt="MOD-ISP teaser figure" width="100%">

</div>

MOD-ISP is a modular, differentiable camera ISP in PyTorch. It renders raw DNG files with the 17 stages of the DNG specification, and every stage can be inspected, edited, replaced or trained.

**Contents:** [Installation](#installation) | [Quickstart](#quickstart) | [Examples](#examples) | [Stages](#stages) | [Reproducing the paper](#reproducing-the-paper) | [Documentation](#documentation) | [License](#license) | [Citation](#citation)

## Installation

### pip (Recommended)

```bash
pip install modisp
```

### From source

```bash
git clone https://github.com/KaranpreetRaja/modisp.git
cd modisp
python -m venv .venv && source .venv/bin/activate     # optional
pip install .                                         # or: pip install -e .  (editable)
python -c "import modisp; print(modisp.__version__)"  # check
```

MOD-ISP needs Python 3.10+ and PyTorch 2.4+, and runs on CPU, CUDA and Apple MPS. For CUDA, install PyTorch from [pytorch.org](https://pytorch.org) first.

## Quickstart

### Render a DNG

```python
import modisp

out = modisp("photo.dng")                  # (1, 3, H, W), float32 in [0, 1]
modisp.save(out, "photo.png")              # .png and .jpg write 8 bits, .tif writes 16 bits
```

### Render several DNGs

```python
images = modisp(["im1.dng", "im2.dng"])    # a list of paths gives a list of images
images[0]                                  # the first image, (3, H, W)
```

### Render a crop

```python
part = modisp("photo.dng", crop=modisp.Crop(1000, 1000, 256, 256))    # Crop(top, left, height, width)
```

### Read the raw image and its metadata

```python
raw, meta = modisp.load_raw("photo.dng")
print(raw.shape)                           # (1, 1, H, W), the raw values divided by 65535
print(meta.get("black_level"))             # one field of the metadata
print(list(meta.keys()))                   # the field names
```

### Add your own stage

```python
import torch.nn as nn

class MyToneNet(modisp.Stage):
    required_metadata = []

    def __init__(self, **kw):
        super().__init__(**kw)
        self.net = nn.Sequential(nn.Conv2d(3, 16, 1), nn.ReLU(), nn.Conv2d(16, 3, 1))   # a small per-pixel net

    def forward(self, x, meta):
        return self.net(x)

pipe = modisp.StandardPipeline()
idx = pipe.index("tone_map")               # take out the DNG tone curve, put the net in its place
del pipe.modules["tone_map"]
pipe.insert(idx, MyToneNet())
raw, meta = modisp.load_raw("photo.dng")
srgb = pipe(raw, meta)                     # (1, 3, H, W)
```

[02-pipelines.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/02-pipelines.md) shows how to remove, insert and train stages.

### Look at the output of a stage

```python
srgb, stages = modisp("photo.dng", return_intermediates=True)
demosaiced = stages["demosaic"]            # camera RGB, before color processing
```

`modisp(...)` is the same as `modisp.render(...)`.

## Examples

| Script | What it does |
|---|---|
| [`examples/render_crops.py`](https://github.com/KaranpreetRaja/modisp/blob/main/examples/render_crops.py) | renders several crops of one DNG and a crop of each of several DNGs, and saves them as PNG |
| [`examples/save_intermediate_stages.py`](https://github.com/KaranpreetRaja/modisp/blob/main/examples/save_intermediate_stages.py) | renders a folder of DNGs and saves the stages you choose |

## Stages

`modisp.StandardPipeline().names()` lists the stages in order. The names address stages everywhere.

| # | Stage | Name |
|---|---|---|
| 1 | Pre-linearization operations | `pre_linearization_operations` |
| 2 | Linearization | `linearization` |
| 3 | Post-linearization operations | `post_linearization_operations` |
| 4 | Demosaicing (`ahd` default, `bilinear` = DNG SDK) | `demosaic` |
| 5 | Post-demosaicing operations | `post_demosaic_operations` |
| 6 | Default crop | `default_crop` |
| 7 | White balance and camera to XYZ | `camera_to_xyz` (`white_balance` is an alias) |
| 8 | XYZ to ProPhoto RGB | `xyz_to_prophoto` |
| 9 | Hue-saturation map | `hue_sat_map` |
| 10 | Profile gain table map | `profile_gain_table_map` |
| 11 | Exposure curve | `exposure_curve` |
| 12 | Profile LUT | `profile_lut` |
| 13 | Tone mapping | `tone_map` |
| 14 | RGB tables | `rgb_tables` |
| 15 | Color space transform | `color_space_transform` |
| 16 | Gamma correction | `gamma_correction` |
| 17 | Orientation correction | `orientation_flip` |

## Reproducing the paper

Use your own path in place of `photo.dng`:

```python
srgb = modisp("photo.dng", demosaic="bilinear", mode="exact_hard", spec="1.7.1")
```

## Documentation

[docs/README.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/README.md) says which page to read for which task, and defines the terms used on every page.

| Page | Covers |
|---|---|
| [01-rendering.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/01-rendering.md) | files, lists, crops, tiles, stage outputs, output color spaces |
| [02-pipelines.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/02-pipelines.md) | edit a pipeline, use a network or a custom stage, set metadata |
| [03-optional-stages.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/03-optional-stages.md) | the optional stages: denoising, blur, sharpening, color and tone edits |
| [04-metadata.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/04-metadata.md) | read and edit metadata, batches, opcode lists, the field reference |
| [05-gradients.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/05-gradients.md) | gradients, fitting metadata, training a stage, rendering modes |
| [06-datasets.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/06-datasets.md) | datasets, loaders, training patches, rendering a directory |
| [07-runtime.md](https://github.com/KaranpreetRaja/modisp/blob/main/docs/07-runtime.md) | devices, speed, warnings and errors |

## License

MIT. Third-party licenses are listed in [NOTICE](https://github.com/KaranpreetRaja/modisp/blob/main/NOTICE).

## Citation

Coming Soon!
