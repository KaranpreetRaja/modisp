"""Render crops of DNG files and save them as PNG.

    python examples/render_crops.py out_dir photo.dng [other.dng ...]

For the first file it renders four crops of 256 x 256 pixels and saves each one. Then it renders the same crop
of every file and saves those too. Crop(top, left, height, width) is a rectangle of the rendered image, and
only the part of the raw image that the crop needs is processed.
"""
import sys
from pathlib import Path

import modisp


def main(out_dir, files):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # several crops of one DNG
    first = Path(files[0])
    spots = [(0, 0), (0, 500), (500, 0), (500, 500)]
    crops = [modisp.Crop(top, left, 256, 256) for top, left in spots]
    for (top, left), out in zip(spots, modisp(first, crop=crops)):
        modisp.save(out, out_dir / f"{first.stem}_{top}_{left}.png")

    # the same crop of several DNGs
    crop = modisp.Crop(100, 100, 256, 256)
    for path, out in zip(files, modisp(list(files), crop=crop)):
        modisp.save(out, out_dir / f"{Path(path).stem}_crop.png")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
