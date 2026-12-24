"""Render every DNG in a folder and save the output of the stages you choose.

    python examples/save_intermediate_stages.py path/to/dngs out_dir demosaic camera_to_xyz tone_map

Each image gets one PNG per stage, named <file>_<stage>.png. The values are clipped to [0, 1] for the PNG, so
stages that hold values outside that range (camera RGB, XYZ) lose their overshoot. Save with torch.save to keep it.
"""
import sys
from pathlib import Path

import modisp


def to_png(x, path):
    img = x[0]                                              # (C, H, W)
    if img.shape[0] == 1:
        img = img.expand(3, -1, -1)                         # raw planes are shown in grey
    modisp.save(img, path)


def main(folder, out_dir, stages):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = modisp.StandardPipeline()
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".dng"):
        tr = pipe.trace(path, stages=stages)                # keeps only the named stages
        for name in stages:
            to_png(tr[name].detach(), out_dir / f"{path.stem}_{name}.png")
        to_png(tr.output.detach(), out_dir / f"{path.stem}_final.png")
        print(path.name, "->", ", ".join(stages))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
