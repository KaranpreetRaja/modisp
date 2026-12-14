"""Command-line front end for `render_many`; workers and devices are planned from the host.

    python -m modisp.data /data/raws -o /data/png
    python -m modisp.data /data/raws --benchmark --limit 200
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m modisp.data",
        description="Render a directory of raw files with the modisp ISP.")
    p.add_argument("root", help="directory containing raw (.dng) files")
    p.add_argument("-o", "--output-dir", default=None,
                   help="write one image per input here (omit to render and discard, "
                        "which is what you want for a throughput measurement)")
    p.add_argument("--format", default="jpg", help="output format (default: jpg). PNG is much slower to write than jpg or tiff")
    p.add_argument("--devices", default="auto",
                   help="comma-separated, e.g. 'cuda:0,cuda:1' or 'cpu'. "
                        "Default: every visible CUDA device, else mps, else cpu")
    p.add_argument("--num-workers", type=int, default=None,
                   help="forward processes (default: 1 per GPU, or 2/3 of cores on CPU)")
    p.add_argument("--batch-size", type=int, default=1,
                   help="images per forward; raise only for a uniform-resolution corpus")
    p.add_argument("--limit", type=int, default=None, help="render only the first N files")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the pipeline and pre-trace every shape. Tracing "
                        "takes minutes per shape, so it pays off on large "
                        "or single-camera corpora. Keep --batch-size 1 with it")
    p.add_argument("--no-optimize-runtime", dest="optimize_runtime", action="store_false",
                   help="the plain path: whole-image ops, the system allocator, unpinned "
                        "workers, one worker per camera group. Same output, slower on CPU")
    p.add_argument("--writer-threads", type=int, default=4,
                   help="threads per worker for encoding output. PNG compression "
                        "is slow, so this matters when writing files")
    p.add_argument("--ingest-workers", type=int, default=None,
                   help="ingest processes per forward worker (default: auto)")
    p.add_argument("--no-recursive", action="store_true", help="do not descend into subdirectories")
    p.add_argument("--benchmark", action="store_true",
                   help="print the full timing breakdown when done")
    p.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .render import ISPRenderer

    devices = [d.strip() for d in args.devices.split(",") if d.strip()] or "auto"
    try:
        r = ISPRenderer.from_directory(
            args.root, recursive=not args.no_recursive, limit=args.limit,
            output_dir=args.output_dir, output_format=args.format,
            writer_threads=args.writer_threads,
            devices=devices, num_workers=args.num_workers, batch_size=args.batch_size,
            compile=args.compile, optimize_runtime=args.optimize_runtime,
            ingest_workers=args.ingest_workers, verbose=not args.quiet,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    report = r.run()

    if args.benchmark:
        print()
        print(f"  images        : {report.n_ok}/{report.n_images}"
              + (f"  ({report.n_failed} failed)" if report.n_failed else ""))
        print(f"  workers       : {report.workers} on {', '.join(report.devices)}")
        print(f"  startup       : {report.startup_s:7.1f} s  (excluded)")
        if report.compile_s:
            print(f"  compile       : {report.compile_s:7.1f} s  (excluded)")
        print(f"  render        : {report.render_s:7.1f} s")
        print(f"  throughput    : {report.images_per_second:7.2f} img/s")
        print(f"  incl. startup : {report.images_per_second_wall:7.2f} img/s")
    if report.errors and not args.quiet:
        print(f"\n{len(report.errors)} error(s), first few:", file=sys.stderr)
        for e in report.errors[:3]:
            print(f"  {e}", file=sys.stderr)
    return 0 if report.n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
