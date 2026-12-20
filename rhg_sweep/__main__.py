"""Command-line interface. Run from the checkout with python -m rhg_sweep."""

import argparse
import sys
from pathlib import Path

from .jobs import manifest, read_manifest, run


def cli():
    parser = argparse.ArgumentParser(prog="python -m rhg_sweep")
    subs = parser.add_subparsers(dest="action", required=True)
    for cmd in ["plan", "run", "resume", "report", "validate"]:
        a = subs.add_parser(cmd)
        if cmd != "plan":
            a.add_argument(
                "--out", type=Path, required=cmd != "validate", default=Path("validation")
            )
        if cmd in ("plan", "run"):
            a.add_argument("--layers", nargs="+", type=int, choices=[4, 8], default=[4, 8])
            a.add_argument(
                "--distances",
                nargs="+",
                type=int,
                choices=[5, 7, 9],
                default=[5, 7, 9],
                help="Smaller distances. Standard uses d+2.",
            )
            a.add_argument(
                "--rates",
                nargs="+",
                type=float,
                default=[0.001, 0.002, 0.003, 0.004, 0.005],
                help="Fractions, e.g. .005",
            )
            a.add_argument(
                "--shots",
                type=int,
                required=True,
                help="Accepted paired X/Z shots per arm per point",
            )
            a.add_argument("--batch-size", type=int, default=25000)
            a.add_argument("--seed", type=int, default=731027)
        if cmd in ("run", "resume", "validate"):
            a.add_argument("--workers", type=int, default=2)
        if cmd in ("run", "resume"):
            a.add_argument("--max-batches", type=int, help="Stop after this many new batches.")
            a.add_argument("--no-report", action="store_true")
        if cmd == "validate":
            a.add_argument(
                "--full-d7", action="store_true", help="Replay all 1M historical T8 d=7 PS shots."
            )
            a.add_argument("--traces", action="store_true", help="Export the 12 occupancy traces.")
    a = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep the simulation consistency checks.")
    if sys.byteorder != "little":
        parser.error("The packed measurement format requires a little-endian host.")
    if a.action == "validate":
        from .checks import validate

        validate(a.out, a.workers, a.full_d7, a.traces)
        return
    if a.action in ("run", "plan"):
        cfg = manifest(a)
        cells = len(cfg["layers"]) * len(cfg["distances"]) * len(cfg["rates"])
        print(
            f"{cells} comparisons × 2 arms × {a.shots:,} paired shots = {cells * 2 * a.shots:,} accepted draws, {cells * 2 * ((a.shots + a.batch_size - 1) // a.batch_size):,} batches",
            flush=True,
        )
        if a.action == "plan":
            return
    else:
        cfg = read_manifest(a.out, check=a.action != "report")
    if a.action != "report":
        run(a.out, cfg, a.workers, a.max_batches)
        if a.no_report:
            return
    from .report import report

    report(a.out, cfg)


if __name__ == "__main__":
    try:
        cli()
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
