"""Rebuild paper figures and supplementary data from the frozen release."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "experiments" / "memory")]
from output import BUILD

FIGURES = [
    "resource",
    "checks",
    "depths",
    "usage",
    "gap_comparison",
    "gate_means",
    "gate_products_3",
    "algorithm_random",
    "algorithm_magic",
    "low_noise",
    "assembly",
    "comparison",
    "preparations",
    "gate_products_4",
    "gate_products_5",
    "tailored",
]


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to validate the evidence")
    parser = argparse.ArgumentParser(description=__doc__)
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--all", action="store_true")
    pick.add_argument("--figure", type=int, choices=range(1, 17))
    pick.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    tables = args.all or args.tables
    ids = set(range(1, 17)) if args.all else {args.figure} if args.figure else set()
    BUILD.mkdir(exist_ok=True)
    # Geometry uses STIX. The result panels use a different Matplotlib style.
    if ids & {1, 2, 11}:
        import figures, assembly

        if 1 in ids:
            figures.resource()
        if 2 in ids:
            assembly.checks()
        if 11 in ids:
            assembly.hierarchy()
    import plots, measurements

    if tables or ids & {3, 4, 12, 13}:
        mem = measurements.collect()
        if 3 in ids:
            plots.depths(mem[0])
        if 12 in ids:
            plots.overview(mem[0])
        for i in [4, 13]:
            if i in ids:
                plots.usage(mem[0], FIGURES[i - 1])
    if tables or 5 in ids:
        import gap_data

        gaps = gap_data.inputs()
        if 5 in ids:
            gap_data.plot(*gaps[:2])
    if tables or ids & {6, 7, 14, 15, 16}:
        import gate_plots, tailored_data

        gates = gate_plots.data()
        if 6 in ids:
            gate_plots.averages(gates)
        for i, p in [(7, 3), (14, 4), (15, 5)]:
            if i in ids:
                gate_plots.products(gates, p)
        if 16 in ids:
            tailored_data.calculate(gates, plot=True)
    if ids & {8, 9}:
        import algorithm_plots

        if 8 in ids:
            algorithm_plots.figure(True)
        if 9 in ids:
            algorithm_plots.figure(False)
    if tables or 10 in ids:
        import low_noise

        low = low_noise.collect_low()
        if 10 in ids:
            low_noise.figure(low)
    if tables:
        from make_tables import render

        render(mem, low, gates, gaps)
    for i in sorted(ids):
        print(f"Fig. {i}: build/figures/{FIGURES[i - 1]}.pdf")


if __name__ == "__main__":
    main()
