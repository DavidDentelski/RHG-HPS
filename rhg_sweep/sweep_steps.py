"""Incremental sessions for the original RHG_Sweep project.

Place this file next to README.md. Run these commands from the project root
with the validated Python environment active. No change to rhg_sweep is needed.

  python sweep_steps.py --minutes 15 --workers 4
  python sweep_steps.py --minutes 15 --workers 4
  python sweep_steps.py --report

The default folder runs/steps is a new study with a fresh random seed.
For exploratory continuation from the six-million-draw pilot, instead use

  python sweep_steps.py --out runs/extended --from-run evidence/pilot --report
  python sweep_steps.py --out runs/extended --minutes 15 --workers 4
  python sweep_steps.py --out runs/extended --minutes 15 --rates .003 .004
  python sweep_steps.py --out runs/extended --to-shots 200000 --workers 4

The first line copies the checkpoint statistics once and takes no new shots.
You can repeat it safely. Keep the entire chosen output folder. Use this
script for that folder, not the original fixed-target resume command.

--minutes stops submission. Current batches finish before the session returns.
Ctrl+C once does the same. Tables and plots refresh after each session.
After a hard stop, use --report or run again.
--to-shots sets a cumulative target per arm of every selected point. It may
grow between sessions. Rates, layers and distances only filter new work.
The step size defaults to 25,000 accepted draws of one arm per batch.
A smaller --batch-size on a new study can reduce time overruns.

progress.csv covers the full grid. arms.csv uses every saved draw. Comparisons
and figures use only matched batch indices, so both arms have equal exposure
at each point. Among equally sampled points, missing partners are scheduled first. Each shared X/Z draw is
counted once. All rates in CSV files are fractions. Intervals are pointwise
fixed-sample estimates. Treat interim checks as exploratory. For formal fixed-N
results use a prespecified target and independent production data.
"""

import argparse
import json
import math
import secrets
import signal
import sys
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from rhg_sweep import jobs, report
from rhg_sweep.sample import RULES

RATES = (0.001, 0.002, 0.003, 0.004, 0.005)
GRID = list(product((4, 8), (5, 7, 9), reversed(RATES)))
ARMS = ("ps", "std")
FIELDS = ("x", "z", "both", "preps", "preps2")


@contextmanager
def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "writer.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise ValueError(f"Cannot lock {out}. Use a single coordinator per directory.") from e
        yield


def make_job(cfg, cell, arm, index):
    """Use the same stream and filename as the validated fixed-target runner."""
    t, d, p = cell
    n = cfg["batch_size"]
    seed = int(jobs.digest([cfg["seed"], t, d, arm, p.hex(), n, index])[:32], 16)
    return {
        "key": f"T{t}-d{d}-{arm}-p{p!r}-b{index:07d}",
        "T": t,
        "d": d,
        "arm": arm,
        "p": p,
        "batch": index,
        "n": n,
        "seed": seed,
    }

