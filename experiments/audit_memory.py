"""Compare the first checkpoint of each memory stream against archived integer records."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulate import plan, run_arm

FIELDS = ["n", "x", "z", "both", "preps", "preps2", "max_preps"]


def check(row):
    t, d, p, series, arm, start, expected, source = row
    a, sizes, streams = plan(t, d, p, series)
    assert start * 25000 + expected[0] <= sizes[arm]
    rec = run_arm(a, streams, arm, start, expected[0])
    actual = [rec[k] for k in FIELDS]
    return dict(case=row[:6], source=source, expected=expected, actual=actual)


def audit(workers):
    rows = json.loads((ROOT / "tests/replay/memory.json").read_bytes())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        errors = 0
        for i, rec in enumerate(pool.map(check, rows), 1):
            print(json.dumps(rec), flush=True)
            errors += rec["expected"] != rec["actual"]
    print("Memory checkpoints", i, "mismatches", errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    audit(int(sys.argv[1]))
