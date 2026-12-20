"""One production batch per arm for the first circuit of every reported setting."""

import json
import os
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def selected(plan):
    return sorted(
        [
            s
            for s in plan["jobs"]
            if (
                s["study"] in ("inject", "teleport")
                or (s["study"] == "random" and s["w"] == 5)
            )
            and s["index"] == 0
            and s["id"].endswith("_0000")
        ],
        key=lambda s: (s["d"], s["L"], s["rate"], s["key"]),
    )


def replay(s):
    start = time.monotonic()
    one = dict(s, hi={k: v + int(s["hi"][k] > v) for k, v in s["lo"].items()})
    one["shots"] = {k: (one["hi"][k] - v) * plan["unit"] for k, v in one["lo"].items()}
    worker.run(
        one,
        plan["circuit_key"],
        plan["master"],
        plan["unit"],
        Path("sampled"),
        signature,
    )
    path = Path("sampled") / s["id"]
    rows = {}
    for arm, n in one["shots"].items():
        if not n:
            continue
        b = one["lo"][arm]
        r = json.loads((path / f"{arm}_{b:06}.json").read_bytes())
        h = r.pop("hash")
        assert h == worker.digest(r)
        del r["stamp"]
        rows[arm] = r
    return (
        s["id"],
        rows,
        int(time.monotonic() - start),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    )


if __name__ == "__main__":
    group, work, lo, hi, count = sys.argv[1:]
    work = Path(work).resolve()
    os.chdir(work)
    sys.path.insert(0, str(work))
    if group == "remaining":
        os.environ["RHG_VERIFIED_TABLES"] = str(work)
    import worker

    plan = json.loads((ROOT / "data/circuits" / group / "plan.json").read_bytes())
    signature = Path("signature.txt").read_text().strip()
    specs = selected(plan)
    assert len(specs) == (70 if group == "remaining" else 20)
    fixtures = ROOT / "tests/replay" / (group + ".json")
    expected = json.loads(fixtures.read_bytes())
    assert set(expected) == {s["id"] for s in specs}
    n = 0
    start = time.monotonic()
    with get_context("fork").Pool(int(count), maxtasksperchild=1) as p:
        for k, row, secs, mb in p.imap_unordered(replay, specs[int(lo) : int(hi)]):
            print(int(time.monotonic() - start), k, secs, mb, "MiB", flush=True)
            assert row == expected[k], k
            n += len(row)
    print(group, "matched", n, "arm records")
