"""Check the additional Zenodo records against a checkout, using only the standard library."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, sqrt
from pathlib import Path


def digest(x):
    return sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads(file.read_bytes())


def phase(root, archive):
    key = "S_d9_p3_T5"
    pub = [r for r in table(root / "data/gate_measurements.csv") if r["cell"] == key]
    plan = read(root / f"experiments/clifford/plans/{key}.json")
    products = [r["name"] for r in plan["validation"][0]]
    checks = read(root / "tests/replay/clifford.json")
    hist = read(root / f"data/{key}_histogram.json")
    counts = {arm: [0] * 8 for arm in hist}
    charges = Counter()
    seen = set()
    with gzip.open(archive / f"{key}.jsonl.gz") as f:
        for line in f:
            row = json.loads(line)
            assert row.pop("checksum") == digest(row)
            arm, i = row["arm"], row["i"]
            assert row["cell"] == key and row["phase"] == "confirm"
            assert (arm, i) not in seen and 0 <= i < 7096
            seen.add((arm, i))
            assert row["n"] == sum(row["hist"]) == 25000
            charges[arm] += row["q"]
            counts[arm] = [x + y for x, y in zip(counts[arm], row["hist"], strict=True)]
            if i == 0:
                del row["study"]
                assert row == checks[key + "/" + arm]
    assert len(seen) == 14192 and counts == hist
    for arm, h in hist.items():
        prefix = "ps" if arm == "ps" else "std"
        for row in pub:
            assert sum(h) == int(row[prefix + "_draws"])
            if row["test"] == "generators":
                assert sum(n for i, n in enumerate(h) if i & 3) == int(
                    row[prefix + "_affected"]
                )
            else:
                bit = 1 << products.index(row["test"])
                assert sum(n for i, n in enumerate(h) if i & bit) == int(
                    row[prefix + "_flips"]
                )
        cost = float(pub[0]["mean_preps" if arm == "ps" else "budget"])
        assert abs(charges[arm] / sum(h) - cost) < 1e-10
    print(len(seen), "S checkpoints, both joint histograms and mean costs match")


def seed(master, name, rate, tag):
    return int(sha256(str((master, name, rate, tag)).encode()).hexdigest()[:15], 16)


def circuits(root, archive):
    folder = root / "data/circuits/p03_d57"
    plan = read(folder / "plan.json")
    signature = (
        (root / "experiments/circuits/p03_d57/signature.txt").read_text().strip()
    )
    checks = read(root / "tests/replay/p03_d57.json")
    jobs = {
        j["id"]: j
        for j in plan["jobs"]
        if j["study"] in ("inject", "teleport")
        or (j["study"] == "random" and j["w"] == 5)
    }
    stamps = {
        i: digest([signature, s, plan["circuit_key"], plan["master"], plan["unit"]])
        for i, s in jobs.items()
    }
    counts = {(r["key"], r["arm"]): r for r in table(folder / "counts.csv")}
    costs = {(r["key"], r["arm"]): r for r in table(folder / "resources.csv")}
    totals = defaultdict(Counter)
    seen = set()
    verified = 0
    with gzip.open(archive / "p03_d57.jsonl.gz") as f:
        for line in f:
            job, file, row = json.loads(line)
            s = jobs[job]
            arm, index = file.removesuffix(".json").rsplit("_", 1)
            k = s["key"], arm
            b = int(index)
            assert s["lo"][arm] <= b < s["hi"][arm]
            assert row.pop("hash") == digest(row)
            assert row.pop("stamp") == stamps[job]
            name = (
                s["study"]
                if s["study"] != "random"
                else f"rand_w{s['w']}_L{s['L']:02}_{s['index']:03}"
            )
            stream = seed(plan["master"], name, s["rate"], (*k, b))
            assert row["seed"] == stream and stream not in seen
            seen.add(stream)
            if job in checks and b == s["lo"][arm]:
                assert row == checks[job][arm]
                verified += 1
            assert row["n"] == plan["unit"] == sum(row["failure_masks"])
            if s["mode"] == "transfer":
                assert row["ideal_seed"] == seed(stream, name, s["rate"], "ideal")
                failures = row["fail"]
            else:
                if s["mode"] == "joint":
                    assert sum(row["outputs"]) == row["n"]
                else:
                    assert len(row["failure_masks"]) == 2
                failures = row["n"] - row["failure_masks"][0]
            totals[k].update(
                n=row["n"], paid=row["paid"], paid2=row["paid2"], fail=failures
            )
    assert len(seen) * plan["unit"] == sum(
        sum(s["shots"].values()) for s in jobs.values()
    )
    assert verified == 68 and len(totals) == 2150
    for k, r in totals.items():
        n, q, q2 = r["n"], r["paid"], r["paid2"]
        assert n == int(counts[k]["n"]) == int(costs[k]["n"])
        assert r["fail"] == int(counts[k]["failures"])
        assert abs(q / n - float(costs[k]["observed"])) < 1e-9
        se = sqrt(max(0, n * q2 - q * q) / (n * n * (n - 1)))
        assert isclose(se, float(costs[k]["se"]), abs_tol=1e-12)
    print(
        len(seen),
        "algorithm checkpoints, all seeds and",
        len(totals),
        "count and cost rows match",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Unpacked RHG_recovered_batches folder"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    phase(root, args.archive)
    circuits(root, args.archive)
