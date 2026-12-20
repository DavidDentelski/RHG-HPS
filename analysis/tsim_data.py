"""Check the Fig. 9 job plan and reduce the raw Tsim records without a simulator."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "tsim"


def check_seeds(job, row, streams):
    key, arm = job["key"], row["arm"]

    def seed(tag):
        args = (job["salt"], job["study"], job["rate"], (key, tag))
        return int(sha256(str(args).encode()).hexdigest()[:15], 16)

    assert row["master"] == job["salt"]
    assert row["settings_seed"] == seed(("settings", arm))
    faults = [seed(("faults", arm, b)) for b in range(2)] if arm != "A" else None
    assert row["external_pauli_seeds"] == faults
    quantum = [seed(("quantum", arm == "A", b)) for b in range(2)]
    assert row["quantum_seeds"] == quantum
    # B and C use successive draws from the same pair of quantum samplers.
    for value in [row["settings_seed"]] + (faults or []) + (quantum if arm != "C" else []):
        assert value not in streams
        streams.add(value)


def aggregate(folder=DATA):
    if not __debug__:
        raise RuntimeError("Enable Python assertions to validate the Tsim records")
    plan = json.loads((folder / "plan.json").read_bytes())
    jobs = {j["id"]: j for j in plan["tasks"]}
    assert len(jobs) == len(plan["tasks"]) == 410
    assert sum(j.endswith("_local") for j in jobs) == 2
    for name, j in jobs.items():
        assert j["study"] in ("inject", "teleport")
        key = f"{j['study']}_transfer_w2_L00_d{j['d']}_p{j['rate']}_000"
        assert j["key"] == key and name.startswith(key + "_")
        assert j["d"] in (5, 7, 9) and j["rate"] in (3, 4, 5)
        assert set(j["quota"]) == set("ABC")
        if j["d"] == j["rate"] == 5:
            assert name.endswith("_local") and j["salt"] == plan["local_master"]
        else:
            salt = sha256(f"{plan['master']}-{name}".encode()).digest()
            assert j["salt"] == int.from_bytes(salt[:8], "big")

    seen, streams = set(), set()
    sums = defaultdict(Counter)
    spec = {}
    for line in (folder / "batches.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        name, k, a = r["id"], r["key"], r["arm"]
        job = jobs[name]
        assert (name, a) not in seen and k == job["key"]
        seen.add((name, a))
        assert r["tsim"] == "1.1.0" and r["n"] == job["quota"][a] > 0
        check_seeds(job, r, streams)
        assert sum(r["matching"]) == r["n"] <= r["generated"]
        assert sum(r["wrong"]) == r["fail"]
        assert len(r["matching"]) == len(r["wrong"]) == 2
        assert all(0 <= x <= y for x, y in zip(r["wrong"], r["matching"]))
        assert r["paid"] ** 2 <= r["paid2"] * r["n"]
        assert r["paid"] / r["n"] == r["mean"] and r["peak"] <= r["cap"]
        properties = {f: r[f] for f in ("expected", "peak", "budget", "cap", "branch_hashes")}
        assert properties == spec.setdefault((k, a), properties)
        sums[k, a].update({f: r[f] for f in ("n", "fail", "paid", "paid2", "generated")})

    assert len(seen) == 1230 and len(streams) == 4510 and len(sums) == 54
    assert sum(r["n"] for r in sums.values()) == 311562240
    result = {}
    for (k, a), totals in sums.items():
        r = dict(totals, **spec[k, a])
        n, q = r["n"], r["paid"]
        r["mean"] = q / n
        r["se"] = sqrt((n * r["paid2"] - q * q) / (n * n * (n - 1)))
        assert 0 < r["fail"] < n
        assert r["mean"] + 1.96 * r["se"] <= r["budget"]
        assert (r["budget"], r["cap"]) == (spec[k, "A"]["budget"], spec[k, "A"]["cap"])
        if a == "A":
            assert r["mean"] == r["budget"] and r["se"] == 0 and r["peak"] == r["cap"]
        else:
            assert r["branch_hashes"] == spec[k, "B"]["branch_hashes"]
        result[k, a] = r
    return result


if __name__ == "__main__":
    rows = aggregate()
    print("410 jobs, 4,510 streams,", len(rows), "arms,", sum(r["n"] for r in rows.values()), "draws")
