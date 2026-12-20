"""Combine five-qubit random-circuit ensembles with the 18 direct Tsim tests."""
import csv
import io
import json
from collections import Counter, defaultdict
from math import exp, sqrt
from statistics import fmean, stdev

from tsim_data import aggregate
from output import DATA


def rows(m, k):
    return list(csv.DictReader(io.StringIO(m[k].decode("utf-8-sig"))))


def read_report(name):
    root = DATA / "circuits" / name
    return {
        k: (root / k).read_bytes()
        for k in [
            "plan.json",
            "status.json",
            "counts.csv",
            "contrasts.csv",
            "resources.csv",
        ]
    }


a = read_report("p03_d57")
new = read_report("remaining")

parent = json.loads(a["plan.json"])


def valid(j):
    return j["study"] == "random" and j["w"] == 5


source = {
    j["id"]: j
    for block in (a, new)
    for j in json.loads(block["plan.json"])["jobs"]
    if valid(j)
}
seen = set()
G = defaultdict(dict)
n = Counter()
X = defaultdict(dict)
C = {}
for data, total in [(a, 1428), (new, 2502)]:
    st = json.loads(data["status.json"])
    assert st["done"] == st["total"] == total and not st["failed"] and not st["held"]
    plan = json.loads(data["plan.json"])
    assert all(plan[k] == parent[k] for k in ["master", "unit", "reps", "circuit_key"])
    jobs = {j["key"]: j for j in plan["jobs"] if valid(j)}
    for j in plan["jobs"]:
        if not valid(j):
            continue
        assert source[j["id"]] == j and j["id"] not in seen
        seen.add(j["id"])
        for u, v in j["shots"].items():
            n[j["key"], u] += v
    for r in rows(data, "resources.csv"):
        k, u = r["key"], r["arm"]
        if k not in jobs:
            continue
        assert (k, u) not in C and int(r["n"]) == n[k, u]
        assert float(r["observed"]) + 1.96 * float(r["se"]) <= float(
            r["budget"]
        ) + 1e-6 and int(r["peak"]) <= int(r["cap"])
        C[k, u] = [
            float(r["observed"]) / float(r["budget"]) * 100,
            100 * int(r["peak"]) / int(r["cap"]),
        ]
    for r in rows(data, "counts.csv"):
        k, u = r["key"], r["arm"]
        if k not in jobs:
            continue
        j = jobs[k]
        g = (
            j["mode"],
            j["rate"],
            j["d"],
            j["L"],
        )
        assert int(r["n"]) == n[k, u] and (k, u) not in X[g]
        X[g][k, u] = int(r["failures"])
        if u == "union" and j["rank"] == 1:
            X[g][k, "single"] = X[g][k, u]
    for r in rows(data, "contrasts.csv"):
        if r["study"] != "random" or r["width"] != "5":
            continue
        u, v = r["arm"], r["reference"]
        if "single" in (u, v) and (u, v) != ("union", "single"):
            continue
        g = (
            r["mode"],
            int(r["p_per_mille"]),
            int(r["d"]),
            int(r["layers"]),
        )
        u0 = "C" if u == "union" else u
        assert u0 + v not in G[g]
        keys = sorted(k for k, x in X[g] if x == "A")
        assert len(keys) == int(r["circuits"]) == 40
        y, z = [
            [
                X[g][k, t]
                / n[k, "union" if t == "single" and jobs[k]["rank"] == 1 else t]
                for k in keys
            ]
            for t in (u, v)
        ]
        m, b = fmean(y), fmean(z)
        width = 2.02269092003676 * stdev([x / m - w / b for x, w in zip(y, z)]) / sqrt(40)
        for f, i in [("reduction_pct", 0), ("lo95", width), ("hi95", -width)]:
            assert abs(float(r[f]) - 100 * (1 - m / b * exp(i))) < 1e-6
        flags = Counter("w" if x < w else "l" if x > w else "t" for x, w in zip(y, z))
        G[g][u0 + v] = [float(r[f]) for f in ("reduction_pct", "lo95", "hi95")] + [
            flags["w"],
            flags["t"],
            flags["l"],
            m,
            b,
        ]

# The legacy campaign reports supply only the random Clifford circuits.
# Every supplied-state statistic below is computed from Tsim job records.
fixed = aggregate()
for (k, arm), r in fixed.items():
    study, _, _, _, ds, rate, _ = k.split("_")
    g = (study, int(rate[1:]), int(ds[1:]), 0)
    assert (k, arm) not in C
    X[g][k, arm] = r["fail"]
    n[k, arm] = r["n"]
    C[k, arm] = [100 * r["mean"] / r["budget"], 100 * r["peak"] / r["cap"]]
    if arm != "A":
        continue
    for u, v in ("BA", "CA", "CB"):
        left, right = fixed[k, u], fixed[k, v]
        fa, na = left["fail"], left["n"]
        fb, nb = right["fail"], right["n"]
        m, b = fa / na, fb / nb
        width = 1.959964 * sqrt(1 / fa - 1 / na + 1 / fb - 1 / nb)
        interval = [100 * (1 - m / b * exp(t)) for t in (0, width, -width)]
        G[g][u + v] = interval + [int(m < b), int(m == b), int(m > b), m, b]

assert (
    seen == set(source)
    and len(C) == len(n)
    and len(G) == 90
    and all(
        set(d)
        == ({"BA", "CA", "CB", "Csingle"} if g[0] == "joint" else {"BA", "CA", "CB"})
        for g, d in G.items()
    )
)
