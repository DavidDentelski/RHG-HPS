"""Frozen plan registry and deterministic 25k checkpoints for the Clifford study."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from pilot import Model, sha, simulate

ROOT = Path(__file__).resolve().parent
BLOCK = 25000
SLICE = 5000
ARMS = {"ps": 1, "standard": 2, "fixed": 3}
PHASES = {"scout": 100, "confirm": 200}


def canonical(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def demand(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(maxsize=1)
def catalog():
    paths = sorted((ROOT / "plans").glob("*.json"))
    plans = {p.stem: read(p) for p in paths}
    demand(
        set(plans)
        == {
            f"{g}_d{d}_p{p}_T{T}"
            for g in ("H", "S", "CX")
            for d in (5, 7, 9)
            for p in (3, 4, 5)
            for T in (5, 9)
        },
        "Incomplete frozen grid",
    )
    for k, x in plans.items():
        demand(k == "{g}_d{d}_p{p}_T{T}".format(**x), "Cell key mismatch")
        demand(
            x["peak"] <= x["cap"]
            and x["history"][-1]["expected"] <= x["budget"] * 0.993 + 1e-6,
            f"Unexpected cost in {k}",
        )
        if x["T"] == 9:
            demand(x["fixed"]["status"] in ("unique", "same", "infeasible"), k)
    return plans


def effective(p, arm):
    return p | p["fixed"] if arm == "fixed" else p


def domain(phase, arm):
    return PHASES[phase] + ARMS[arm]


@lru_cache(maxsize=1)
def model_for(key, standard):
    p = catalog()[key]
    m = Model(p["g"], p["d"] + 2 * standard, p["p"] / 1000, standard, False, p["T"])
    demand(
        sha(m) == p["hashes"][int(standard)],
        f"Stim circuit differs from locked plan {key}, {standard}",
    )
    return m


def block(key, arm, phase, i, token, seed):
    p = effective(catalog()[key], arm)
    m = model_for(key, arm == "standard")
    count = BLOCK // SLICE
    rows = [
        simulate(m, p, i * count + j, seed, SLICE, domain(phase, arm))
        for j in range(count)
    ]
    row = dict(
        cell=key,
        arm=arm,
        phase=phase,
        i=i,
        study=token,
        n=BLOCK,
        q=sum(v["q"] for v in rows),
        q2=sum(v["q2"] for v in rows),
        hist=[sum(y) for y in zip(*(r["hist"] for r in rows), strict=True)],
        stream=digest([r["digest"] for r in rows]),
    )
    return row | dict(checksum=digest(row))


def check_row(r, key, arm, phase, i, token):
    p = catalog()[key]
    content = dict(r)
    expected = content.pop("checksum")
    demand(
        digest(content) == expected
        and (r["cell"], r["arm"], r["phase"], r["study"], r["i"], r["n"])
        == (key, arm, phase, token, i, BLOCK),
        f"Checkpoint identity or checksum failed {key} {arm} {i}",
    )
    demand(
        len(r["hist"]) == 2 ** len(p["validation"][0])
        and sum(r["hist"]) == BLOCK
        and all(x >= 0 and type(x) == int for x in r["hist"]),
        "Invalid histogram",
    )
    demand(
        r["q"] ** 2 <= r["q2"] * BLOCK
        and r["q"]
        >= BLOCK * p["T"] * (1 + (p["g"] == "CX")) * (3 * p["d"] * (p["d"] - 1) + 1),
        "Invalid cost moments",
    )
    if arm == "standard":
        demand(
            r["q"] == BLOCK * p["budget"] and r["q2"] == BLOCK * p["budget"] ** 2,
            "Reference changed",
        )
