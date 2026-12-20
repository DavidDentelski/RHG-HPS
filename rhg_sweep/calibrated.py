"""Cost-only count calibration and independent evaluation of accepted RHG draws."""

import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .jobs import digest, environment
from .model import Model
from .sample import RULES, build, fill, partition, weight


FRACTION = 0.993
PROPOSALS = 500_000


def budget(t, d):
    return t * (3 * (d + 2) * (d + 1) + 1)


def seed_for(seed, t, d, p, phase, index):
    return int(digest(["calibrated-v1", seed, t, d, p.hex(), phase, index])[:32], 16)


def supplied_policy(archive, d):
    """Read only the calibrated numbers. Never import code or samples from the ZIP."""
    with ZipFile(archive) as z:
        doc = json.loads(z.read(f"evidence/tight_t4/rule{d}.json"))
        prior = json.loads(z.read("evidence/tight_t4/d5/manifest.json"))["environment"]
    env = environment()
    if any(prior[key] != env[key] for key in ("core", "packages")):
        raise ValueError("The supplied policies use a different simulator or decoder.")
    v = doc["data"]
    frozen = RULES[f"4-{d}"]
    cuts = v["rules"]
    if (digest(v) != doc["hash"] or (v["T"], v["p"], v["d"]) != (4, 0.003, d)
            or v["budget"] != budget(4, d) or len(cuts) != len(frozen)
            or any(tuple(a) > tuple(b) for a, b in zip(cuts, frozen))):
        raise ValueError(f"Invalid supplied policy for d={d}")
    k, f = cuts[-1]
    accepted = sum(v["counts"][:k]) + f * v["counts"][k]
    if abs(v["total_attempt_cost"] / accepted - FRACTION * v["budget"]) > 1e-7:
        raise ValueError("Supplied calibration does not reproduce the target cost.")
    return {"source": Path(archive).name, "rule_hash": doc["hash"], "cuts": cuts,
            "proposals": v["calibration_proposals"], "fit_cost": v["target"]}


@lru_cache(maxsize=1)
def geometry(t, d, p, standard=False):
    return Model(d + 2 if standard else d, t, mono=standard, p=p)


def proposals(task):
    """Open just the last eligible test and retain a histogram for each section."""
    t, d, p, seed, n, prefix = task
    m = geometry(t, d, p)
    rng = np.random.default_rng(seed)
    cuts = list(RULES[f"{t}-{d}"])
    for i in range(prefix + 1):
        cuts[i] = [0, 1.0]
    cuts[-1] = [m.m, 1.0]
    rows = []
    for node in partition(m)[0]:
        w, paid = build(m, node, n, rng, cuts)
        # A singleton can skip the final merge. It is already accepted.
        counts = weight(node, w) if node.stage % 6 == len(cuts) - 1 else np.zeros(n, int)
        rows.append((int(paid.sum()), np.bincount(counts, minlength=m.m + 1)))
    return rows


def fit_cut(rows, target, limit):
    """Retries are local, so sum E[cost]/P(accept) separately over sections."""
    costs = np.array([sum(item[0] for item in section) for section in zip(*rows)])
    hist = np.array([sum(item[1] for item in section) for section in zip(*rows)])
    cumulative = hist.cumsum(axis=1)

    def cost(k, f):
        accepted = cumulative[:, k] - (1 - f) * hist[:, k]
        return float((costs / accepted).sum()) if np.all(accepted > 0) else float("inf")

    # Never randomly discard clean sections to consume spare preparations.
    if cost(0, 1) <= target:
        return [0, 1.0], cost(0, 1)
    last = min(int(limit[0]), hist.shape[1] - 1)
    for k in range(1, last + 1):
        lo, hi = 0.0, float(limit[1]) if k == limit[0] else 1.0
        if cost(k, hi) > target:
            continue
        for _ in range(48):
            mid = (lo + hi) / 2
            if cost(k, mid) > target:
                lo = mid
            else:
                hi = mid
        return [k, hi], cost(k, hi)
    return None


def calibrate(pool, t, d, p, seed):
    """Screen stricter zero-count prefixes without observing logical failures."""
    original = RULES[f"{t}-{d}"]
    target = FRACTION * budget(t, d)

    def attempt(prefix, phase, n, batches):
        tasks = [(t, d, p, seed_for(seed, t, d, p, f"{phase}-{prefix}", i), n, prefix)
                 for i in range(batches)]
        return fit_cut(list(pool.map(proposals, tasks)), target, original[-1])

    # At T=8 the last permitted test is on each y pair, before joins.
    # At T=4 try progressively deeper prefixes, retaining the intervening cuts.
    prefixes = [1]
    for i in range(2, len(original) - 1):
        if attempt(i, "screen", 5_000, 6) is None:
            break
        prefixes.append(i)
    for prefix in reversed(prefixes):
        fitted = attempt(prefix, "fit", 25_000, PROPOSALS // 25_000)
        if fitted is not None:
            cut, cost = fitted
            cuts = list(original)
            for i in range(prefix + 1):
                cuts[i] = [0, 1.0]
            cuts[-1] = cut
            return {"source": "cost-only", "cuts": cuts, "fit_cost": cost,
                    "last_zero": prefix, "proposals": PROPOSALS}
    # The frozen rule can already use more than 99.3% at p=0.005.
    return {"source": "frozen fallback, no affordable tightening", "cuts": original,
            "fit_cost": None, "proposals": PROPOSALS}


def evaluate(task):
    """Draw a fresh accepted sample, then add all irreversible joins and tail noise."""
    t, d, p, seed, n, cuts = task
    m = geometry(t, d, p, cuts is None)
    rng = np.random.default_rng(seed)
    w = np.zeros((n, m.nw), np.uint64)
    paid = np.full(n, len(m.Q) if m.mono else 0, np.int64)
    roots, joins = partition(m)
    for node in roots:
        words, cost = build(m, node, n, rng, cuts)
        w ^= words
        paid += cost
    for node in joins + [m.tail]:
        fill(rng, node, w, p)
    assert np.all(paid >= len(m.Q))
    fails = m.decode(w)
    return dict(n=n, x=int(fails[:, 0].sum()), z=int(fails[:, 1].sum()),
                both=int(fails.all(axis=1).sum()), preps=int(paid.sum()),
                preps2=int(paid @ paid), max_preps=int(paid.max()))
