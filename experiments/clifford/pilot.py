"""Seeded, resumable Clifford resource pilots, Python 3.12."""

import os

for name in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[name] = "1"
import hashlib
import json

import numpy as np

from budget import descendants
from model import Model as Model
from sample import build, fill, weight

GATES = ["H", "Y", "S", "CX", "SS"]
BATCH = 25000


def sha(m):
    return [hashlib.sha256(str(c).encode()).hexdigest() for c in m.circs]


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def simulate(m, plan, batch, seed, n=BATCH, domain=None):
    g, d, p = plan["g"], plan["d"], plan["p"]
    key = [seed, GATES.index(g), d, p, int(m.mono), batch]
    if domain is not None:
        key = [0x52484743, 1, plan["T"], domain] + key
    rng = np.random.default_rng(key)
    W = np.zeros((n, m.nw), np.uint64)
    if m.mono:
        Q = np.full(n, len(m.Q), dtype=np.int64)
        fill(rng, m.root, W, m.p)
    else:
        roots = [m.nodes[i] for i in plan["ids"]]
        inside = set(v for u in roots for v in descendants(u))
        Q = np.zeros(n, dtype=np.int64)
        for u in roots:
            v, q = build(m, u, n, rng, plan["cuts"])
            Q += q
            W ^= v
        for u in m.nodes:
            if u not in inside:
                assert u.children
                fill(rng, u, W, m.p)
    fill(rng, m.tail, W, m.p)
    if batch == 0 and not m.mono:
        for v in inside:
            if v.known:
                assert max(weight(v, W)) <= plan["cuts"][v.i][0]
    F = m.decode(W)
    mask = F @ (1 << np.arange(F.shape[1]))
    return dict(
        seed=seed,
        n=n,
        b=batch,
        q=int(Q.sum()),
        q2=int(Q @ Q),
        hist=np.bincount(mask, minlength=1 << F.shape[1]).tolist(),
        digest=hashlib.sha256(W.tobytes() + Q.tobytes()).hexdigest(),
    )
