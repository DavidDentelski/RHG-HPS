"""Registered settings for the joint-readout pilot. All decisions before sampling."""

import os, sys, traceback, time, concurrent.futures as cf

try:
    import resource
except ImportError:
    resource = None
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
from outputs import make, histogram, pack
import numpy as np
from common import save, meta, seedof
from model import Model
from checks import wirecheck
from layout import reference
from paired import joint
from policy import prepare, aware, verify
from budget import descendants
from norm import score
from pathlib import Path
import json


def sim(m, name, plan, n, master, rate):
    j = m.job
    ref = name == "A"
    seed = seedof(master, j, rate, name)
    noiseless = m.readout.without_noise()
    sm = (m.readout if ref else noiseless).compile_detector_sampler(seed=seed)
    rng = np.random.default_rng(seedof(master, j, rate, name + "-fault"))
    outputs = np.zeros(2**j.n, np.int64)
    failures = np.zeros(2 ** len(j.H), np.int64)
    total = total2 = 0
    for first in range(0, n, 4000):
        size = min(n - first, 4000)
        det, obs = sm.sample(shots=size, separate_observables=True)
        if ref:
            p = [np.ascontiguousarray(det[:, idx]) for idx in m.det_idx]
            pay = np.full(size, len(m.Q), np.int64)
        else:
            assert not det.any() and not obs[:, j.n :].any()
            W, Q = joint(m, [plan], size, rng)
            w = W[0]
            pay = Q[0]
            if first == 0:
                for idx in plan["active"]:
                    for u in descendants(m.nodes[idx]):
                        cut = plan["cuts"][u.i]
                        assert score(u, w, cut).max() <= cut[0]
            x = np.unpackbits(w.view(np.uint8), axis=1, bitorder="little")
            p = [np.ascontiguousarray(x[:, ids[:-1]]) for ids in m.ids]
            obs ^= x[:, m.bitids + [ids[-1] for ids in m.ids]].astype(bool)
        assert np.array_equal((obs[:, : j.n] @ j.H.T) % 2, obs[:, j.n :])
        pred = np.column_stack(
            [
                dec.decode_batch(a, enable_correlations=True)[:, 0]
                for dec, a in zip(m.dec, p)
            ]
        )
        h, f = histogram(j, obs[:, : j.n], pred)
        assert np.array_equal(
            f, np.bincount(pack(obs[:, j.n :] ^ pred), minlength=len(f))
        )
        outputs += h
        failures += f
        total += int(pay.sum())
        total2 += int(pay @ pay)
    se = (max(0, n * total2 - total**2) / (n * n * (n - 1))) ** 0.5
    expected = len(m.Q) if ref else sum(plan["segment_cost"])
    assert abs(total / n - expected) < 7 * se + 1e-7
    return dict(
        n=n,
        seed=seed,
        outputs=outputs.tolist(),
        failure_masks=failures.tolist(),
        paid=total,
        paid2=total2,
        expected=expected,
        se=se,
        peak=plan["peak"],
    )
