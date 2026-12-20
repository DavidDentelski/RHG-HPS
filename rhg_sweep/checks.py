"""Independent circuit, sampler, checkpoint-fixture and live-schedule checks."""

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .jobs import environment, reference, save_csv, store
from .model import Model
from .sample import DATA, sample
from .schedule import replay


def dem(m, j):
    # Compare independent fault response expansion against the full Stim models.
    P = m.p
    d = m.circs[j].detector_error_model()
    S = defaultdict(lambda: 1.0)
    for e in d:
        if e.type != "error":
            continue
        ids = [t.val if t.is_relative_detector_id() else m.m for t in e.targets_copy()]
        assert all(t.val < m.m for t in e.targets_copy() if t.is_relative_detector_id())
        S[sum(1 << i for i in ids)] *= 1 - 2 * e.args_copy()[0]
    A = defaultdict(lambda: 1.0)
    for u in m.nodes + [m.tail]:
        for q, t in (
            (u.tab[:, 1:, :].reshape(-1, m.nw), (1 - 16 * P / 15) ** (1 / 8)),
            (u.ph, 1 - 2 * P),
        ):
            for row in q:
                z = int.from_bytes(row.tobytes(), "little")
                v = (z & ((1 << m.m) - 1)) | (((z >> (m.m + j)) & 1) << m.m)
                if v:
                    A[v] *= t
    assert set(A) == set(S), (len(A), len(S))
    err = max(abs(A[k] - S[k]) for k in A)
    assert err < 1e-11
    return err / 2


def sha(x):
    return hashlib.sha256(x).hexdigest()


def one(args):
    (t, d, arm), ref, out, traces = args
    key = f"{t}-{d}-{arm}"
    m = Model(int(ref["distance"]), t, arm == "std", validate=True)
    expected = json.loads((DATA / "circuits.json").read_text())[key]
    assert [sha(str(c).encode()) for c in m.circs] == expected, key
    delta = max(dem(m, j) for j in (0, 1))
    r = replay(m)
    assert (r.peak, len(r.ports)) == (int(ref["peak_live"]), int(ref["held"])), key
    if traces:
        save_csv(out / f"trace-{key}.csv", r.rows)
    fixtures = json.loads((DATA / "batches.json").read_text())
    if key in fixtures:
        a = fixtures[key]
        if a.get("decoder_only"):
            mode = "archived C++ syndrome input"
            with np.load(DATA / (key + ".npz"), allow_pickle=False) as f:
                w = f["W"]
        else:
            mode = "archived seed"
            w, q = sample(m, a["n"], a["seed"])
            if a["cost"]:
                assert sha(q.tobytes()) == a["cost"], key
        assert sha(w.tobytes()) == a["words"], key
        f = m.decode(w)
        assert sha(f.tobytes()) == a["fail"], key
    else:
        assert key == "8-7-ps"
        mode = "first batch of T8 d7 replay"
        w, q = sample(m, 25000, 48406000)
        f = m.decode(w)
        assert [int(q.sum()), *map(int, f.sum(0))] == D7_FIRST
    return {
        "T": t,
        "d": d,
        "arm": arm,
        "matched_circuits": 2,
        "peak_live": r.peak,
        "held": len(r.ports),
        "max_DEM_error": delta,
        "replay": mode,
        "shots": len(w),
        "X_fail": int(f[:, 0].sum()),
        "Z_fail": int(f[:, 1].sum()),
    }


def d7(k):
    from .jobs import geometry

    m = geometry(8, 7, "ps")
    w, q = sample(m, 25000, 48406000 + k)
    f = m.decode(w)
    return [int(q.sum()), *map(int, f.sum(0)), int((f[:, 0] & f[:, 1]).sum())]


def validate(out, workers, full, traces):
    out.mkdir(parents=True, exist_ok=True)
    if workers < 1:
        raise ValueError("Workers must be positive.")
    rows = []
    with ProcessPoolExecutor(min(12, workers), mp_context=get_context("spawn")) as pool:
        for row in pool.map(one, [(key, r, out, traces) for key, r in reference().items()]):
            rows.append(row)
            print(row["T"], row["d"], row["arm"], "OK", row["replay"], flush=True)
        summary = {
            "environment": environment(),
            "circuit_matches": 24,
            "peak_matches": 12,
            "maximum_DEM_error": max(r["max_DEM_error"] for r in rows),
        }
        if full:
            totals = list(map(int, np.sum(list(pool.map(d7, range(40))), axis=0)))
            assert totals == [1724409840, 1259, 1266, 3], totals
            summary["T8_d7_aggregate"] = {
                "shots": 1000000,
                "preparations": totals[0],
                "X": totals[1],
                "Z": totals[2],
                "both": totals[3],
            }
    save_csv(out / "checks.csv", rows)
    store(out / "checks.json", summary)
    print("PASS", summary, flush=True)


D7_FIRST = [43101244, 33, 26]
