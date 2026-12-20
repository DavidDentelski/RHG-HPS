"""Fixed-count Tsim simulation with separate seeds for quantum circuits and physical faults.
Use the frozen production assembly and correlation-aware matching. The quantum sampler advances from B to C in that order.
"""

import csv
import gc
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import tsim
import worker
from direct import decode, graph
from bridge import compile_tsim, sample


def experiment(name, d, rate, salt, base, quota):
    assert __debug__ and tsim.__version__ == "1.1.0"
    start = time.monotonic()
    key = f"{name}_transfer_w2_L00_d{d}_p{rate}_000"
    directory = Path("p03_d57" if rate == 3 and d < 9 else "remaining")
    inp = json.loads((directory / "plan.json").read_bytes())
    spec = next(s for s in inp["jobs"] if s["key"] == key and s["id"].endswith("_0000"))
    refs = {
        r["arm"]: r
        for r in csv.DictReader((directory / "counts.csv").open())
        if r["key"] == key
    }
    resources = {
        r["arm"]: r
        for r in csv.DictReader((directory / "resources.csv").open())
        if r["key"] == key
    }
    job = worker.circuit(spec, None)

    def seed(tag):
        return worker.seedof(salt, job, rate, (key, tag))

    batch = 2048
    for standard in [True, False]:
        circuits = []
        for br in [0, 1]:
            m = worker.Model(job, d + 2 * int(standard), rate / 1000, standard)
            worker.wirecheck(m)
            quantum = seed(("quantum", standard, br))
            if standard:
                cap, budget = worker.reference(m), len(m.Q)
                c, lab, sizes = graph(m, br, True)
                sm = c.compile_detector_sampler(seed=quantum, device="cpu")
                assert sm.stats.error_channel_bits > 0
                sha = hashlib.sha256(str(c).encode()).hexdigest()
                width = 0
                plans = {"A": dict(peak=cap, segment_cost=[budget])}
            else:
                plans = worker.fit(spec, m, cap, budget)
                sm, lab, width, sha = compile_tsim(m, br, quantum)
            circuits.append((m, sm, lab, width, plans, sha, quantum))
        assert list(plans) == (["A"] if standard else ["B", "C"])
        for arm in plans:
            row = refs[arm]
            n = quota[arm]
            assert 0 < n <= int(row["n"])
            rz = resources[arm]
            rz_cost = float(rz["expected"])
            assert int(rz["budget"]) == budget and int(rz["cap"]) == cap
            assert all(
                int(rz["peak"]) == obj[4][arm]["peak"]
                and abs(rz_cost - sum(obj[4][arm]["segment_cost"])) < 1e-6
                for obj in circuits
            )
            # The two fixed-setting samplers are interleaved in a random, independent
            # order. A branch match is part of the simulator, never a resource veto.
            # Each physical record has probability 1/2 of a match. Stop after n matches.
            mix = seed(("settings", arm))
            rng = np.random.default_rng(mix)
            streams = [seed(("faults", arm, br)) for br in range(2)]
            noise = [np.random.default_rng(v) for v in streams]
            total = fail = q = q2 = generated = 0
            totals = np.zeros(2, np.int64)
            fails = np.zeros(2, np.int64)
            while total < n:
                choices = rng.integers(2, size=2 * batch, dtype=np.int8)
                accept = np.zeros(len(choices), bool)
                wrong = accept.copy()
                paid = np.full(len(choices), budget, dtype=np.int64)
                for br, (m, sm, lab, width, ps, sha, quantum) in enumerate(circuits):
                    pos = choices == br
                    shots = int(pos.sum())
                    if standard:
                        D, O = sm.sample(shots, separate_observables=True)
                        take, bad, *_ = decode(m, lab, D, O, br)
                    else:
                        W, p = worker.ps_sample(m, ps[arm], shots, noise[br], True)
                        paid[pos] = p
                        take, bad = sample(m, sm, lab, br, W, width)
                    accept[pos] = take
                    wrong[pos] = bad
                use = np.flatnonzero(accept)[: n - total]
                paid = paid[use]
                q += int(paid.sum())
                q2 += int(paid @ paid)
                fail += int(wrong[use].sum())
                totals += np.bincount(choices[use], minlength=2)
                fails += np.bincount(choices[use][wrong[use]], minlength=2)
                total += len(use)
                generated += len(choices)
            assert total == n == totals.sum() and fails.sum() == fail
            result = dict(
                key=key,
                arm=arm,
                tsim=tsim.__version__,
                master=salt,
                quantum_seeds=[obj[-1] for obj in circuits],
                branch_hashes=[obj[-2] for obj in circuits],
                settings_seed=mix,
                external_pauli_seeds=streams if not standard else None,
                generated=generated,
                n=total,
                fail=fail,
                matching=totals.tolist(),
                wrong=fails.tolist(),
                paid=q,
                paid2=q2,
                mean=q / total,
                expected=rz_cost,
                peak=int(rz["peak"]),
                cap=cap,
                budget=budget,
                elapsed=time.monotonic() - start,
                max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            print(
                key,
                arm,
                total,
                fail,
                round(100 * fail / n, 4),
                round(q / total, 3),
                round(result["elapsed"], 2),
                flush=True,
            )
            with Path(base + ".jsonl").open("a") as f:
                print(json.dumps(result, sort_keys=True), file=f)
        del circuits, sm, m
        gc.collect()


if __name__ == "__main__":
    task = json.loads(Path(sys.argv[1]).read_bytes())
    experiment(
        task["study"], task["d"], task["rate"], task["salt"], task["id"], task["quota"]
    )
