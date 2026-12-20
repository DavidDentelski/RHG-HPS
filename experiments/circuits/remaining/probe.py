"""One timing process. Never consume a production circuit or emit confirmation samples."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import gc
import json
import sys
import time
from pathlib import Path
import platform
from time import perf_counter as clock
import numpy as np
import stim
import pymatching
import scipy
from ensemble import generate, digest
from circuit import ghz
from checks import wirecheck
from common import seedof
from controller import store
from model import Model
from layout import reference
from policy import prepare, aware, verify
from cross import fixed, ps_sample
from sample import fill, merger
from joint_trial import sim
from outputs import make, histogram

# Reserved validation keys. Never reuse these for production.
CIRCUIT_KEY = 1965073411
NOISE_KEY = 1724385603


def rss():
    if sys.platform == "linux":
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return None


def case(width, depth, index):
    if width == 3:
        assert depth == 0
        return ghz(), None
    return generate(width, depth, index, CIRCUIT_KEY)


def catalog():
    # Cover actual multi-constraint readout and exercise both frame orientations.
    # No fault samples or logical performance are used to choose these stress cases.
    rows = {}
    for n in (4, 5):
        for l in (4, 8, 12, 16):
            found = {}
            for i in range(128):
                orig, desc = case(n, l, i)
                j = make(orig, desc)
                assert j.tests[0][1:] == orig.tests[0][1:] and j.signs[0] == orig.signs[0]
                if len(j.H) >= 2:
                    found.setdefault(str(len(j.H)), [i, digest(desc), j.final])
                if "2" in found and any(int(k) >= 3 for k in found):
                    break
            assert "2" in found, (n,l)
            rows[f"{n}-{l}"] = found
    return rows


def check_readout(m):
    j = m.job
    assert all(c.num_measurements == m.readout.num_measurements for c in m.full)
    d, o = m.readout.without_noise().compile_detector_sampler(seed=NOISE_KEY).sample(
        shots=128, separate_observables=True)
    assert not d.any() and not o[:, j.n:].any()
    h, f = histogram(j, o[:, :j.n], np.zeros_like(o[:, j.n:]))
    assert f[0] == len(o) and h[~j.valid].sum() == 0


def measure(spec, path):
    started = clock()
    cpu = time.process_time()
    row = dict(spec=spec, benchmark_only=True, seconds={}, arms={}, stages={},
               versions=[platform.python_version(), np.__version__, scipy.__version__,
                         stim.__version__, pymatching.__version__], native=merger is not None)

    def progress(stage):
        row.update(stage=stage, elapsed_s=clock()-started, cpu_s=time.process_time()-cpu,
                   max_rss_mib=rss())
        store(path, row)
        print(stage, round(row["elapsed_s"], 2), row["max_rss_mib"], flush=True)

    w, L, d, rate, unit = (spec[k] for k in ("w", "L", "d", "rate", "unit"))
    assert w in (3,4,5) and d in (5,7,9) and rate in (3,4,5) and 32 <= unit <= 4096
    assert spec["mode"] in ("joint","target") and spec["batches"] in (1,2,3)
    joint = spec["mode"] == "joint"
    base, desc = case(w, L, spec["index"])
    if desc:
        assert digest(desc) == spec["digest"]
    job = make(base, desc) if joint else base
    if joint:
        assert len(job.H) == spec["rank"] >= 2
    row.update(job=job.name, planes=job.T, tests=job.tests, signs=job.signs, basis=job.final,
               physical_rate=rate/1000, circuit_key=CIRCUIT_KEY, noise_key=NOISE_KEY)
    progress("prepared")
    for standard in (True, False):
        start = clock()
        label = "A" if standard else "PS"
        m = Model(job, d+2 if standard else d, rate/1000, standard)
        row["seconds"]["build_"+label] = clock()-start
        row["stages"][label+"_rss_mib"] = rss()
        progress("built_"+label)
        start = clock()
        if not standard or w == 3:
            wirecheck(m)
        if joint:
            check_readout(m)
        if standard:
            cap = reference(m)
            budget = len(m.Q)
            row.update(peak_cap=cap, preparation_cap=budget)
            plans = {"A":dict(peak=cap, segment_cost=[budget])}
            if not joint:
                if w == 3:
                    m.faults(True)
                else:
                    dem = m.circs[0].detector_error_model()
        row["seconds"]["check_"+label] = clock()-start
        if not standard:
            start = clock()
            setup = prepare(m, cap)
            B = setup[0]
            plans = {"B":B}
            if joint:
                plans["union"] = aware(m, setup, None)
                plans["single"] = aware(m, setup, 0)
                if w == 3:
                    plans["single23"] = aware(m, setup, 1)
            elif w == 3:
                for idx, name in enumerate(("XXX","ZZI","IZZ")):
                    plans[name] = aware(m, setup, idx)
                    plans["fixed_"+name] = fixed(m, setup, idx)
            else:
                plans["C"] = aware(m, setup, 0)
            for plan in plans.values():
                verify(m, plan)
                assert plan["cap"] == cap and plan["budget"] == budget
                assert abs(sum(plan["segment_cost"]) - sum(B["segment_cost"])) < 1.e-5
            row["seconds"]["fit"] = clock()-start
            row["stages"]["fit_rss_mib"] = rss()
            progress("fitted")
            from fast import enable
            enable(m,plans,False)
        for arm, plan in plans.items():
            expected = sum(plan["segment_cost"])
            assert expected <= budget + 1e-6 and plan["peak"] <= cap
            info = dict(expected=expected, peak=plan["peak"], batches=[])
            row["arms"][arm] = info
            for b in range(spec["batches"]):
                key = seedof(NOISE_KEY, job, rate, (d, spec["id"], b, arm))
                start = clock()
                if joint:
                    res = sim(m, arm, plan, unit, key, rate)
                    assert sum(res["failure_masks"]) == sum(res["outputs"]) == unit
                    paid, sq = res["paid"], res["paid2"]
                else:
                    if standard and w != 3:
                        ds, obs, _ = dem.compile_sampler(seed=key).sample(shots=unit)
                        errors = m.dec[0].decode_batch(ds, enable_correlations=True) != obs
                        q = np.full(unit, budget, np.int64)
                    else:
                        rng = np.random.default_rng(key)
                        if standard:
                            x = np.zeros((unit, m.nw), np.uint64)
                            for node in (m.root, m.tail):
                                fill(rng, node, x, m.p)
                            q = np.full(unit, budget, np.int64)
                        else:
                            x, q = ps_sample(m, plan, unit, rng, b == 0)
                        errors = m.decode(x)
                    assert errors.shape == (unit, len(job.tests))
                    paid, sq = int(q.sum()), int(q @ q)
                elapsed = clock()-start
                se = (max(0, unit*sq-paid**2)/(unit*unit*(unit-1)))**0.5
                assert abs(paid/unit-expected) <= 8*se + 1e-6
                info["batches"].append(dict(seed_key=key, shots=unit, seconds=elapsed,
                    draws_per_s=unit/elapsed, mean_preparations=paid/unit, se=se))
            progress("sampled_"+arm)
        del plans, m
        gc.collect()
    progress("complete")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["--catalog"]:
        print(json.dumps(catalog(),sort_keys=True))
    else:
        measure(json.loads(sys.argv[1]), Path(sys.argv[2]))
