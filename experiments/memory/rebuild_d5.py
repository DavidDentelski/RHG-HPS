from pathlib import Path
import sys, csv, json
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = ["experiments/memory", "."]
import audit_saturation as fit

out = Path("build/recalibration")
out.mkdir(exist_ok=True, parents=True)


def label(t, d, p):
    return f"T{t}_d{d}_p{int(100 * p)}"


def task(t):
    fit.audit((t, 5), rates=(3, 2.5, 2), output=out, label=label)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(task, range(4, 17)))
    plans = []
    for r in csv.DictReader(open("data/low_noise_d5.csv")):
        a = json.loads(
            (out / (label(int(r["T"]), 5, float(r["rate"])) + ".json")).read_text()
        )
        assert (a["checks"], a["peak"], a["cap"]) == tuple(
            int(r[k]) for k in ("active_checks", "peak", "cap")
        ), r
        assert abs(a["expected"] - float(r["expected_preps"])) < 1e-5
        plans.append(a)
    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    print("verified all 26 regenerated d5 schedules")
