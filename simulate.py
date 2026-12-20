"""Sample a reported experiment locally. By default run a short check, never a full sweep."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
DATA = ROOT / "data"
NATIVE = ("circuits", "hadamard", "hadamard_repeat", "phase_followup", "gap")


def read(path):
    return json.loads(path.read_bytes())


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def log(path, obj):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(obj), file=f)


def plan(t, d, p):
    if p >= 3:
        key = f"T{t}_d{d}_p{p:03d}"
        a = read(EXP / "memory/locked_grid.json")["data"]["policies"][key]
        r = next(
            r
            for r in table("measurements.csv")
            if r["series"] == "primary"
            and (int(r["T"]), int(r["d"]), int(r["p_per_mille"])) == (t, d, p)
        )
        seeds = ["saturation-v1", 963157284, key]
        if "prefix_826194573" in r["source"]:
            seeds = ["prefix-v1", 826194573, key]
            a = read(EXP / "memory/prefix_grid.json")[key]
        return a, {arm: int(r[arm + "_n"]) for arm in ["ps", "std"]}, seeds
    key = f"T{t}_d{d}_p{round(p * 100):04d}"
    if d == 5:
        a = next(
            a
            for a in read(DATA / "low_noise_d5_plans.json")
            if (a["T"], a["rate"]) == (t, p)
        )
        r = next(
            r
            for r in table("low_noise_d5.csv")
            if int(r["T"]) == t and float(r["rate"]) == p
        )
        return (
            a,
            {arm: int(r[arm + "_n"]) for arm in ["ps", "std"]},
            ["low-p-v1", 584213907, key],
        )
    if d == 9 and t not in (8, 12, 16):
        raise ValueError("d=9 at low noise covers only 8, 12 and 16 layers")
    tag = "_025" if d == 9 and p == 2.5 else ""
    doc = read(DATA / f"low_p_d{d}{tag}_v1/study.json")["data"]
    a = next(a for a in doc["rows"] if (a["T"], a["rate"]) == (t, p))
    return (
        a,
        dict(ps=a["n"], std=a["n"]),
        [f"d{d}-low-p{tag.replace('_', '-')}-v1", "production", doc["seed"], key],
    )


def memory(args, out):
    sys.path.insert(0, str(EXP / "memory"))
    import numpy as np
    from audit_saturation import model, hashes
    from saturation_sample import evaluate
    from rhg_sweep import jobs
    from rhg_sweep.sample import fill

    t, d, p = args.layers, args.distance, round(args.p * 100) / 10
    if p.is_integer():
        p = int(p)
    a, sizes, prefix = plan(t, d, p)
    if prefix[0] == "prefix-v1":
        from prefix_sample import evaluate
    if args.seed is not None:
        prefix = ["replicate", args.seed, prefix[-1]]
    m = model(t, d, p, True)
    assert tuple(hashes(m)) == tuple(a["std"])

    def standard(n, seed):
        rng = np.random.default_rng(seed)
        w = np.zeros((n, m.nw), np.uint64)
        for u in m.nodes + [m.tail]:
            fill(rng, u, w, m.p)
        f = m.decode(w)
        x, z = map(int, f.sum(0))
        b = len(m.Q)
        return dict(
            n=n,
            x=x,
            z=z,
            both=int(f.all(1).sum()),
            preps=n * b,
            preps2=n * b * b,
            max_preps=b,
        )

    result = {}
    for arm, size in sizes.items():
        remain = size if args.full else args.shots
        counts = Counter()
        i = 0
        while remain:
            n = min(remain, 25000)
            seed = int(jobs.digest(prefix + [arm, i])[:32], 16)
            rec = (
                standard(n, seed)
                if arm == "std"
                else evaluate(a, arm, n, seed, check=i == 0)
            )
            log(out / "batches.jsonl", dict(arm=arm, index=i, seed=seed, **rec))
            biggest = max(rec["max_preps"], counts["max_preps"])
            counts.update(rec)
            counts["max_preps"] = biggest
            i += 1
            remain -= n
        result[arm] = dict(
            counts,
            peak=a["peak" if arm == "ps" else "cap"],
            mean_preps=counts["preps"] / counts["n"],
            ler=(counts["x"] + counts["z"]) / (2 * counts["n"]),
        )
    return result


def clifford(args, out):
    sys.path.insert(0, str(EXP / "clifford"))
    import engine

    key = f"{args.gate}_d{args.distance}_p{round(args.p * 10)}_T{args.layers}"
    rows = [r for r in table("gate_measurements.csv") if r["cell"] == key]
    if not rows:
        raise ValueError("S and CX use T=5 or 9 and p=0.3, 0.4 or 0.5 percent")
    sizes = {r["ps_source"]: int(r["ps_draws"]) for r in rows}
    sizes["standard"] = int(rows[0]["std_draws"])
    seed = args.seed if args.seed is not None else 1467226073
    result = {}
    for arm, size in sizes.items():
        assert size % engine.BLOCK == 0
        hist = None
        q = n = 0
        for i in range(size // engine.BLOCK if args.full else 1):
            rec = engine.block(key, arm, "confirm", i, "release", seed)
            engine.check_row(rec, key, arm, "confirm", i, "release")
            log(out / "batches.jsonl", dict(master_seed=seed, record=rec))
            if hist is None:
                hist = [0] * len(rec["hist"])
            hist = [x + y for x, y in zip(hist, rec["hist"], strict=True)]
            q += rec["q"]
            n += rec["n"]
        products = len(hist).bit_length() - 1
        result[arm] = dict(
            n=n,
            hist=hist,
            mean_preps=q / n,
            ler=sum(i.bit_count() * v for i, v in enumerate(hist)) / (products * n),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("memory", "clifford", *NATIVE))
    parser.add_argument("--layers", type=int, default=5, choices=range(4, 17))
    parser.add_argument("--distance", type=int, default=5, choices=(5, 7, 9))
    parser.add_argument(
        "--p",
        type=float,
        default=0.3,
        choices=(0.2, 0.25, 0.3, 0.4, 0.5),
        help="percent",
    )
    parser.add_argument("--shots", type=int, help="memory only, per arm (default 5000)")
    parser.add_argument(
        "--seed", type=int, help="optional independent seed, memory or clifford"
    )
    parser.add_argument("--gate", choices=("S", "CX"), default="S")
    parser.add_argument(
        "--group", choices=("p03_d57", "remaining"), default="remaining"
    )
    parser.add_argument(
        "--job", type=int, help="zero-based circuit job in the filtered plan"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Linux CPU affinity limit for native studies",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="production counts, potentially billions of draws",
    )
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12 with assertions enabled")
    if args.workers < 1:
        parser.error("Choose at least one worker")
    if args.shots is not None and (
        args.full or args.study != "memory" or args.shots < 1
    ):
        parser.error("Use --shots for a positive, short memory test only")
    if args.job is not None and args.study != "circuits":
        parser.error("Only circuit studies have --job")
    if args.study in NATIVE:
        if sys.platform != "linux":
            parser.error("Run the compiled samplers on Linux x86-64")
        if args.seed is not None:
            parser.error("Native campaigns use their frozen seeds")
    if args.shots is None:
        args.shots = 5000
    runs = ROOT / "build/runs"
    runs.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=runs, prefix=args.study + "-"))
    print(out, flush=True)
    log(out / "settings.json", vars(args))
    if args.study in NATIVE:
        name = "circuits/" + args.group if args.study == "circuits" else args.study
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(EXP / "native.py"),
                name,
                str(out),
                "full" if args.full else "smoke",
                str(args.workers),
                str(args.job) if args.job is not None else "all",
            ],
            check=True,
        )
    else:
        result = (memory if args.study == "memory" else clifford)(args, out)
        log(out / "summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
