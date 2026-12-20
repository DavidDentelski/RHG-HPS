"""Sample a reported experiment locally. By default run a short check, never a full sweep."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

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


BLOCK = 25_000


def plan(t, d, p, series="primary"):
    """Load the published policy and both original seed schedules."""
    key = f"T{t}_d{d}_p{int(p):03d}" if p >= 3 else f"T{t}_d{d}_p{round(p * 100):04d}"
    tag = key if series == "primary" else key + "_" + series
    try:
        streams = read(EXP / "memory/replay.json")[tag]
    except KeyError:
        raise ValueError(f"No such published memory run: {tag}") from None
    if p >= 3:
        a = read(EXP / "memory/locked_grid.json")["data"]["policies"][key]
        if streams["ps"][0] == "prefix-v1":
            a = read(EXP / "memory/prefix_grid.json")[key]
        if "overrides" in streams:
            a["tests"].update(streams["overrides"])
        r = next(
            r
            for r in table("measurements.csv")
            if r["series"] == series
            and (int(r["T"]), int(r["d"]), int(r["p_per_mille"])) == (t, d, p)
        )
        a.update(peak=int(r["peak"]), cap=int(r["cap"]))
    elif d == 5:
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
    else:
        suffix = "_025" if d == 9 and p == 2.5 else ""
        doc = read(DATA / f"low_p_d{d}{suffix}_v1/study.json")["data"]
        a = next(a for a in doc["rows"] if (a["T"], a["rate"]) == (t, p))
        return a, dict(ps=a["n"], std=a["n"]), streams
    return a, {arm: int(r[arm + "_n"]) for arm in ("ps", "std")}, streams


def memory_seed(a, streams, arm, i, master=None):
    from rhg_sweep import calibrated, jobs

    t, d, p = a["T"], a["d"], a["rate"] / 1000
    stream = streams[arm]
    source = stream[0]
    if master is not None:
        parts = ["replicate", master, t, d, p.hex(), arm, i]
    elif source in ("grid", "controls"):
        # The index restarts at each independently seeded extension.
        start, seed = max(pair for pair in stream[1] if pair[0] <= i)
        if source == "controls":
            return [seed, t, d + 2, round(p * 1000), i - start]
        parts = [seed, t, d, arm, p.hex(), BLOCK, i - start]
    elif source in ("calibrated", "spatial", "spatial_grid", "depth"):
        phase = "even-depth-" + arm if source == "depth" else arm
        return calibrated.seed_for(stream[1], t, d, p, phase, i)
    elif source == "low-p-extension-v1":
        parts = [*stream, i]
    else:
        parts = [*stream, arm, i]
    return int(jobs.digest(parts)[:32], 16)


@lru_cache(maxsize=2)
def geometry(t, d, p, standard, expected_hashes):
    """Cache compiled circuits and matching graphs, never random number generators."""
    from audit_saturation import hashes, model

    m = model(t, d, p, standard)
    assert tuple(hashes(m)) == expected_hashes
    return m


def scheduled(a, policy, source, n, seed):
    """Spatial and depth runs use separate cuts for each four-layer segment."""
    import numpy as np

    from rhg_sweep import depth_schedule, spatial
    from rhg_sweep.sample import build, fill

    m = geometry(a["T"], a["d"], a["rate"], False, tuple(a["ps"]))
    if source == "spatial_grid":
        roots, joins = spatial.partition(m, policy)
    else:
        roots = depth_schedule.sections(m, policy["levels"])
        inside = set(roots)
        for node in reversed(m.nodes):
            if node in inside:
                inside.update(node.children)
        joins = [node for node in m.nodes if node not in inside]
    assert sum(len(u.S) for u in roots) == len(m.Q)
    rng = np.random.default_rng(seed)
    w = np.zeros((n, m.nw), np.uint64)
    paid = np.zeros(n, np.int64)
    for u in roots:
        block, cost = build(m, u, n, rng, policy["cuts"][u.stage // 6])
        w ^= block
        paid += cost
    for u in joins + [m.tail]:
        fill(rng, u, w, m.p)
    return summarize_memory(m, w, paid)


def summarize_memory(m, w, paid):
    f = m.decode(w)
    x, z = map(int, f.sum(0))
    assert paid.min() >= len(m.Q)
    return dict(
        n=len(w),
        x=x,
        z=z,
        both=int(f.all(1).sum()),
        preps=int(paid.sum()),
        preps2=int(paid @ paid),
        max_preps=int(paid.max()),
    )


def draw_memory(a, streams, arm, n, seed, check):
    import numpy as np

    from rhg_sweep import calibrated, spatial
    from rhg_sweep.sample import fill

    t, d, p = a["T"], a["d"], a["rate"]
    source = streams[arm][0]
    if arm == "std":
        m = geometry(t, d, p, True, tuple(a["std"]))
        rng = np.random.default_rng(seed)
        w = np.zeros((n, m.nw), np.uint64)
        for u in m.nodes + [m.tail]:
            fill(rng, u, w, m.p)
        return summarize_memory(m, w, np.full(n, len(m.Q), np.int64))
    if source == "calibrated":
        return calibrated.evaluate(
            (t, d, p / 1000, seed, n, streams["schedule"]["cuts"])
        )
    if source == "spatial":
        return spatial.evaluate((t, d, p / 1000, seed, n, spatial.PLANS[d]["cuts"]))
    if source in ("depth", "spatial_grid"):
        return scheduled(a, streams["schedule"], source, n, seed)
    if source == "prefix-v1":
        from prefix_sample import evaluate
    else:
        from saturation_sample import evaluate
    return evaluate(a, arm, n, seed, check=check)


def run_arm(a, streams, arm, start, remain, master=None, out=None):
    path = str(EXP / "memory")
    if path not in sys.path:
        sys.path.insert(0, path)
    counts = Counter()
    i = start
    while remain:
        n = min(remain, BLOCK)
        seed = memory_seed(a, streams, arm, i, master)
        rec = draw_memory(a, streams, arm, n, seed, i == start)
        if out:
            log(out / "batches.jsonl", dict(arm=arm, index=i, seed=seed, **rec))
        biggest = max(rec["max_preps"], counts["max_preps"])
        counts.update(rec)
        counts["max_preps"] = biggest
        i += 1
        remain -= n
    return dict(counts)


def memory(args, out):
    a, sizes, streams = plan(
        args.layers, args.distance, round(args.p * 100) / 10, args.variant
    )
    result = {}
    for arm, size in sizes.items():
        remain = size if args.full else args.shots
        counts = run_arm(a, streams, arm, args.start_block, remain, args.seed, out)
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
    parser.add_argument(
        "--variant", choices=("primary", "Prior", "Base"), default="primary"
    )
    parser.add_argument(
        "--start-block",
        type=int,
        default=0,
        help="zero-based memory block, for short runs",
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
    if (
        args.start_block < 0
        or (args.start_block and args.full)
        or (args.study != "memory" and (args.start_block or args.variant != "primary"))
    ):
        parser.error(
            "Use a memory variant or a nonnegative starting block for short memory runs"
        )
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
