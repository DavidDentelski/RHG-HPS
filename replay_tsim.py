"""Re-run Fig. 9 from frozen RHG circuits and compare exact Tsim records."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tsim"
SOURCES = ROOT / "experiments" / "tsim"


def prepare(out):
    base = ROOT / "experiments" / "circuits"
    shutil.copytree(base / "remaining", out, dirs_exist_ok=True)
    for p in SOURCES.glob("*.py"):
        shutil.copyfile(p, out / p.name)
    for group in ["p03_d57", "remaining"]:
        (out / group).mkdir()
        for name in ["plan.json", "resources.csv", "counts.csv"]:
            shutil.copyfile(
                ROOT / "data" / "circuits" / group / name, out / group / name
            )
    with zipfile.ZipFile(base / "gate_orders.zip") as z:
        (out / "out").mkdir(exist_ok=True)
        for name in z.namelist():
            if not name.endswith("/"):
                (out / "out" / Path(name).name).write_bytes(z.read(name))
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "xor.cpp", "-o", "xor.so"],
        cwd=out,
        check=True,
    )


def run(args):
    jobs = json.loads((DATA / "plan.json").read_bytes())["tasks"]
    if args.list:
        for job in jobs:
            print(job["id"], job["quota"])
        return
    if not __debug__ or sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        sys.exit("Use Linux and Python 3.12 with assertions enabled.")
    if args.workers < 1:
        sys.exit("workers must be positive")
    if args.job:
        chosen = set(args.job)
        jobs = [j for j in jobs if j["id"] in chosen]
        if len(jobs) != len(chosen):
            sys.exit("Unknown job ID. Use --list.")
    if args.smoke:
        # Exercise all distances, rates, protocols and policies with small quotas.
        jobs = list({j["key"]: j for j in reversed(jobs)}.values())
        for job in jobs:
            job["quota"] = dict.fromkeys("ABC", 2048)
    reference = {}
    for line in (DATA / "batches.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        reference[record.pop("id"), record["arm"]] = record
    build = ROOT / "build" / "runs"
    build.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="tsim_", dir=build))
    print(out, flush=True)
    prepare(out)
    for key in ["OPENBLAS", "MKL", "RAYON", "OMP", "NUMBA", "NUMEXPR"]:
        os.environ[key + "_NUM_THREADS"] = "1"
    cmd = [sys.executable, "-B", "-u"]
    if args.smoke:
        subprocess.run(cmd + ["direct.py"], cwd=out, check=True)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=2))

    def replay(job):
        name = job["id"]
        with (out / (name + ".json")).open("w") as f:
            json.dump(job, f)
        subprocess.run(cmd + ["simulate_t.py", name + ".json"], cwd=out, check=True)
        records = [
            json.loads(l) for l in (out / (name + ".jsonl")).read_bytes().splitlines()
        ]
        assert [r["arm"] for r in records] == list("ABC")
        for r in records:
            arm = r["arm"]
            expected = reference[name, arm]
            for key in ("elapsed", "max_rss_mib"):
                del r[key]
            if args.smoke:
                assert r["n"] == 2048 and r["fail"] == sum(r["wrong"])
                assert all(
                    r[k] == expected[k]
                    for k in ("branch_hashes", "peak", "budget", "cap")
                )
            elif r != expected:
                diff = {
                    k: (r.get(k), expected.get(k))
                    for k in r.keys() | expected.keys()
                    if r.get(k) != expected.get(k)
                }
                raise ValueError(f"{name} {arm} replay mismatch: {diff}")
        print("Smoke OK" if args.smoke else "Exact match", name, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(replay, jobs))
    print(f"Checked {len(jobs)} jobs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="print job IDs and quotas")
    action.add_argument(
        "--smoke", action="store_true", help="short checks across the full grid"
    )
    action.add_argument(
        "--job", action="append", help="replay this complete job (repeatable)"
    )
    action.add_argument("--all", action="store_true", help="replay all 410 full jobs")
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
