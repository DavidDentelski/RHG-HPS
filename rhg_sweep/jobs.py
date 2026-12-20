"""Deterministic batches with atomic, checksummed checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import signal
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from .model import Model
from .sample import DATA, RULES, sample


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def store(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def save_csv(path, rows):
    import io

    if not rows:
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    atomic_text(path, buf.getvalue())


def reference():
    with (DATA / "reference.csv").open(newline="") as f:
        return {(int(r["T"]), int(r["d"]), r["arm"]): r for r in csv.DictReader(f)}


def environment():
    src = DATA.parent
    names = [
        "__init__.py",
        "jobs.py",
        "model.py",
        "sample.py",
        "schedule.py",
        "data/reference.csv",
        "data/policies.json",
        "data/schedules.json",
    ]
    return {
        "core": digest({name: (src / name).read_text(encoding="utf-8") for name in names}),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("stim", "numpy", "pymatching", "scipy")},
    }


def manifest(args):
    if not 1 <= args.batch_size <= 250000:
        raise ValueError("Choose 1 to 250000 shots per batch.")
    if not args.shots > 0 or args.seed < 0:
        raise ValueError("Shots must be positive and seed nonnegative.")
    if not all(0 <= p < 15 / 16 for p in args.rates):
        raise ValueError("Use fractional physical probabilities, e.g. 0.005 for 0.5%.")
    if max(args.rates) > 0.01:
        print(
            "Warning: rates are fractions. High noise can make frozen post-selection prohibitively expensive.",
            file=sys.stderr,
        )
    return {
        "schema": 1,
        "environment": environment(),
        "layers": sorted(set(args.layers)),
        "distances": sorted(set(args.distances)),
        "rates": sorted(set(args.rates)),
        "shots": args.shots,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "policy": "frozen_count_0.005",
        "cuts": RULES,
    }


def read_manifest(out, check=True):
    doc = json.loads((out / "manifest.json").read_text())
    if doc["hash"] != digest(doc["run"]):
        raise ValueError("Edited or damaged manifest.")
    cfg = doc["run"]
    if check and cfg["environment"] != environment():
        raise ValueError(
            "Original code, Python and package versions are required to resume. Use a new directory for changes."
        )
    return cfg


def batches(cfg):
    # Group by geometry, largest first. File identity is
    # independent of process count, scheduling, and the other cells selected.
    for t in reversed(cfg["layers"]):
        for d in reversed(cfg["distances"]):
            for arm in ("std", "ps"):
                for p in reversed(cfg["rates"]):
                    for i, start in enumerate(range(0, cfg["shots"], cfg["batch_size"])):
                        n = min(cfg["shots"] - start, cfg["batch_size"])
                        seed = int(
                            digest([cfg["seed"], t, d, arm, p.hex(), cfg["batch_size"], i])[:32], 16
                        )
                        key = f"T{t}-d{d}-{arm}-p{p!r}-b{i:07d}"
                        yield {
                            "key": key,
                            "T": t,
                            "d": d,
                            "arm": arm,
                            "p": p,
                            "batch": i,
                            "n": n,
                            "seed": seed,
                        }


def read_batch(path, job, run_hash):
    doc = json.loads(path.read_text())
    b = doc["result"]
    if doc["sha256"] != digest(b) or b["run"] != run_hash or b["job"] != job:
        raise ValueError(f"Invalid checkpoint {path}. Move it aside before resuming.")
    return b


def results(out, cfg):
    h = digest(cfg)
    for job in batches(cfg):
        path = out / "batches" / (job["key"] + ".json")
        if path.is_file():
            yield read_batch(path, job, h)


@lru_cache(maxsize=2)
def geometry(t, d, arm):
    mono = arm == "std"
    return Model(d + 2 * mono, t, mono)


def execute(job, root, h):
    start = monotonic()
    m = geometry(job["T"], job["d"], job["arm"])
    if m.p != job["p"]:
        m.set_rate(job["p"])
    w, q = sample(m, job["n"], job["seed"])
    f = m.decode(w)
    x, z = map(int, f.sum(axis=0))
    both = int((f[:, 0] & f[:, 1]).sum())
    # Keep per-shot X/Z covariance. Retry cost includes the discarded subtrees.
    result = {
        "run": h,
        "job": job,
        "x": x,
        "z": z,
        "both": both,
        "preps": int(q.sum()),
        "preps2": sum(int(i) ** 2 for i in q),
        "max_preps": int(q.max()),
        "seconds": monotonic() - start,
    }
    store(root / (job["key"] + ".json"), {"result": result, "sha256": digest(result)})
    return job["key"]


def _worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run(out, cfg, workers, limit=None):
    """Only one coordinator may write a run directory at a time."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "writer.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(
                f"Cannot lock {out}. Check for another active run or unsupported storage."
            ) from e
        return _run(out, cfg, workers, limit)


def _run(out, cfg, workers, limit):
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Workers and batch limit must be positive.")
    out.mkdir(parents=True, exist_ok=True)
    root = out / "batches"
    root.mkdir(exist_ok=True)
    path = out / "manifest.json"
    h = digest(cfg)
    if path.exists():
        if read_manifest(out) != cfg:
            raise ValueError("Different run in this directory. Choose a new --out or use resume.")
    else:
        if any(root.glob("*.json")):
            raise ValueError("Missing manifest in a directory with checkpoints.")
        store(path, {"run": cfg, "hash": h})
    todo = []
    total = 0
    for j in batches(cfg):
        total += 1
        f = root / (j["key"] + ".json")
        if f.is_file():
            read_batch(f, j, h)
        else:
            todo.append(j)
    done = total - len(todo)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        print(f"All {total} batches already complete.", flush=True)
        return True
    count = min(workers, len(todo))
    if sys.platform == "win32" and count > 61:
        raise ValueError("Use at most 61 workers on Windows. Use Linux for 192.")
    print(f"{done}/{total} batches saved. Running {len(todo)} on {count} processes.", flush=True)
    stopping = False

    def stop(sig, frame):
        nonlocal stopping
        stopping = True

    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    start = monotonic()
    try:
        # Use fresh interpreters to avoid inherited native solver/thread state.
        with ProcessPoolExecutor(
            count, mp_context=get_context("spawn"), initializer=_worker
        ) as pool:
            jobs = iter(todo)
            active = set()
            while True:
                while not stopping and len(active) < count:
                    j = next(jobs, None)
                    if j is None:
                        break
                    active.add(pool.submit(execute, j, root, h))
                if not active:
                    break
                completed, active = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    key = future.result()
                    done += 1
                    if done % max(1, total // 100) == 0 or done == total or stopping:
                        print(
                            f"{done}/{total} saved  {key}  {monotonic() - start:.1f}s", flush=True
                        )
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    if done < total:
        print(f'Partial run. {done}/{total} batches saved. Use resume --out "{out}".', flush=True)
    return done == total
