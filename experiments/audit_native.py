"""Local comparisons against archived production batches. Run via check_replay.py."""

import hashlib
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "replay"


def fixtures(name):
    return json.loads((FIXTURES / (name + ".json")).read_bytes())


def array_hash(a):
    h = hashlib.sha256()
    h.update(json.dumps([str(a.dtype), list(a.shape)]).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def check_one(task):
    key, job, expected = task
    if study == "gap":
        import campaign

        actual = campaign.compute(job)
        got = dict(
            n=job[3],
            key=campaign.signature(job),
            values={k: array_hash(a) for k, a in actual.items()},
        )
    elif study == "clifford":
        import engine

        cell, arm = key.split("/")[:2]
        phase, i = expected["phase"], expected["i"]
        new = engine.block(cell, arm, phase, i, "release", job)
        engine.check_row(new, cell, arm, phase, i, "release")
        got = {k: v for k, v in new.items() if k not in ("study", "checksum")}
    elif study == "phase_followup":
        import six

        got = six.run(job)
    else:
        import run

        got = run.worker(job)
    if got != expected:
        return key, got, "mismatch"
    return key, None, "pass"


def jobs():
    rows = fixtures(study)
    if study == "gap":
        import campaign
        import confirm

        for job in confirm.schedule:
            if job[2] == 0:
                k = campaign.token(job)
                yield k, job, rows.pop(k)
    elif study == "clifford":
        from simulate import table

        # The plan has H entries for catalog integrity only.
        items = set()
        for r in table("gate_measurements.csv"):
            if r["gate"] != "H":
                items.update(
                    [r["cell"] + "/" + r["ps_source"], r["cell"] + "/standard"]
                )
        for k in sorted(items):
            yield k, 1467226073, rows.pop(k)
        for k, v in fixtures("scout").items():
            yield k, 1467226073, v
    elif study == "phase_followup":
        import six

        six.prepare()
        for job in six.jobs(
            six.json.loads(Path("original_plan.json").read_text())["seed"], six.N
        ):
            if job[1] == 0:
                yield job[0], job, rows.pop(job[0])
    else:
        import run

        for job in run.jobs(False):
            if job[2] == 0:
                k = "/".join(job[:2])
                yield k, job, rows.pop(k)
    assert not rows, list(rows)


if __name__ == "__main__":
    study, work, workers = sys.argv[1:]
    work = Path(work).resolve()
    os.chdir(work)
    sys.path[:0] = [str(work), str(ROOT)]
    if study == "clifford":
        # Avoid importing the native samplers' module named simulate.
        sys.path.insert(0, str(ROOT / "experiments/clifford"))
    tasks = list(jobs())
    print(study, len(tasks), "reference blocks", flush=True)
    passed = miss = 0
    with (
        (work / "replay.jsonl").open("w") as out,
        get_context("fork").Pool(int(workers)) as pool,
    ):
        for k, result, status in pool.imap_unordered(check_one, tasks):
            print(json.dumps([k, status, result]), file=out, flush=True)
            if status == "pass":
                passed += 1
            elif status == "mismatch":
                miss += 1
            if status != "pass":
                print(k, status, flush=True)
    print(study, "matched", passed, "mismatches", miss, flush=True)
    if miss:
        sys.exit(1)
