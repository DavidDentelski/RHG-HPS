"""Local Linux entry point for frozen C++/Python samplers. Never provisions hosts."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build(cpp, output, standard="c++20", extra=()):
    subprocess.run(
        [
            "g++",
            "-O3",
            "-fPIC",
            "-shared",
            "-std=" + standard,
            cpp,
            *extra,
            "-o",
            output,
        ],
        check=True,
    )


def run(*args):
    subprocess.run([sys.executable, "-B", "-u", *args], check=True)


def build_circuits(group):
    build("xor.cpp", "xor.so", "c++17")
    if group == "remaining":
        lib = Path(np.__file__).parent
        build(
            "native.cpp",
            "native.so",
            "c++17",
            [
                "-ffp-contract=off",
                "-fno-builtin-pow",
                "-I" + str(lib / "_core/include"),
                str(lib / "random/lib/libnpyrandom.a"),
                str(lib / "_core/lib/libnpymath.a"),
                "-lm",
            ],
        )
        os.environ["RHG_VERIFIED_TABLES"] = str(Path.cwd())


def circuits(group, full, index):
    import worker

    plan = json.loads((ROOT / "data/circuits" / group / "plan.json").read_bytes())
    sig = Path("signature.txt").read_text().strip()
    jobs = [
        s
        for s in plan["jobs"]
        if s["study"] in ("inject", "teleport")
        or (s["study"] == "random" and s["w"] == 5)
    ]
    plan["jobs"] = jobs
    plan["totals"]["draws"] = sum(sum(j["shots"].values()) for j in jobs)
    if index is not None:
        if not 0 <= index < len(jobs):
            raise ValueError(f"Job ID must be between 0 and {len(jobs) - 1}")
        jobs = [jobs[index]]
    elif not full:
        jobs = [
            min(
                (j for j in jobs if j["study"] == "random" and j["mode"] == "target"),
                key=lambda j: (j["d"], j["L"], sum(j["shots"].values())),
            )
        ]
    dest = Path("records")
    for j, s in enumerate(jobs):
        if not full:
            s = dict(s, hi={k: v + int(s["hi"][k] > v) for k, v in s["lo"].items()})
            s["shots"] = {
                k: (s["hi"][k] - v) * plan["unit"] for k, v in s["lo"].items()
            }
        print(f"{j + 1}/{len(jobs)}", s["id"], s["shots"], flush=True)
        worker.run(s, plan["circuit_key"], plan["master"], plan["unit"], dest, sig)
    if full and index is None:
        import report

        report.report(dest, plan, sig)


def main():
    study, destination, mode, workers, index = sys.argv[1:]
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 with assertions")
    full = mode == "full"
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: int(workers)])
    orig = ROOT / "experiments" / study
    work = Path(destination).resolve() / "engine"
    shutil.copytree(orig, work)
    os.chdir(work)
    sys.path.insert(0, str(work))
    audit = mode == "audit"
    if study.startswith("circuits/"):
        with zipfile.ZipFile(orig.parent / "gate_orders.zip") as archive:
            (work / "out").mkdir(exist_ok=True)
            for name in archive.namelist():
                (work / "out" / Path(name).name).write_bytes(archive.read(name))
        build_circuits(orig.name)
        if audit:
            count = "70" if orig.name == "remaining" else "20"
            run(
                str(ROOT / "experiments/audit_circuits.py"),
                orig.name,
                str(work),
                "0",
                count,
                workers,
            )
            return
        circuits(orig.name, full, None if index == "all" else int(index))
    elif study == "gap":
        build("joint.cpp", "backend.so", extra=["-march=x86-64-v3"])
        if not audit:
            run("confirm.py", "--confirm" if full else "--smoke")
    elif study in ("hadamard", "hadamard_repeat", "phase_followup"):
        build("draw.cpp", "draw.so", extra=["-march=x86-64-v3"])
        if not audit:
            if study == "phase_followup":
                run("six.py", "--confirm" if full else "--test")
            else:
                run("validate.py", "--smoke")
                run("run.py", "--smoke")
                if full:
                    run("run.py", "--confirm")
    elif study != "clifford" or not audit:
        raise ValueError(study)
    if audit:
        run(str(ROOT / "experiments/audit_native.py"), study, str(work), workers)


if __name__ == "__main__":
    main()
