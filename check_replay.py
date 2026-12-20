"""Verify representative batches against the reference records in tests/replay."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from simulate import EXP, NATIVE, ROOT, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("memory", "clifford", *NATIVE, "all"))
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="start with one worker for large circuits",
    )
    parser.add_argument(
        "--group",
        choices=("remaining", "p03_d57"),
        help="restrict the circuit audit to one campaign",
    )
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12 with assertions enabled")
    if args.study != "memory" and sys.platform != "linux":
        parser.error("Use Linux x86-64 for the native studies and Clifford audit")
    if args.workers <= 0 or (args.group and args.study != "circuits"):
        parser.error(
            "Provide a positive worker count. --group applies to circuits only"
        )
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    parent = ROOT / "build/replay"
    parent.mkdir(exist_ok=True, parents=True)
    destination = Path(tempfile.mkdtemp(dir=parent))
    print(destination, flush=True)
    log(destination / "settings.json", vars(args))
    groups = [args.group] if args.group else ["p03_d57", "remaining"]
    for name in ("memory", "clifford", *NATIVE):
        if args.study not in ("all", name):
            continue
        for study in (
            ["circuits/" + g for g in groups] if name == "circuits" else [name]
        ):
            out = destination / study
            out.mkdir(parents=True)
            print(study, flush=True)
            if study == "memory":
                cmd = [str(EXP / "audit_memory.py"), str(args.workers)]
            else:
                cmd = [
                    str(EXP / "native.py"),
                    study,
                    str(out),
                    "audit",
                    str(args.workers),
                    "all",
                ]
            with (out / "check.log").open("w", encoding="utf8") as file:
                subprocess.run(
                    [sys.executable, "-B", "-u", *cmd], stdout=file, check=True
                )
            print((out / "check.log").read_text().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
