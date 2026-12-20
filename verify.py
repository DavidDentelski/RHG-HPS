"""Check frozen inputs, regenerated rows and figure PDFs against the paper."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def rows_hash(lines):
    return digest("\n".join(" ".join(s.split()) for s in lines).encode("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs-only", action="store_true", help="check the package before building"
    )
    parser.add_argument(
        "--allow-pdf-differences",
        action="store_true",
        help="report binary differences without failing on them",
    )
    args = parser.parse_args()
    expected = json.loads((ROOT / "reference.json").read_bytes())
    problems = []
    for name, checksum in expected["inputs"].items():
        file = ROOT / name
        if not file.is_file() or digest(file.read_bytes()) != checksum:
            problems.append(name)
    print(len(expected["inputs"]), "frozen inputs checked")
    if not args.inputs_only:
        build = ROOT / "build"
        if not (build / "table_rows.json").is_file():
            sys.exit("First run python reproduce.py --all")
        tables = json.loads((build / "table_rows.json").read_bytes())
        if set(tables) != set(expected["tables"]):
            problems.append("table IDs")
        for name, sig in expected["tables"].items():
            if rows_hash(tables.get(name, [])) != sig:
                problems.append("Table S" + name)
        print(len(tables), "tables checked,", sum(map(len, tables.values())), "rows")
        matches = 0
        for name, sig in expected["figures"].items():
            file = build / "figures" / name
            if not file.is_file() or not file.read_bytes().startswith(b"%PDF-"):
                problems.append(name)
            elif digest(file.read_bytes()) == sig:
                matches += 1
            elif args.allow_pdf_differences:
                print("PDF differs, inspect visually:", name)
            else:
                problems.append(name)
        print(matches, "of", len(expected["figures"]), "PDFs match byte for byte")
    if problems:
        sys.exit("Verification failed: " + ", ".join(problems))
    print("All required checks passed.")


if __name__ == "__main__":
    main()
