"""Check the coverage and the source of each released schedule."""
import csv
from pathlib import Path
import sys
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulate import plan


class PaperInputs(unittest.TestCase):
    def test_memory_grid(self):
        with (ROOT / "data/measurements.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 122)
        for row in rows:
            if row["series"] != "primary":
                continue
            key = tuple(int(row[field]) for field in ("T", "d", "p_per_mille"))
            a, counts, _ = plan(*key)
            self.assertEqual((a["T"], a["d"], a["rate"]), key)
            self.assertEqual(a["peak"], int(row["peak"]), key)
            self.assertEqual(a["cap"], int(row["cap"]), key)
            self.assertEqual(counts["ps"], int(row["ps_n"]))
            self.assertEqual(counts["std"], int(row["std_n"]))

    def test_low_noise(self):
        for d in (5, 7, 9):
            for t in (range(4, 17) if d < 9 else (8, 12, 16)):
                for p in (2, 2.5):
                    a, counts, _ = plan(t, d, p)
                    self.assertEqual((a["T"], a["d"], a["rate"]), (t, d, p))
                    self.assertLessEqual(a["peak"], a["cap"])
                    self.assertGreater(min(counts.values()), 0)

    def test_tables_and_figures(self):
        ref = json.loads((ROOT / "reference.json").read_bytes())
        self.assertEqual(len(ref["figures"]), 16)
        self.assertEqual(set(ref["tables"]), set(map(str, range(1, 42))))
