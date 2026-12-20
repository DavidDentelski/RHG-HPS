"""Regression checks for the final Fig. 6 and Fig. 9 evidence."""
import json
from math import exp, sqrt
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from tsim_data import aggregate


class PublishedResults(unittest.TestCase):
    def test_tsim(self):
        records = aggregate()
        self.assertEqual(len(records), 54)
        self.assertEqual(sum(r["n"] for r in records.values()), 311562240)
        from algorithm_data import G, X, C, n

        self.assertEqual(sum(n.values()), 788219904)
        signs = []
        for (key, arm), row in records.items():
            protocol, _, _, _, d, rate, _ = key.split("_")
            g = protocol, int(rate[1:]), int(d[1:]), 0
            self.assertEqual(X[g][key, arm], row["fail"])
            self.assertEqual(n[key, arm], row["n"])
            self.assertAlmostEqual(C[key, arm][0], 100 * row["paid"] / row["n"] / row["budget"])
            self.assertAlmostEqual(C[key, arm][1], 100 * row["peak"] / row["cap"])
            if arm == "A":
                for pair in ("BA", "CA"):
                    self.assertGreater(G[g][pair][1], 0)
                _, lo, hi = G[g]["CB"][:3]
                signs.append((lo > 0) - (hi < 0))
        self.assertEqual([signs.count(i) for i in (1, -1, 0)], [2, 5, 11])

    def test_recovered_phase_interval(self):
        hist = json.loads((ROOT / "data/S_d9_p3_T5_histogram.json").read_bytes())

        def moments(counts):
            n = sum(counts)
            self.assertEqual(n, 177400000)
            total = sum(i.bit_count() * c for i, c in enumerate(counts))
            second = sum(i.bit_count() ** 2 * c for i, c in enumerate(counts))
            return total / (3 * n), (n * second / total**2 - 1) / (n - 1)

        x, u = moments(hist["ps"])
        y, v = moments(hist["standard"])
        w = 1.96 * sqrt(u + v)
        self.assertAlmostEqual(100 * (1 - x / y * exp(w)), 44.29883906486912)
        self.assertAlmostEqual(100 * (1 - x / y * exp(-w)), 47.86706918674917)
