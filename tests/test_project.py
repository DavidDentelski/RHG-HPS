"""Regression and restart checks. Run with python -m unittest discover -s tests."""

import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rhg_sweep.checks import dem
from rhg_sweep.jobs import batches, manifest, read_manifest, results, run
from rhg_sweep.model import Model
from rhg_sweep.report import tables
from rhg_sweep.sample import partition, sample, weight


def plan(**changes):
    args = {
        "layers": [4],
        "distances": [5],
        "rates": [0.005],
        "shots": 257,
        "batch_size": 128,
        "seed": 99,
    }
    return manifest(argparse.Namespace(**(args | changes)))


class ScientificTests(unittest.TestCase):
    def test_interior_checks_and_seam(self):
        for t in (4, 8):
            m = Model(5, t)
            roots, joins = partition(m)
            self.assertEqual(len(roots), 1 if t == 4 else 4)
            self.assertEqual(m.k, 20 * (t - 2))
            self.assertEqual(len(m.Q), 61 * t)
            self.assertEqual(max(len(u.S) for u in m.nodes if not u.children), 48)
            self.assertEqual(sum(len(u.S) for u in roots), len(m.Q))
            if t == 8:
                self.assertIn(m.root, joins)
            for u in roots:
                self.assertTrue(all(m.det[i][2] % 4 in (1, 2) for i in u.known))
                words = np.full((1, m.nw), np.iinfo(np.uint64).max, np.uint64)
                self.assertEqual(weight(u, words)[0], len(u.known))
                for i, mask in u.words:
                    words[0, i] ^= mask
                self.assertEqual(weight(u, words)[0], 0)

    def test_zero_and_changed_rate(self):
        m = Model(5, 4, p=0)
        w, q = sample(m, 200, 321)
        self.assertFalse(w.any())
        self.assertFalse(m.decode(w).any())
        self.assertTrue((q == 244).all())
        m.set_rate(0.002)
        w, q = sample(m, 200, 321)
        self.assertTrue(w.any())
        self.assertTrue((q > 244).any())
        for j in (0, 1):
            self.assertLess(dem(m, j), 1e-11)
        self.assertTrue(np.array_equal(w, sample(m, 200, 321)[0]))

    def test_rng_subsets(self):
        small = list(batches(plan()))
        large = list(batches(plan(layers=[4, 8], distances=[5, 7, 9], rates=[0.001, 0.005])))
        self.assertEqual([j for j in large if j in small], small)
        self.assertEqual(len(large), len({j["seed"] for j in large}))
        self.assertEqual([j["n"] for j in small], [128, 128, 1] * 2)

    def test_paired_uncertainty(self):
        from rhg_sweep.report import arm_summary, compare

        s = {"n": 50, "x": 15, "z": 10, "both": 5, "preps": 500, "preps2": 5000, "max_preps": 10}
        ref = {"distance": 5, "peak_live": 135, "held": 82}
        r = arm_summary(4, 5, 0.005, "ps", s, ref, 50)
        a = np.array([1] * 5 + [0.5] * 15 + [0] * 30)
        self.assertAlmostEqual(r["mean_se"], a.std(ddof=1) / np.sqrt(50))
        self.assertAlmostEqual(r["mean_LER"], a.mean())
        zero = arm_summary(4, 5, 0.005, "std", s | {"x": 0, "z": 0, "both": 0}, ref, 50)
        self.assertGreater(zero["mean_high95"], 0)
        self.assertEqual(compare(r, zero)["LER_reduction"], "")
        self.assertEqual(compare(zero, r)["LER_reduction"], "")


class RestartTests(unittest.TestCase):
    def test_restart_and_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "serial", root / "resumed"
            cfg = plan()
            self.assertTrue(run(a, cfg, 1))
            self.assertFalse(run(b, cfg, 2, limit=2))
            self.assertFalse(tables(b, cfg)[1])
            files = {f: f.stat().st_mtime_ns for f in (b / "batches").glob("*.json")}
            self.assertEqual(len(files), 2)
            (b / "batches" / ".pending-truncated").write_text("{")
            self.assertTrue(run(b, read_manifest(b), 2))
            self.assertEqual(tables(a, cfg), tables(b, cfg))
            self.assertTrue(all(f.stat().st_mtime_ns == v for f, v in files.items()))
            self.assertEqual(len(list(results(b, cfg))), 6)
            with self.assertRaises(ValueError):
                run(b, plan(seed=100), 1)
            f = next(iter(files))
            doc = json.loads(f.read_text())
            doc["result"]["x"] += 1
            f.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                run(b, cfg, 1)
