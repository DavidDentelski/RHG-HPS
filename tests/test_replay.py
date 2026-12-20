"""Check coverage, campaign transitions and original seeds without running a sweep."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulate import BLOCK, memory_seed, plan, read, table


class Replay(unittest.TestCase):
    def test_memory_arms(self):
        records = read(ROOT / "tests/replay/memory.json")
        self.assertEqual(len(records), 367)
        covered = set()
        for t, d, p, series, arm, start, values, source in records:
            a, sizes, streams = plan(t, d, p, series)
            covered.add((t, d, p, series, arm, start))
            self.assertEqual(values[0] % BLOCK, 0)
            self.assertLessEqual(start * BLOCK + values[0], sizes[arm])
            self.assertIn(values[0], (BLOCK, 4 * BLOCK))
            self.assertGreaterEqual(values[-1], values[4] / values[0])
            if arm == "std":
                self.assertEqual(values[4], values[0] * a["budget"])
            if series != "primary":
                self.assertEqual(streams["std"], plan(t, d, p)[2]["std"])
        self.assertEqual(len(covered), len(records))
        self.assertEqual(len({key[:4] for key in covered}), 180)
        for t, d, p, variant, arm, _ in covered:
            ref = (t, d, p, "primary", "std", 0)
            self.assertIn(ref, covered)
            self.assertIn((t, d, p, variant, "ps", 0), covered)
            streams = plan(t, d, p)[2]["std"]
            if streams[0] in ("grid", "controls"):
                for start, _ in streams[1]:
                    self.assertIn((*ref[:5], start), covered)

    def test_historical_seeds(self):
        a, _, streams = plan(4, 5, 3)
        self.assertEqual(
            memory_seed(a, streams, "std", 0), 21070105921462924345190650039293179663
        )
        a, _, streams = plan(4, 7, 3)
        self.assertEqual(
            memory_seed(a, streams, "std", 4000),
            288936423931012804494446955764432222738,
        )
        a, _, streams = plan(6, 7, 4)
        self.assertEqual(
            memory_seed(a, streams, "std", 39), [3034068730023903585, 6, 9, 4, 39]
        )
        self.assertEqual(
            memory_seed(a, streams, "std", 40), [4928154606231389065, 6, 9, 4, 0]
        )
        self.assertNotEqual(
            memory_seed(a, streams, "ps", 0, 999),
            memory_seed(a, streams, "std", 0, 999),
        )
        self.assertEqual(plan(11, 5, 3)[2]["ps"][-1], "T11_d5_both")
        with self.assertRaises(ValueError):
            plan(7, 5, 3, "Prior")

    def test_extra_controls(self):
        with (ROOT / "tests/replay/depth_extensions.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 260)
        for p, offset in [(4, 40), (5, 20)]:
            a, sizes, streams = plan(6, 7, p)
            selected = [r for r in rows if r["job"][2] == p]
            self.assertEqual(len(selected) + offset, sizes["std"] // BLOCK)
            for i, row in enumerate(selected):
                self.assertEqual(
                    row["seed"], memory_seed(a, streams, "std", i + offset)
                )
                self.assertEqual(row["n"], BLOCK)
                self.assertEqual(row["preps"], BLOCK * a["budget"])

    def test_coverage(self):
        expected = {
            "clifford": 90,
            "scout": 2,
            "hadamard": 21,
            "hadamard_repeat": 2,
            "phase_followup": 1,
            "gap": 162,
            "remaining": 70,
            "p03_d57": 20,
        }
        for name, size in expected.items():
            with self.subTest(study=name):
                self.assertEqual(
                    len(read(ROOT / "tests/replay" / (name + ".json"))), size
                )
        for name in ("remaining", "p03_d57"):
            plan_doc = read(ROOT / "data/circuits" / name / "plan.json")
            fixtures = read(ROOT / "tests/replay" / (name + ".json"))
            for r in plan_doc["jobs"]:
                if not (r["study"] in ("inject", "teleport") or r["w"] == 5):
                    continue
                for arm, shots in r["shots"].items():
                    self.assertEqual(
                        shots, plan_doc["unit"] * (r["hi"][arm] - r["lo"][arm])
                    )
                if r["index"] == 0 and r["id"].endswith("_0000"):
                    captured = fixtures[r["id"]]
                    self.assertEqual(
                        set(captured), {arm for arm, n in r["shots"].items() if n}
                    )
                    for batch in captured.values():
                        self.assertEqual(batch["n"], plan_doc["unit"])
        for row in table("gate_measurements.csv"):
            self.assertEqual(int(row["ps_draws"]) % BLOCK, 0)
            self.assertEqual(int(row["std_draws"]) % BLOCK, 0)
