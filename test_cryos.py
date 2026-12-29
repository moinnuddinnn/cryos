import json
import unittest
from pathlib import Path
from train import system


class Benchmark(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(system({"Mg": 1, "B": 2, "C": 0}), "B-Mg")
        self.assertEqual(system({"B": 1, "Mg": 2}), "B-Mg")

    def test_report(self):
        metrics = json.loads(Path("metrics.json").read_text())
        self.assertEqual(metrics["Unseen element sets"]["shared"], 0)
        for split in metrics.values():
            self.assertEqual(split["train"] + split["test"], 21263)
            self.assertEqual(set(split["scores"]), {"ANN", "Ridge", "Mean", "Boosting"})
            for mae, rmse, r2 in split["scores"].values():
                self.assertTrue(0 <= mae <= rmse and r2 <= 1)

    def test_dashboard(self):
        page = Path("CRYOS.html").read_text()
        self.assertIn("Explore held-out measurements", page)
        self.assertNotIn("__DATA__", page)


class Audit(unittest.TestCase):
    def test_proportions(self):
        from audit import composition
        self.assertEqual(composition({"B": 2, "Mg": 1}), composition({"Mg": 2, "B": 4}))
        self.assertNotEqual(composition({"B": 1, "Mg": 1}), composition({"B": 2, "Mg": 1}))

    def test_invalid_composition(self):
        from audit import composition
        for value in (-1, 0, float("nan")):
            with self.assertRaises(ValueError):
                composition({"B": value})

    def test_leakage(self):
        from train import partition
        self.assertEqual(partition([0], [1], ["A", "A"], False), {"A"})
        self.assertFalse(partition([0], [1], ["A", "B"], True))
        with self.assertRaises(ValueError):
            partition([0], [1], ["A", "A"], True)

    def test_bad_rows(self):
        from train import partition
        for indices in ([0], [1, 1], [2], []):
            with self.assertRaises(ValueError):
                partition([0], indices, ["A", "B"], False)

    def test_errors(self):
        from audit import errors
        self.assertEqual(errors([{"actual": 5, "model": 2}], "model"), [3]*4)
        with self.assertRaises(ValueError):
            errors([{"actual": 1, "model": float("nan")}], "model")

    def test_recompute_dashboard(self):
        from audit import dashboard
        self.assertEqual(len(dashboard()), 2)
