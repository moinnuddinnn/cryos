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
