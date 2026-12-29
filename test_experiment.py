"""Offline checks for the grouped study and its saved results."""
import json
import unittest
from pathlib import Path

from experiment import radius


class Calibration(unittest.TestCase):
    def test_group_maximum(self):
        self.assertEqual(radius([1, 8, 3, 5], ["a", "a", "b", "c"], .5), 5)

    def test_corrected_rank(self):
        self.assertEqual(radius(range(10), range(10)), 9)

    def test_invalid_samples(self):
        for errors in ([1], [float("nan")], [-2], []):
            with self.assertRaises(ValueError):
                radius(errors, range(len(errors)))
        with self.assertRaises(ValueError):
            radius(range(20), range(19))


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path("experiment.json").read_text())

    def test_selection(self):
        trials = self.data["trials"]
        self.assertEqual(len(trials), 8)
        for trial in trials:
            self.assertEqual(len(trial["folds"]), 3)
            self.assertAlmostEqual(trial["mean"], sum(trial["folds"]) / 3)
        self.assertEqual(min(t["mean"] for t in trials), trials[self.data["best"]]["mean"])

    def test_partitions(self):
        sizes = self.data["sizes"]
        self.assertEqual(sizes["test"], [3956, 673])
        self.assertEqual(sum(v[0] for v in sizes.values()), 21263)
        self.assertEqual(sum(v[1] for v in sizes.values()), 3365)

    def test_intervals(self):
        e = self.data["evaluation"]
        self.assertGreater(e["radius"], 0)
        for key in ["row_coverage", "group_coverage"]:
            self.assertTrue(0 <= e[key] <= 1)

    def test_explanations(self):
        shap = self.data["mean_absolute_shap"]
        self.assertEqual(len(shap), 81)
        self.assertGreaterEqual(min(shap.values()), 0)
        self.assertLessEqual(self.data["max_reconstruction_error"], .002)
        self.assertEqual(len(self.data["families"]), 8)
        for family in self.data["families"].values():
            self.assertEqual(len(family["permutation"]), 5)

    def test_curve(self):
        curve = self.data["learning_curve"]
        self.assertEqual(len(curve), 4)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(curve, curve[1:])))
        self.assertEqual(curve[-1][0], self.data["sizes"]["fit"][0])
        self.assertAlmostEqual(curve[-1][2], self.data["evaluation"]["rmse"])
