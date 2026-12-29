import json
import math
import unittest
from pathlib import Path


class Research(unittest.TestCase):
    def test_plot(self):
        data = Path("overview.png").read_bytes()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(data.endswith(b"IEND\xaeB`\x82"))

    def test_notebook(self):
        doc = json.loads(Path("exploration.ipynb").read_text())
        self.assertEqual(doc["nbformat"], 4)
        cells = [c for c in doc["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 4)
        for cell in cells:
            compile("".join(cell["source"]), "exploration.ipynb", "exec")

    def test_extended_results(self):
        report = json.loads(Path("comparison.json").read_text())
        self.assertEqual(set(report), {"Random rows", "Unseen element sets"})
        for run in report.values():
            scores = run["scores"]
            self.assertEqual(set(scores), {"XGBoost", "Random forest", "PyTorch"})
            for mae, rmse, r2 in scores.values():
                self.assertTrue(all(map(math.isfinite, [mae, rmse, r2])))
                self.assertTrue(0 <= mae <= rmse and r2 <= 1)

    def test_checkpoint(self):
        for run in json.loads(Path("comparison.json").read_text()).values():
            log = run["network"]
            history = log["validation_rmse"]
            epoch = log["selected_epoch"]
            self.assertTrue(1 <= epoch <= len(history) <= 100)
            self.assertEqual(history[epoch - 1], min(history))
            self.assertTrue(len(history) == 100 or len(history) - epoch == 12)
