"""HTTP integration suite. Requires api-requirements.txt."""
import unittest
from fastapi.testclient import TestClient
from api import app


class API(unittest.TestCase):
    client = TestClient(app)

    def test_ready(self):
        self.assertEqual(self.client.get("/health").json()["elements"], 77)

    def test_features(self):
        self.assertEqual(len(self.client.post("/features", json={"formula":"MgB₂"}).json()), 81)

    def test_prediction(self):
        row = self.client.post("/predict", json={"formula": "MgB2"}).json()
        self.assertAlmostEqual(row["tc_kelvin"], 35.3728, places=2)
        self.assertTrue(row["interval_kelvin"][0] < row["tc_kelvin"] < row["interval_kelvin"][1])

    def test_unseen(self):
        self.assertTrue(self.client.post("/predict", json={"formula":"MgAuB2"}).json()["warnings"])

    def test_invalid(self):
        for formula in ["He", "Xx1", "B0", "O(", "H"*257]:
            self.assertEqual(self.client.post("/predict", json={"formula":formula}).status_code, 422)


    def test_archive(self):
        first = self.client.get("/materials").json()
        self.assertEqual(first["total"], 21263)
        self.assertEqual(len(first["rows"]), 20)
        self.assertNotEqual(first["rows"], self.client.get("/materials?page=2").json()["rows"])
        self.assertEqual(self.client.get("/materials?page=0").status_code, 422)
        self.assertEqual(self.client.get("/materials", params={"q": "' OR 1=1"}).json()["total"], 0)

    def test_research(self):
        data = self.client.get("/research").json()
        self.assertEqual(len(data["scores"]["Random rows"]), 7)
        self.assertEqual(len(data["study"]["mean_absolute_shap"]), 81)


if __name__ == "__main__":
    unittest.main()
