import gzip
import hashlib
import json
from pathlib import Path
import unittest

from chemistry import FEATURES, parse, vector


class Chemistry(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(parse("Ca(OH)₂"), {"Ca": 1, "O": 2, "H": 2})
        self.assertEqual(parse("Ba(Fe0.9Co0.1)2As2")["Fe"], 1.8)

    def test_repeated(self):
        self.assertEqual(parse("CuO(CuO)2"), {"Cu": 3, "O": 3})

    def test_invalid(self):
        for formula in ["", "()", "Ba(", "O)", "He", "Xx", "B0", "2Cu", "B-1",
                        "Cu2.", "O1.2.3", "B"*257, "("*13+"B"+")"*13]:
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                parse(formula)

    def test_invariance(self):
        self.assertEqual(vector(parse("MgB2")), vector(parse("B4Mg2")))

    def test_reference(self):
        row = vector(parse("Ba0.2La1.8Cu1O4"))
        self.assertEqual(len(row), 81)
        self.assertEqual(len(set(FEATURES)), 81)
        self.assertAlmostEqual(row[1], 88.944468, places=5)
        self.assertAlmostEqual(row[8], 31.794921, places=5)

    def test_artifact(self):
        meta = json.loads(Path("predictor.json").read_text())
        raw = gzip.decompress(Path("predictor.ubj.gz").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])
        self.assertEqual(meta["formula_mismatches"], [])
        self.assertEqual(len(meta["systems"]), 2153)
