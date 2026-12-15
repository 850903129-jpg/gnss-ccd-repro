"""Fast contract tests; run the full numerical check with ``python reproduce.py``.

Tests that need the derived feature caches are skipped when the external data
directory is absent, so the suite still passes on a clean clone.
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from t1repro import dataset
from t1repro.constants import (
    DATA, DATA_LAYOUT, DATA_MANIFEST, EXPECTED_DIR, FEATURE_NAMES, SCENES,
)
from t1repro.evaluate import first_delay
from t1repro.features import load_model, sigmoid

DATA_READY = not dataset.problems()


class LayoutContractTests(unittest.TestCase):
    def test_missing_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            found = dataset.problems(Path(tmp) / "absent")
        self.assertEqual(len(found), 1)
        self.assertIn("data directory not found", found[0])

    def test_incomplete_layout_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in DATA_LAYOUT:
                (root / name).mkdir()
            found = dataset.problems(root)
        self.assertEqual(len(found), 3)
        self.assertTrue(all("expected" in item for item in found))

    def test_require_data_message_is_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                dataset.require_data(Path(tmp) / "absent")
        self.assertIn("T1REPRO_DATA", str(caught.exception))
        self.assertIn("DATA_MANIFEST.json", str(caught.exception))

    def test_manifest_is_published_without_data(self):
        self.assertTrue(DATA_MANIFEST.is_file())
        with open(DATA_MANIFEST, encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["file_count"], 27)
        self.assertTrue(all(item["sha256"] for item in manifest["files"]))
        self.assertTrue(all(item["path"].startswith("data/") for item in manifest["files"]))


class ReproductionContractTests(unittest.TestCase):
    def test_feature_and_model_contract(self):
        self.assertEqual(len(FEATURE_NAMES), 28)
        self.assertEqual(len(set(FEATURE_NAMES)), 28)
        for tag in ("5s", "1s"):
            model = load_model(tag)
            self.assertEqual(len(model["coef"]), 28)
            self.assertTrue(all(math.isfinite(x) for x in model["coef"]))
            self.assertTrue(math.isfinite(model["intercept"]))

    def test_sigmoid_is_stable(self):
        values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        np.testing.assert_allclose(values, [0.0, 0.5, 1.0])

    def test_first_alarm_requires_persistence(self):
        tw = np.array([100.0, 101.0, 102.0, 103.0])
        score = np.array([2.0, 0.0, 2.0, 2.0])
        self.assertEqual(first_delay(tw, score, 1.0, onset=100.0), 2.0)
        self.assertIsNone(first_delay(tw, score, 1.0, onset=103.0))

    def test_frozen_headline_claims(self):
        with open(EXPECTED_DIR / "summary.json", encoding="utf-8") as f:
            summary = json.load(f)
        deploy = summary["deploy_5s"]
        self.assertEqual(deploy["or3_reported"], 6)
        self.assertEqual(deploy["or3_total"], len(SCENES))
        self.assertAlmostEqual(deploy["or3_worst_delay_s"], 16.518997192382812)
        self.assertAlmostEqual(deploy["or3_online_available_delay_s"], 20.018997192382812)
        self.assertAlmostEqual(deploy["or3_fold_ds8_delay_s"]["cleanStatic"], 51.51899719238281)
        for held in ("ds1", "ds2", "ds3", "ds4"):
            self.assertAlmostEqual(deploy["or3_fold_ds8_delay_s"][held], 16.518997192382812)
        nominal = summary["nominal_5pct"]
        self.assertAlmostEqual(nominal["or3_worst_delay_s"], 7.5189971923828125)
        self.assertAlmostEqual(nominal["or3_static_control_far"], 0.15)


@unittest.skipUnless(DATA_READY, f"external data directory not available: {DATA}")
class DataContractTests(unittest.TestCase):
    def test_data_checksums_and_schemas(self):
        from t1repro.manifest import check_manifest
        self.assertEqual(check_manifest(), 27)


if __name__ == "__main__":
    unittest.main()