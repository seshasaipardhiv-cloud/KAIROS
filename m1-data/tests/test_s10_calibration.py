import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_model_cards as cmc
from witness_data.contract import load_npz_dict, validate_arrival_fields
from witness_data.predict.calibration import (
    calibrate_in_fold,
    emit_risk_arrival_fields,
    generate_model_card,
    split_conformal_risk_control,
)
from witness_data.predict.splits import whole_event_splits


class TestS10Calibration(unittest.TestCase):
    def test_in_fold_isotonic_and_platt_calibration(self) -> None:
        rng = np.random.Generator(np.random.PCG64(31))
        n = 400
        event_ids = np.repeat(np.array(["ev0", "ev1", "ev2", "ev3"]), n // 4)
        latent = rng.normal(0.0, 1.5, size=n)
        y = (rng.uniform(0.0, 1.0, size=n) < (1.0 / (1.0 + np.exp(-latent)))).astype(np.int32)
        # Deliberately miscalibrated probabilities (compressed toward 0.5)
        raw_prob = np.clip(0.5 + 0.25 * np.tanh(latent), 0.01, 0.99).astype(np.float32)
        folds = whole_event_splits(event_ids)

        for method in ("isotonic", "platt"):
            out = calibrate_in_fold(raw_prob, y, folds, method=method)
            self.assertEqual(out["cal_prob"].shape, (n,))
            self.assertGreaterEqual(float(out["cal_prob"].min()), 0.0)
            self.assertLessEqual(float(out["cal_prob"].max()), 1.0)
            self.assertFalse(np.isnan(out["cal_prob"]).any())
            self.assertIn("brier_before", out)
            self.assertIn("brier_after", out)
            self.assertIn("ece_before", out)
            self.assertIn("ece_after", out)
            self.assertTrue(out["in_fold"])

    def test_split_conformal_event_disjoint_and_reports_flagged_area(self) -> None:
        rng = np.random.Generator(np.random.PCG64(41))
        cal_y = rng.integers(0, 2, size=200).astype(np.int32)
        cal_p = np.clip(cal_y * 0.65 + rng.uniform(0.0, 0.35, size=200), 0.0, 1.0).astype(np.float32)
        cal_e = np.repeat(np.array(["ev_a", "ev_b"]), 100)

        te_y = rng.integers(0, 2, size=200).astype(np.int32)
        te_p = np.clip(te_y * 0.65 + rng.uniform(0.0, 0.35, size=200), 0.0, 1.0).astype(np.float32)
        te_e = np.repeat(np.array(["ev_c", "ev_d"]), 100)

        res = split_conformal_risk_control(cal_p, cal_y, cal_e, te_p, te_y, te_e, alpha=0.10)
        for k in ("alpha", "threshold", "miss_rate", "flagged_area_fraction", "n_cal_pos", "event_disjoint"):
            self.assertIn(k, res)
        self.assertTrue(res["event_disjoint"])
        self.assertGreaterEqual(res["miss_rate"], 0.0)
        self.assertLessEqual(res["miss_rate"], 1.0)
        self.assertGreaterEqual(res["flagged_area_fraction"], 0.0)
        self.assertLessEqual(res["flagged_area_fraction"], 1.0)

        # Overlapping event IDs MUST be rejected
        bad_te_e = te_e.copy()
        bad_te_e[0] = "ev_a"
        with self.assertRaises(ValueError):
            split_conformal_risk_control(cal_p, cal_y, cal_e, te_p, te_y, bad_te_e, alpha=0.10)

    def test_model_card_generation_and_no_guarantee_grep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            card_path = generate_model_card(
                out_path=Path(td) / "test_model_card.md",
                model_name="gradient_boosting_simulated_demo",
                metrics={"pr_auc": 0.88, "brier_before": 0.14, "brier_after": 0.11, "ece_before": 0.09, "ece_after": 0.04},
                conformal={"alpha": 0.10, "threshold": 0.32, "miss_rate": 0.08, "flagged_area_fraction": 0.42},
                tag="simulated",
                calibration_method="isotonic",
                feature_names=["slope_rad", "vpd_kpa", "fuel_load_kgm2"],
            )
            self.assertTrue(card_path.is_file())
            self.assertEqual(cmc.scan_paths([card_path]), [])

            # Deliberate violation MUST be caught by grep check
            bad_card = Path(td) / "bad_card.md"
            bad_card.write_text("This model provides a 90% guarantee of recall.\n", encoding="utf-8")
            violations = cmc.scan_paths([bad_card])
            self.assertGreater(len(violations), 0)

    def test_emit_arrival_fields_compatible_risk_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            burn_prob = np.linspace(0.0, 1.0, 24 * 30, dtype=np.float32).reshape(24, 30)
            out = emit_risk_arrival_fields(
                out_dir=td,
                burn_prob=burn_prob,
                model_name="gradient_boosting",
                calibration_method="platt",
                tag="derived",
            )
            arrs = load_npz_dict(out["npz_path"])
            self.assertEqual(validate_arrival_fields(arrs, expected_shape=(24, 30)), [])
            np.testing.assert_allclose(arrs["burn_prob"], burn_prob)
            self.assertTrue(np.all(np.isinf(arrs["p50_min"])))
            meta = json.loads(Path(out["meta_path"]).read_text(encoding="utf-8"))
            self.assertEqual(meta["tag"], "derived")
            self.assertEqual(meta["calibration_method"], "platt")


if __name__ == "__main__":
    unittest.main()
