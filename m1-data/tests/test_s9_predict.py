import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import make_synthetic as ms
from witness_data.contract import load_npz_dict
from witness_data.predict.features import assert_no_leakage, build_feature_matrix
from witness_data.predict.models import (
    physics_hazard_index,
    train_and_evaluate_cv,
)
from witness_data.predict.splits import (
    forward_chaining_splits,
    spatial_block_splits,
    whole_event_splits,
)


def _make_sample_dataset(seed: int = 11, rows: int = 32, cols: int = 32, cell_m: float = 60.0):
    with tempfile.TemporaryDirectory() as td:
        ms.make_synthetic(seed=seed, rows=rows, cols=cols, cell_m=cell_m, dt_min=15.0, duration_steps=20, out_dir=td)
        land = load_npz_dict(Path(td) / "Landscape.npz")
        wea = load_npz_dict(Path(td) / "Weather.npz")
    return land, wea


class TestS9Predict(unittest.TestCase):
    def test_features_complete_and_no_raw_coords(self) -> None:
        land, wea = _make_sample_dataset()
        X, names, meta = build_feature_matrix(land, wea, cell_m=60.0, weather_step=5, cutoff_step=10)
        self.assertEqual(X.shape[0], 32 * 32)
        self.assertEqual(X.shape[1], len(names))
        expected = {
            "slope_rad",
            "aspect_sin",
            "aspect_cos",
            "tpi",
            "wind_slope_alignment",
            "vpd_kpa",
            "dryness",
            "fuel_load_kgm2",
            "canopy_cover",
            "dist_road_m",
            "dist_water_m",
            "dist_asset_m",
            "fuel_load_ctx3",
            "fuel_load_ctx7",
            "slope_ctx3",
            "slope_ctx7",
        }
        self.assertTrue(expected.issubset(set(names)))
        assert_no_leakage(names, meta)

        # Future weather step MUST trigger leakage error
        with self.assertRaises(ValueError):
            build_feature_matrix(land, wea, cell_m=60.0, weather_step=15, cutoff_step=10)

        # Coordinate names MUST fail leakage assertion
        with self.assertRaises(ValueError):
            assert_no_leakage(names + ["row"], meta)
        with self.assertRaises(ValueError):
            assert_no_leakage(names + ["x"], meta)
        with self.assertRaises(ValueError):
            assert_no_leakage(names + ["lat"], meta)

        # Feature values must be invariant to using different future weather steps (> weather_step)
        wea_mod = {k: v.copy() for k, v in wea.items()}
        wea_mod["temp_c"][12:] += 30.0
        wea_mod["wind_speed_ms"][12:] = 45.0
        X2, _, _ = build_feature_matrix(land, wea_mod, cell_m=60.0, weather_step=5, cutoff_step=10)
        np.testing.assert_allclose(X, X2, rtol=0.0, atol=0.0)

    def test_splits_spatial_block_event_and_forward_chaining(self) -> None:
        folds_sp = spatial_block_splits((32, 32), block_rows=16, block_cols=16)
        self.assertEqual(len(folds_sp), 4)  # 2x2 grid of 16x16 blocks
        for tr, va in folds_sp:
            self.assertEqual(set(tr.tolist()) & set(va.tolist()), set())
            self.assertGreater(tr.size, 0)
            self.assertGreater(va.size, 0)

        event_ids = np.array(["e0", "e0", "e1", "e1", "e2", "e2"])
        folds_ev = whole_event_splits(event_ids)
        self.assertEqual(len(folds_ev), 3)
        for tr, va in folds_ev:
            self.assertEqual(set(event_ids[tr]) & set(event_ids[va]), set())

        times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        folds_fc = forward_chaining_splits(times, n_splits=3)
        self.assertGreaterEqual(len(folds_fc), 2)
        for tr, va in folds_fc:
            self.assertLess(float(times[tr].max()), float(times[va].min()))

    def test_models_in_fold_and_fallback_uncalibrated(self) -> None:
        land, wea = _make_sample_dataset(seed=21, rows=32, cols=32)
        X, names, meta = build_feature_matrix(land, wea, cell_m=60.0, weather_step=4, cutoff_step=8)
        # Inject a couple of NaNs to verify in-fold imputation works cleanly
        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        X_nan[100, 3] = np.nan

        hazard, h_meta = physics_hazard_index(land, wea, weather_step=4)
        self.assertEqual(hazard.shape, (32, 32))
        self.assertFalse(h_meta["calibrated"])
        self.assertEqual(h_meta["label"], "uncalibrated")

        # Synthetic binary target correlated with hazard index (explicitly tagged simulated)
        rng = np.random.Generator(np.random.PCG64(21))
        y = (hazard.ravel() + rng.normal(0.0, 0.03, size=hazard.size) > float(np.median(hazard))).astype(np.int32)
        folds = spatial_block_splits((32, 32), block_rows=16, block_cols=16)
        res = train_and_evaluate_cv(X_nan, y, folds, feature_names=names, feature_meta=meta, seed=21)
        for mkey in ("logistic_baseline", "gradient_boosting"):
            self.assertIn(mkey, res["models"])
            self.assertEqual(res["models"][mkey]["oof_prob"].shape, (32 * 32,))
            self.assertFalse(np.isnan(res["models"][mkey]["oof_prob"]).any())
            self.assertGreater(res["models"][mkey]["pr_auc"], 0.65)
        self.assertEqual(res["fallback_info"]["label"], "uncalibrated")
        self.assertTrue(res["in_fold_preprocessing"])


if __name__ == "__main__":
    unittest.main()
