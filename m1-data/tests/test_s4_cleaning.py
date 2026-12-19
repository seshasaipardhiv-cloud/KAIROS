import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.cleaning import (
    circular_interp_deg,
    clean_landscape,
    clean_weather_rows,
    regrid_area_weighted,
    regrid_land_cover_fractional,
    spread_precipitation,
)
from witness_data.contract import validate_landscape, validate_weather


class TestS4Cleaning(unittest.TestCase):
    def test_from_north_wind_yields_180_and_circular_interp_wraps(self) -> None:
        rows = [
            {"t_min": "0", "wind_kmh": "36.0", "wind_from_deg": "0.0", "temp_f": "68.0", "rh_frac": "0.40", "precip_mm": "0.0"},
            {"t_min": "15", "wind_kmh": "36.0", "wind_from_deg": "0.0", "temp_f": "68.0", "rh_frac": "0.40", "precip_mm": "0.0"},
        ]
        wea, log, flags = clean_weather_rows(rows, dt_min=15.0)
        np.testing.assert_allclose(wea["wind_to_deg"], np.array([180.0, 180.0], dtype=np.float32), atol=1e-4)
        np.testing.assert_allclose(wea["wind_speed_ms"], np.array([10.0, 10.0], dtype=np.float32), atol=1e-4)
        np.testing.assert_allclose(wea["temp_c"], np.array([20.0, 20.0], dtype=np.float32), atol=1e-4)
        np.testing.assert_allclose(wea["rh_pct"], np.array([40.0, 40.0], dtype=np.float32), atol=1e-4)
        self.assertEqual(log["wind_convention_converted"], True)
        self.assertEqual(validate_weather(wea, expected_dt_min=15.0), [])
        self.assertEqual(int(flags["imputed_long"].sum()), 0)

        # Circular interpolation from 350 to 10 passes through 0 (north), NOT 180 (south)
        t_obs = np.array([0.0, 30.0])
        d_obs = np.array([350.0, 10.0])
        d_interp = circular_interp_deg(t_obs, d_obs, np.array([0.0, 15.0, 30.0]))
        self.assertAlmostEqual(float(d_interp[1]) % 360.0, 0.0, places=3)

    def test_sentinels_duplicates_clipping_and_gap_rules(self) -> None:
        dt_min = 30.0
        # Build 48 steps (24h) with short (<=1h), medium (1-6h), and long (>6h) gaps
        rows = []
        for i in range(48):
            t = i * dt_min
            # Short gap at step 4 (30 min = 0.5h)
            if i == 4:
                continue
            # Medium gap at steps 12..15 (4 steps * 30m = 2h missing -> gap span 2.5h)
            if 12 <= i <= 15:
                continue
            # Long gap at steps 24..37 (14 steps * 30m = 7h missing -> >6h -> imputed_long)
            if 24 <= i <= 37:
                continue
            temp = 20.0 + 5.0 * np.sin(2.0 * np.pi * (t / 60.0) / 24.0)
            rh = 50.0
            spd = 6.0
            if i == 2:
                temp = -9999.0  # sentinel -> NaN -> filled
            if i == 8:
                rh = 140.0  # out of physical range -> clipped to 100
                spd = 80.0  # clipped to 50 m/s
            rows.append(
                {
                    "t_min": str(t),
                    "wind_speed_ms": str(spd),
                    "wind_to_deg": str((i * 7.0) % 360.0),
                    "temp_c": str(temp),
                    "rh_pct": str(rh),
                    "precip_mm": "4.0" if i == 16 else "0.0",
                }
            )
        # Exact duplicate of row 0
        rows.insert(1, dict(rows[0]))
        # Keyed conflicting duplicate for step 6 (implausible rh=999 vs plausible rh=50)
        dup_conflict = dict(next(r for r in rows if float(r["t_min"]) == 6 * dt_min))
        dup_conflict["rh_pct"] = "999.0"
        rows.append(dup_conflict)

        wea, log, flags = clean_weather_rows(rows, dt_min=dt_min)
        # Zero NaNs anywhere
        for k, arr in wea.items():
            self.assertFalse(np.isnan(arr).any(), f"NaN remains in {k}")
        self.assertEqual(validate_weather(wea, expected_dt_min=dt_min), [])
        self.assertGreaterEqual(log["exact_duplicates_dropped"], 1)
        self.assertGreaterEqual(log["keyed_conflicts_resolved"], 1)
        self.assertGreaterEqual(log["sentinels_replaced"], 1)
        self.assertLessEqual(float(wea["rh_pct"].max()), 100.0)
        self.assertLessEqual(float(wea["wind_speed_ms"].max()), 50.0)
        # Long gap MUST be flagged imputed_long
        self.assertTrue(bool(flags["imputed_long"][28]))
        # Short gap MUST be flagged linear
        self.assertEqual(flags["gap_method"][4], "linear")
        # Medium gap MUST be flagged diurnal
        self.assertEqual(flags["gap_method"][13], "diurnal")
        # Precipitation conserved by spreading across gap steps 12..16 (total = 4.0 mm)
        self.assertAlmostEqual(float(np.sum(wea["precip_mm"][12:17])), 4.0, places=4)
        self.assertAlmostEqual(float(wea["precip_mm"][13]), 0.8, places=4)

    def test_precipitation_spread_not_interpolated(self) -> None:
        arr = np.array([0.0, np.nan, np.nan, np.nan, 4.0, 0.0], dtype=np.float64)
        out = spread_precipitation(arr)
        self.assertFalse(np.isnan(out).any())
        self.assertAlmostEqual(float(out.sum()), 4.0, places=6)
        # Spread uniformly over indices 1..4 (4 steps) => 1.0 each (not linear 1,2,3,4!)
        np.testing.assert_allclose(out[1:5], np.array([1.0, 1.0, 1.0, 1.0]), atol=1e-6)

    def test_regrid_area_weighted_fractional_lc_and_horn_recompute(self) -> None:
        # Fine 4x4 grid at 25m -> coarse 2x2 grid at 50m
        src = np.array(
            [
                [10.0, 10.0, 20.0, 20.0],
                [10.0, 10.0, 20.0, 20.0],
                [30.0, 30.0, 40.0, 40.0],
                [30.0, 30.0, 40.0, 40.0],
            ],
            dtype=np.float64,
        )
        dst = regrid_area_weighted(src, src_res_m=25.0, dst_shape=(2, 2), dst_res_m=50.0)
        np.testing.assert_allclose(dst, np.array([[10.0, 20.0], [30.0, 40.0]]), atol=1e-6)

        # Fractional land-cover composition
        lc = np.array(
            [
                [1, 1, 2, 2],
                [1, 3, 2, 2],
                [3, 3, 1, 1],
                [3, 3, 1, 2],
            ],
            dtype=np.int16,
        )
        dominant, fracs = regrid_land_cover_fractional(lc, src_res_m=25.0, dst_shape=(2, 2), dst_res_m=50.0)
        self.assertEqual(int(dominant[0, 0]), 1)  # 3/4 grass
        self.assertAlmostEqual(float(fracs[1][0, 0]), 0.75, places=6)
        self.assertAlmostEqual(float(fracs[3][0, 0]), 0.25, places=6)
        total_frac = sum(fracs.values())
        np.testing.assert_allclose(total_frac, np.ones((2, 2)), atol=1e-6)

        # clean_landscape produces zero NaNs, clipped slope <= 85 deg, recomputed Horn slope/aspect
        raw_land = {
            "elevation_m": np.linspace(100.0, 500.0, 16, dtype=np.float32).reshape(4, 4),
            "slope_rad": np.full((4, 4), 200.0, dtype=np.float32),  # bad slope in % -> recomputed anyway!
            "aspect_rad": np.zeros((4, 4), dtype=np.float32),
            "fuel_id": lc,
            "fuel_load_kgm2": np.ones((4, 4), dtype=np.float32),
            "canopy_cover": np.full((4, 4), 0.4, dtype=np.float32),
            "m_dead": np.full((4, 4), 0.12, dtype=np.float32),
            "road_mask": np.zeros((4, 4), dtype=np.uint8),
            "water_mask": np.zeros((4, 4), dtype=np.uint8),
            "valid_mask": np.ones((4, 4), dtype=np.uint8),
            "asset_value": np.ones((4, 4), dtype=np.float32),
            "trust": np.ones((4, 4), dtype=np.float32),
        }
        raw_land["elevation_m"][0, 0] = -9999.0
        cleaned, lc_fracs, aspect_stats, log = clean_landscape(
            raw_land,
            src_res_m=25.0,
            dst_shape=(2, 2),
            dst_res_m=50.0,
        )
        self.assertEqual(validate_landscape(cleaned, expected_shape=(2, 2)), [])
        self.assertLessEqual(float(cleaned["slope_rad"].max()), float(np.deg2rad(85.0)) + 1e-5)
        self.assertIn("circular_mean_rad", aspect_stats)
        self.assertIn("resultant_length", aspect_stats)
        self.assertGreaterEqual(log["sentinels_replaced"], 1)
        np.testing.assert_allclose(sum(lc_fracs.values()), np.ones((2, 2)), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
