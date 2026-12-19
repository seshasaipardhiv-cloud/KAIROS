import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from witness_data.contract import (
    LANDSCAPE_SPEC,
    WEATHER_SPEC,
    load_npz_dict,
    validate_landscape,
    validate_meta,
    validate_scenario,
    validate_weather,
)
from witness_data.hashing import sha256_file
import make_synthetic as ms


class TestS1Synthetic(unittest.TestCase):
    def test_deterministic_byte_identical_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            out1 = ms.make_synthetic(seed=42, rows=24, cols=30, cell_m=45.0, dt_min=12.0, duration_steps=32, out_dir=td1)
            out2 = ms.make_synthetic(seed=42, rows=24, cols=30, cell_m=45.0, dt_min=12.0, duration_steps=32, out_dir=td2)
            for fname in ("Landscape.npz", "landscape_meta.json", "Weather.npz", "weather_meta.json", "Scenario.json"):
                h1 = sha256_file(Path(td1) / fname)
                h2 = sha256_file(Path(td2) / fname)
                self.assertEqual(h1, h2, f"Non-deterministic output for {fname}")
            self.assertEqual(out1["landscape_path"].name, out2["landscape_path"].name)

    def test_different_seed_produces_different_data(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            ms.make_synthetic(seed=1, rows=20, cols=20, cell_m=50.0, dt_min=15.0, duration_steps=16, out_dir=td1)
            ms.make_synthetic(seed=2, rows=20, cols=20, cell_m=50.0, dt_min=15.0, duration_steps=16, out_dir=td2)
            l1 = load_npz_dict(Path(td1) / "Landscape.npz")
            l2 = load_npz_dict(Path(td2) / "Landscape.npz")
            self.assertFalse(np.array_equal(l1["elevation_m"], l2["elevation_m"]))

    def test_clean_output_validates_against_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ms.make_synthetic(seed=99, rows=32, cols=40, cell_m=75.0, dt_min=15.0, duration_steps=48, out_dir=td)
            land = load_npz_dict(Path(td) / "Landscape.npz")
            l_meta = json.loads((Path(td) / "landscape_meta.json").read_text(encoding="utf-8"))
            wea = load_npz_dict(Path(td) / "Weather.npz")
            w_meta = json.loads((Path(td) / "weather_meta.json").read_text(encoding="utf-8"))
            scen = json.loads((Path(td) / "Scenario.json").read_text(encoding="utf-8"))

            self.assertEqual(validate_landscape(land, expected_shape=(32, 40)), [])
            self.assertEqual(validate_meta(l_meta, list(LANDSCAPE_SPEC.keys())), [])
            self.assertEqual(validate_weather(wea, expected_dt_min=15.0), [])
            self.assertEqual(validate_meta(w_meta, list(WEATHER_SPEC.keys())), [])
            self.assertEqual(validate_scenario(scen), [])

            # Check realistic features exist: ridges, patchy fuels, roads, water, wind shift
            self.assertGreater(float(land["elevation_m"].max() - land["elevation_m"].min()), 10.0)
            self.assertGreaterEqual(len(np.unique(land["fuel_id"])), 4)
            self.assertGreater(int(land["road_mask"].sum()), 0)
            self.assertGreater(int(land["water_mask"].sum()), 0)
            self.assertGreater(float(np.ptp(wea["wind_to_deg"])), 30.0)
            self.assertGreater(float(np.ptp(wea["temp_c"])), 2.0)
            for meta in (l_meta, w_meta):
                for entry in meta.values():
                    self.assertEqual(entry["tag"], "simulated")

    def test_defect_injection_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = ms.make_synthetic(
                seed=7,
                rows=28,
                cols=32,
                cell_m=50.0,
                dt_min=15.0,
                duration_steps=64,
                out_dir=td,
                defects={
                    "sentinels": True,
                    "duplicates": True,
                    "unit_errors": True,
                    "wind_from": True,
                    "time_gaps": True,
                    "mixed_crs_res": True,
                    "missing_layers": True,
                },
            )
            defect_log = json.loads((Path(td) / "defects_injected.json").read_text(encoding="utf-8"))
            for key in ("sentinels", "duplicates", "unit_errors", "wind_from", "time_gaps", "mixed_crs_res", "missing_layers"):
                self.assertIn(key, defect_log["enabled_defects"])
            # Check raw defect CSV has duplicates, -9999 sentinels, and unit-corrupted columns
            raw_csv = Path(td) / "raw_weather.csv"
            self.assertTrue(raw_csv.is_file())
            text = raw_csv.read_text(encoding="utf-8")
            self.assertIn("-9999", text)
            self.assertIn("wind_from_deg", text)
            # Check mixed CRS/res sidecar and missing layers file exist
            self.assertTrue((Path(td) / "raw_elevation_coarse.npy").is_file())
            self.assertTrue((Path(td) / "raw_elevation_coarse.meta.json").is_file())
            meta = json.loads((Path(td) / "raw_elevation_coarse.meta.json").read_text(encoding="utf-8"))
            self.assertNotEqual(meta["crs"], "EPSG:32610")
            self.assertGreater(meta["res_m"], 50.0)
            self.assertIn("m_dead", defect_log["missing_layers"])
            self.assertTrue(res["defects_manifest"].is_file())


if __name__ == "__main__":
    unittest.main()
