import csv
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_model_cards as cmc
import run_pipeline as rp
import run_predict as rpr
import verify_no_network as vnn
from witness_data.audit import audit_directory
from witness_data.cleaning import clean_landscape, clean_weather_rows
from witness_data.contract import ContractViolationError, Observation, validate_observation
from witness_data.events.loaders import EventRecord, load_event_dataset, make_synthetic_event_standins
from witness_data.events.scoring import score_event_track_a, split_events_forward_in_time
from witness_data.loaders.netcdf_loader import read_netcdf, write_netcdf
from witness_data.loaders.schema_match import SchemaMatchError, SchemaMatcher
from witness_data.obs.operators import observe
from witness_data.predict.calibration import split_conformal_risk_control
from witness_data.predict.features import assert_no_leakage
from witness_data.provenance import ProvenanceStore
from witness_data.report import TRACEABILITY_ROWS
from witness_data.synthetic import make_synthetic


class TestRegressions(unittest.TestCase):
    def test_schema_match_word_boundary_and_duplicate_canonical(self) -> None:
        sm = SchemaMatcher.from_yaml()
        self.assertIsNone(sm.score_name("wind_dir_total").unit_hint)
        with self.assertRaises(SchemaMatchError):
            sm.match_columns(["wind_from_deg", "wind_to_deg"])

    def test_cleaning_all_sentinel_tmin_and_gap_boundaries_and_warnings(self) -> None:
        with self.assertRaises(ValueError):
            clean_weather_rows(
                [{"t_min": "-9999", "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"}],
                dt_min=15.0,
            )

        # Sentinel inside present row updates merged gap_method (never stays 'observed')
        rows = [
            {"t_min": "0", "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
            {"t_min": "15", "temp_c": "-9999", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
            {"t_min": "30", "temp_c": "22", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
        ]
        _, _, fl = clean_weather_rows(rows, dt_min=15.0)
        self.assertEqual(fl["gap_method"][1], "linear")
        self.assertEqual(fl["per_field_gap_method"]["temp_c"][1], "linear")

        # Off-grid row logged cleanly
        rows_off = [
            {"t_min": "0", "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
            {"t_min": "7", "temp_c": "25", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
            {"t_min": "15", "temp_c": "22", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
        ]
        _, log_off, _ = clean_weather_rows(rows_off, dt_min=15.0)
        self.assertEqual(log_off["off_grid_rows_dropped"], 1)
        self.assertEqual(log_off["off_grid_timestamps"], [7.0])

        # Interior 4 missing steps at dt_min=15 spans 75 min (>60) -> diurnal
        rows_gap = [
            {"t_min": str(i * 15), "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"}
            for i in range(12)
            if not (1 <= i <= 4)
        ]
        _, _, fl_gap = clean_weather_rows(rows_gap, dt_min=15.0)
        self.assertEqual(fl_gap["gap_method"][1:5], ["diurnal"] * 4)

        # All-sentinel slope_rad produces no All-NaN RuntimeWarning
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            clean_landscape(
                {"elevation_m": np.ones((4, 4), np.float32) * 100.0, "slope_rad": np.full((4, 4), -9999.0, np.float32)},
                src_res_m=50.0,
                dst_shape=(4, 4),
                dst_res_m=50.0,
            )
            self.assertEqual([w for w in wlist if "All-NaN" in str(w.message)], [])

    def test_audit_no_double_count_and_sentinel_tmin_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            raw.mkdir()
            (raw / "w.csv").write_text("t_min,temp_c\n0,20\n0,20\n-9999,21\n15,22\n", encoding="utf-8")
            audit_directory(raw, Path(td) / "out", expected_dt_min=15.0)
            with (Path(td) / "out" / "inventory.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            t_row = next(r for r in rows if r["layer"] == "t_min")
            self.assertEqual(int(t_row["duplicates"]), 1)
            self.assertEqual(t_row["time_range"], "0..15")
            self.assertEqual(t_row["dtypes"], "int64")
            self.assertNotIn("time_gap_max", t_row["issues"])

    def test_provenance_no_int32_overflow_and_override_bounds(self) -> None:
        with ProvenanceStore(":memory:") as st:
            st.register_layer("big", "s", 10.0, "EPSG:32610", "2026-01-01T00:00:00Z", "ok", "simulated", "abc")
            st.conn.execute("INSERT INTO cell_lineage VALUES ('big', 3000, 1, 'big', 'ref', 1.0, 'm', 'ok', 'simulated', 'abc')")
            summary = st.layer_summary()
            self.assertEqual(summary[0]["tracked_cells"], 1)
            with self.assertRaises(IndexError):
                st.register_grid_cell_lineage(
                    "big", np.zeros((2, 2), np.float32), "big", "ref", "m", "ok", "simulated", "abc", overrides={(5, 0): ("x", "y")}
                )

    def test_validate_observation_strict_checks(self) -> None:
        bad_cases = [
            Observation("s", 0.0, -1.0, 100.0, np.ones((1, 1), np.uint8), np.zeros((1, 1), np.float32), np.ones((1, 1), np.float32)),
            Observation("s", 0.0, 0.0, -5.0, np.ones((1, 1), np.uint8), np.zeros((1, 1), np.float32), np.ones((1, 1), np.float32)),
            Observation("s", 0.0, 0.0, 100.0, np.array([[9]], np.uint8), np.zeros((1, 1), np.float32), np.ones((1, 1), np.float32)),
            Observation("s", 0.0, 0.0, 100.0, np.ones((1, 1), np.uint8), np.zeros((1, 1), np.float32), np.array([[np.nan]], np.float32)),
            Observation("s", 0.0, 0.0, 100.0, np.ones((1, 1), np.uint8), np.array([[np.nan]], np.float32), np.ones((1, 1), np.float32)),
        ]
        for obs in bad_cases:
            with self.assertRaises(ContractViolationError):
                validate_observation(obs)

    def test_obs_external_cloud_mask_shape_and_quality_filtering(self) -> None:
        with self.assertRaises(ValueError):
            observe(
                np.zeros((8, 8), dtype=bool),
                0.0,
                {"name": "x", "footprint_m": 100.0},
                cell_m=50.0,
                external_cloud_mask=np.zeros((1, 1), dtype=bool),
            )
        # With high min_quality and active noise/cloud, some cells must be masked due to quality < min_quality
        obs = observe(
            np.ones((20, 20), dtype=bool),
            0.0,
            {"name": "qtest", "footprint_m": 100.0, "cloud_fraction": 0.0, "noise_std": 0.01, "min_quality": 0.65},
            cell_m=50.0,
            seed=42,
        )
        validate_observation(obs)
        self.assertGreater(int(np.sum(obs.mask == 0)), 0)

    def test_events_footprint_alignment_tied_split_and_upsample_shape_check(self) -> None:
        for ev in make_synthetic_event_standins(42, (24, 24), 60.0):
            self.assertEqual(ev.native_res_m, float(ev.sensor_cfg["footprint_m"]))

        # Tied timestamps must reject degenerate forward-in-time split
        tied = [
            EventRecord("viirs", f"e{i}", "L", 375.0, 375.0, 100.0, {"name": "v", "footprint_m": 375.0}, np.ones((1, 1), np.uint8), np.zeros((1, 1), np.float32), tag="simulated")
            for i in range(4)
        ]
        with self.assertRaises(ValueError):
            split_events_forward_in_time(tied, test_fraction=0.5)

        # Sneaky upsampled array with matching label_res_m == native_res_m rejected by shape check
        sneaky = EventRecord(
            "gofer",
            "sneaky",
            "L",
            2000.0,
            2000.0,
            0.0,
            {"name": "geo", "footprint_m": 2000.0},
            np.ones((24, 24), np.uint8),
            np.zeros((24, 24), np.float32),
            tag="simulated",
        )
        with self.assertRaises(ValueError):
            score_event_track_a(np.zeros((24, 24), np.float32), sneaky, fine_cell_m=60.0)

        # Masked event cell with non-NaN rejected on load
        with self.assertRaises(ValueError):
            load_event_dataset(
                "viirs",
                {
                    "event_id": "bad",
                    "native_res_m": 375.0,
                    "sensor_cfg": {"footprint_m": 375.0},
                    "obs_mask": [[0]],
                    "obs_values": [[0.0]],
                    "tag": "simulated",
                },
            )

    def test_conformal_small_n_and_forbidden_coords_and_netcdf_uint8(self) -> None:
        sc = split_conformal_risk_control(
            np.array([0.8, 0.9]), np.array([1, 1]), np.array(["a", "a"]),
            np.array([0.1, 0.7]), np.array([1, 1]), np.array(["b", "b"]),
            alpha=0.01,
        )
        self.assertEqual(sc["threshold"], 0.0)
        self.assertEqual(sc["flagged_area_fraction"], 1.0)

        for bad_col in ("utm_x", "cell_row", "lat_deg", "lon_deg", "x_m", "centroid_x"):
            with self.assertRaises(ValueError):
                assert_no_leakage([bad_col], {})

        with tempfile.TemporaryDirectory() as td:
            nc_p = Path(td) / "mask.nc"
            write_netcdf(nc_p, {"road_mask": np.array([[0, 1], [1, 0]], dtype=np.uint8)})
            self.assertEqual(read_netcdf(nc_p)["variables"]["road_mask"].dtype, np.uint8)

    def test_traceability_has_tmin_and_run_predict_tag_and_pipeline_overrides(self) -> None:
        weather_arrays = [r["array_name"] for r in TRACEABILITY_ROWS if r["artifact_file"] == "Weather.npz"]
        self.assertIn("t_min", weather_arrays)

        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "cfg.yaml"
            cfg.write_text(
                "seed: 5\nscenario_id: reg\ngrid:\n  rows: 16\n  cols: 16\n  cell_m: 50.0\n  dt_min: 15.0\nweather:\n  duration_steps: 16\n",
                encoding="utf-8",
            )
            rpr.main(["--config", str(cfg), "--out", str(Path(td) / "pred"), "--cards", str(Path(td) / "cards")])
            rm = json.loads((Path(td) / "pred" / "risk_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(rm["tag"], "simulated")

            raw = Path(td) / "raw"
            make_synthetic(5, 16, 16, 50.0, 15.0, 24, out_dir=raw, defects={"sentinels": True, "mixed_crs_res": True})
            out = Path(td) / "proc"
            rp.run_pipeline(cfg, raw, out)
            with ProvenanceStore(out / "provenance.duckdb") as st:
                cell = st.where_did_cell_come_from("elevation_m", 0, 0)[0]
                self.assertEqual(cell["quality_flag"], "sentinel_replaced")
                names = {r["layer_name"] for r in st.layer_summary()}
                self.assertIn("weather.t_min", names)
                self.assertIn("raw_elevation_coarse.npy", names)

    def test_offline_and_claims_gates_cover_all_dirs(self) -> None:
        self.assertEqual(vnn.check_source_tree([ROOT / "src", ROOT / "tools", ROOT / "fixtures"]), [])
        self.assertEqual(cmc.main([]), 0)


if __name__ == "__main__":
    unittest.main()
