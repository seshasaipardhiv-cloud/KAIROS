import csv
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_model_cards as cmc
import run_pipeline as rp
import run_predict as rpr
import verify_no_network as vnn
from witness_data.audit import audit_directory
from witness_data.cleaning import _convert_unit, clean_landscape, clean_weather_rows, regrid_area_weighted
from witness_data.contract import (
    LANDSCAPE_SPEC,
    ContractViolationError,
    Observation,
    validate_arrival_fields,
    validate_meta,
    validate_observation,
    validate_scenario,
    validate_weather,
)
from witness_data.events.loaders import EventRecord, load_event_dataset, make_synthetic_event_standins
from witness_data.events.scoring import score_event_track_a, split_events_disjoint, split_events_forward_in_time
from witness_data.hashing import get_code_version
from witness_data.loaders.geotiff import read_geotiff
from witness_data.loaders.netcdf_loader import read_netcdf, write_netcdf
from witness_data.loaders.schema_match import SchemaMatchError, SchemaMatcher
from witness_data.obs.operators import observe
from witness_data.predict.calibration import split_conformal_risk_control
from witness_data.predict.features import assert_no_leakage
from witness_data.predict.splits import forward_chaining_splits, spatial_block_splits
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

    def test_schema_map_tightened_threshold_and_unit_hints(self) -> None:
        sm = SchemaMatcher.from_yaml()
        with self.assertRaises(SchemaMatchError):
            sm.match_columns(["wind_dir_bad"])
        with self.assertRaises(SchemaMatchError):
            sm.match_columns(["fuel_load_tons"])
        self.assertEqual(sm.score_name("temp_degf").unit_hint, "F")
        self.assertEqual(sm.score_name("temp_degk").unit_hint, "K")
        self.assertEqual(sm.score_name("temp_degc").unit_hint, "C")
        self.assertEqual(sm.score_name("wind_m_s").unit_hint, "ms")
        self.assertEqual(sm.score_name("fuel_load_tha").unit_hint, "t_ha")

    def test_contract_strict_meta_weather_scenario_and_arrival_fields(self) -> None:
        bad_meta = {"elevation_m": {"source": "s", "native_res_m": True, "timestamp": "t", "quality": "q", "tag": "simulated"}}
        self.assertTrue(validate_meta(bad_meta, ["elevation_m"]))
        bad_meta["elevation_m"]["native_res_m"] = -10.0
        self.assertTrue(validate_meta(bad_meta, ["elevation_m"]))
        bad_meta["elevation_m"]["native_res_m"] = float("nan")
        self.assertTrue(validate_meta(bad_meta, ["elevation_m"]))

        empty_wea = {
            "t_min": np.array([], np.float32),
            "wind_speed_ms": np.array([], np.float32),
            "wind_to_deg": np.array([], np.float32),
            "temp_c": np.array([], np.float32),
            "rh_pct": np.array([], np.float32),
            "precip_mm": np.array([], np.float32),
        }
        self.assertTrue(any("non-empty" in e for e in validate_weather(empty_wea)))

        base_sc = {
            "id": "sc1",
            "seed": 1,
            "config": {"grid": {"rows": 8, "cols": 8, "cell_m": 50.0, "dt_min": 10.0}, "fire": {}, "spotting": {}, "noise": {}, "objective": {}},
            "ignitions": [{"row": 2, "col": 3, "t_min": 0.0}],
            "landscape_path": "Landscape.npz",
            "weather_path": "Weather.npz",
            "units": [{"type": "crew", "count": 1, "start_rc": [0, 0]}],
        }
        self.assertEqual(validate_scenario(base_sc), [])
        for bad_sc in (
            {**base_sc, "seed": True},
            {**base_sc, "ignitions": []},
            {**base_sc, "ignitions": [{"row": 99, "col": 0, "t_min": 0.0}]},
            {**base_sc, "units": [{"type": "crew", "count": True, "start_rc": [0, 0]}]},
            {**base_sc, "units": [{"type": "crew", "count": 1, "start_rc": [0, 99]}]},
        ):
            self.assertTrue(validate_scenario(bad_sc))

        good_af = {
            "p20_min": np.full((2, 2), 10.0, np.float32),
            "p50_min": np.full((2, 2), 20.0, np.float32),
            "p80_min": np.full((2, 2), 30.0, np.float32),
            "burn_prob": np.full((2, 2), 0.5, np.float32),
        }
        self.assertEqual(validate_arrival_fields(good_af, (2, 2)), [])
        self.assertTrue(validate_arrival_fields({**good_af, "p20_min": np.full((2, 2), 25.0, np.float32)}, (2, 2)))
        self.assertTrue(validate_arrival_fields({**good_af, "p20_min": np.full((2, 2), -1.0, np.float32)}, (2, 2)))
        self.assertTrue(validate_arrival_fields({**good_af, "p20_min": np.full((2, 2), np.nan, np.float32)}, (2, 2)))
        self.assertTrue(validate_arrival_fields({**good_af, "p20_min": np.full((2, 2), -np.inf, np.float32)}, (2, 2)))

    def test_cleaning_units_oom_wind_origin_fuel_masks_and_bridge_priority(self) -> None:
        # Huge t_min span rejected before allocating grid
        with self.assertRaises(ValueError):
            clean_weather_rows(
                [
                    {"t_min": "0", "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
                    {"t_min": "1000000000", "temp_c": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "90", "precip_mm": "0"},
                ],
                dt_min=15.0,
            )

        # Out-of-range wind_to_deg wrapped and counted; unit ambiguity logged; long precip gap flagged
        rows = [
            {"t_min": "0", "temp": "20", "rh_pct": "50", "wind_speed_ms": "5", "wind_to_deg": "400", "precip_mm": "1.0"},
            {"t_min": "600", "temp": "21", "rh_pct": "45", "wind_speed_ms": "6", "wind_to_deg": "10", "precip_mm": "0.0"},
        ]
        wea, log, fl = clean_weather_rows(rows, dt_min=15.0)
        self.assertEqual(log["clipped_counts"]["wind_to_deg"], 1)
        self.assertAlmostEqual(float(wea["wind_to_deg"][0]), 40.0, places=4)
        self.assertTrue(any("temp_c" in a for a in log["unit_ambiguities"]))
        self.assertGreater(log["precip_long_gap_steps"], 0)
        self.assertTrue(np.any(fl["precip_spread_long"]))

        # Shifted origin regridding
        src = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
        rg_shift = regrid_area_weighted(src, src_res_m=10.0, dst_shape=(2, 2), dst_res_m=10.0, src_origin_xy=(0.0, 20.0), dst_origin_xy=(10.0, 20.0))
        self.assertAlmostEqual(float(rg_shift[0, 0]), 20.0, places=6)
        self.assertAlmostEqual(float(rg_shift[1, 0]), 40.0, places=6)

        # Float NaN/sentinel fuel_id, invalid masks, unit conversions, and bridge priority (road beats water)
        road = np.zeros((4, 4), dtype=np.float32)
        road[1, 1] = 1.0
        road[0, 0] = -9999.0
        water = np.zeros((4, 4), dtype=np.float32)
        water[1, 1] = 1.0
        water[2, 2] = 5.0
        fuel_id = np.ones((4, 4), dtype=np.float32)
        fuel_id[0, 1] = np.nan
        fuel_id[0, 2] = -9999.0
        fl_conv, fl_fix = _convert_unit("fuel_load_kgm2", np.array([10.0], np.float64), "t_ha")
        cc_conv, cc_fix = _convert_unit("canopy_cover", np.array([50.0], np.float64), "pct")
        md_conv, md_fix = _convert_unit("m_dead", np.array([12.0], np.float64), "pct")
        self.assertAlmostEqual(float(fl_conv[0]), 1.0, places=5)
        self.assertEqual(fl_fix, "t/ha->kg/m2")
        self.assertAlmostEqual(float(cc_conv[0]), 0.5, places=5)
        self.assertEqual(cc_fix, "pct->frac")
        self.assertAlmostEqual(float(md_conv[0]), 0.12, places=5)
        self.assertEqual(md_fix, "pct->frac")

        land, _, _, llog = clean_landscape(
            {
                "elevation_m": np.ones((4, 4), np.float32) * 100.0,
                "fuel_id": fuel_id,
                "fuel_load_kgm2": np.full((4, 4), 1.0, np.float32),
                "canopy_cover": np.full((4, 4), 0.5, np.float32),
                "road_mask": road,
                "water_mask": water,
            },
            src_res_m=50.0,
            dst_shape=(4, 4),
            dst_res_m=50.0,
        )
        self.assertEqual(int(land["fuel_id"][0, 1]), 0)
        self.assertEqual(int(land["fuel_id"][0, 2]), 0)
        self.assertEqual(int(land["road_mask"][0, 0]), 0)
        self.assertEqual(int(land["water_mask"][2, 2]), 0)
        self.assertEqual(int(land["road_mask"][1, 1]), 1)
        self.assertEqual(int(land["water_mask"][1, 1]), 0)
        self.assertAlmostEqual(float(land["fuel_load_kgm2"][0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(land["canopy_cover"][0, 0]), 0.5, places=5)
        self.assertGreaterEqual(llog["sentinels_replaced"], 4)

    def test_audit_sentinel_tmin_json_bool_corrupt_npz_and_geotiff_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            raw.mkdir()
            (raw / "w.csv").write_text("t_min,temp_c\n-9999,20\n-9999,21\n0,22\n15,23\n", encoding="utf-8")
            (raw / "flags.json").write_text(json.dumps({"ok": [True, False, True]}), encoding="utf-8")
            (raw / "broken.npz").write_bytes(b"PK\x03\x04not_a_real_npz")
            audit_directory(raw, Path(td) / "out", expected_dt_min=15.0)
            with (Path(td) / "out" / "inventory.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            t_row = next(r for r in rows if r["file"] == "w.csv" and r["layer"] == "t_min")
            self.assertEqual(int(t_row["duplicates"]), 0)
            self.assertFalse(any(r["file"] == "flags.json" and r["layer"] == "ok" for r in rows))
            b_row = next(r for r in rows if r["file"] == "broken.npz")
            self.assertIn("read_error:", b_row["issues"])

            # Truncated TIFF IFD offset (< 8)
            bad_tif = Path(td) / "bad.tif"
            bad_tif.write_bytes(struct.pack("<2sHI", b"II", 42, 4))
            with self.assertRaises(ValueError):
                read_geotiff(bad_tif)

            # Multi-band TIFF rejected (SamplesPerPixel=3)
            mb_tif = Path(td) / "mb.tif"
            header = struct.pack("<2sHI", b"II", 42, 8)
            entries = b"".join([
                struct.pack("<HHII", 256, 4, 1, 2),  # cols
                struct.pack("<HHII", 257, 4, 1, 2),  # rows
                struct.pack("<HHII", 277, 3, 1, 3),  # SamplesPerPixel = 3
            ])
            mb_tif.write_bytes(header + struct.pack("<H", 3) + entries + struct.pack("<I", 0))
            with self.assertRaises(ValueError):
                read_geotiff(mb_tif)

    def test_netcdf_dtypes_and_cf_unpacking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                write_netcdf(Path(td) / "i64.nc", {"x": np.array([1, 2], dtype=np.int64)})

            p_types = Path(td) / "types.nc"
            write_netcdf(p_types, {"b": np.array([True, False], dtype=np.bool_), "u16": np.array([0, 60000], dtype=np.uint16)})
            out = read_netcdf(p_types)["variables"]
            self.assertEqual(out["b"].dtype, np.int8)
            self.assertEqual(out["u16"].dtype.kind, "i")
            self.assertEqual(out["u16"].dtype.itemsize, 4)
            self.assertEqual(int(out["u16"][1]), 60000)

            p_cf = Path(td) / "cf.nc"
            with netcdf_file(str(p_cf), "w") as nc:
                nc.createDimension("y", 2)
                v = nc.createVariable("temp", "i2", ("y",))
                v[:] = np.array([100, -9999], dtype=np.int16)
                v._FillValue = np.int16(-9999)
                v.scale_factor = 0.1
                v.add_offset = 10.0
            arr = read_netcdf(p_cf)["variables"]["temp"]
            self.assertAlmostEqual(float(arr[0]), 20.0, places=5)
            self.assertTrue(np.isnan(arr[1]))

    def test_obs_bounds_and_caller_cell_m_precedence(self) -> None:
        fine = np.zeros((8, 8), dtype=bool)
        for bad_cfg in (
            {"footprint_m": 0.0},
            {"footprint_m": 100.0, "cadence_min": -1.0},
            {"footprint_m": 100.0, "latency_min": -1.0},
            {"footprint_m": 100.0, "cloud_fraction": 1.5},
            {"footprint_m": 100.0, "noise_std": -0.1},
            {"footprint_m": 100.0, "detection_threshold": 1.2},
            {"footprint_m": 100.0, "min_quality": -0.1},
        ):
            with self.assertRaises(ValueError):
                observe(fine, 0.0, bad_cfg, cell_m=50.0)
        obs = observe(fine, 0.0, {"name": "c", "footprint_m": 100.0, "cell_m": 400.0, "cloud_fraction": 0.0, "noise_std": 0.0}, cell_m=50.0)
        self.assertEqual(obs.values.shape, (4, 4))

    def test_events_obs_range_coarser_grid_single_split_and_standin_clamp(self) -> None:
        with self.assertRaises(ValueError):
            load_event_dataset(
                "viirs",
                {
                    "event_id": "oob",
                    "native_res_m": 375.0,
                    "sensor_cfg": {"footprint_m": 375.0},
                    "obs_mask": [[1]],
                    "obs_values": [[1.5]],
                    "tag": "simulated",
                },
            )
        fine_ev = EventRecord(
            "pyrostack", "p30", "L", 30.0, 30.0, 0.0, {"name": "p", "footprint_m": 30.0},
            np.ones((2, 2), np.uint8), np.zeros((2, 2), np.float32), tag="simulated",
        )
        with self.assertRaises(ValueError):
            score_event_track_a(np.zeros((2, 2), np.float32), fine_ev, fine_cell_m=60.0)
        with self.assertRaises(ValueError):
            split_events_disjoint([fine_ev])
        pyro = next(e for e in make_synthetic_event_standins(11, (16, 16), 60.0) if e.dataset == "pyrostack")
        self.assertEqual(pyro.native_res_m, 60.0)
        self.assertEqual(pyro.sensor_cfg["nominal_native_res_m"], 30.0)

    def test_predict_expanded_coords_non_overlapping_forward_and_nan_conformal(self) -> None:
        for bad_col in ("gx", "gy", "px", "py", "lng", "row_norm", "coord_0", "x_utm", "lat_wgs84"):
            with self.assertRaises(ValueError):
                assert_no_leakage([bad_col], {})
        with self.assertRaises(ValueError):
            spatial_block_splits((8, 8), block_rows=0, block_cols=4)
        ts = np.arange(10, dtype=np.float64)
        folds = forward_chaining_splits(ts, n_splits=3)
        seen_val: set[int] = set()
        for _tr, va in folds:
            cur = set(int(i) for i in va)
            self.assertEqual(seen_val & cur, set())
            seen_val |= cur
        with self.assertRaises(ValueError):
            split_conformal_risk_control(
                np.array([np.nan, 0.5]), np.array([1, 0]), np.array(["a", "a"]),
                np.array([0.4]), np.array([1]), np.array(["b"]),
            )

    def test_pipeline_imputation_penalty_and_simulated_tag_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "cfg.yaml"
            cfg.write_text(
                "seed: 9\nscenario_id: trust_reg\ngrid:\n  rows: 16\n  cols: 16\n  cell_m: 50.0\n  dt_min: 15.0\nweather:\n  duration_steps: 24\n",
                encoding="utf-8",
            )
            raw = Path(td) / "raw"
            make_synthetic(9, 16, 16, 50.0, 15.0, 24, out_dir=raw, defects={"sentinels": True})
            # Mix observed + simulated metadata tags; pipeline must NOT downgrade simulated to derived
            lm_path = raw / "landscape_meta.json"
            lm = json.loads(lm_path.read_text(encoding="utf-8"))
            lm["elevation_m"]["tag"] = "observed"
            lm_path.write_text(json.dumps(lm), encoding="utf-8")
            out = Path(td) / "proc"
            rp.run_pipeline(cfg, raw, out)
            with np.load(out / "Landscape.npz", allow_pickle=False) as npz:
                self.assertLess(float(npz["trust"][0, 0]), float(np.median(npz["trust"])))
            out_lm = json.loads((out / "landscape_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(out_lm["elevation_m"]["tag"], "simulated")

    def test_hardened_claims_offline_scanners_and_dirty_git_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "bad.md"
            md.write_text("This is the first tool with zero risk and 100% safe field-ready output.\n", encoding="utf-8")
            hits = cmc.scan_paths([md])
            joined = "\n".join(msg for _, _, msg in hits)
            self.assertIn("[first-claim]", joined)
            self.assertIn("[overclaim]", joined)

            py = Path(td) / "net.py"
            py.write_text(
                "import subprocess\n__import__('urllib.request')\nsubprocess.run(['curl', 'http://example.com'])\n",
                encoding="utf-8",
            )
            net_hits = vnn.check_source_tree(Path(td))
            self.assertEqual(len(net_hits), 2)

            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            (repo / "a.txt").write_text("clean", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@t", "commit", "-m", "init"],
                check=True,
                capture_output=True,
            )
            self.assertNotIn("-dirty", get_code_version(repo))
            (repo / "a.txt").write_text("dirty", encoding="utf-8")
            self.assertTrue(get_code_version(repo).endswith("-dirty"))


if __name__ == "__main__":
    unittest.main()
