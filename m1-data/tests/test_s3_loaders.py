import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.loaders.geotiff import write_geotiff
from witness_data.loaders.netcdf_loader import write_netcdf
from witness_data.loaders.registry import load_file, sniff_format
from witness_data.loaders.schema_match import SchemaMatchError, SchemaMatcher


class TestS3Loaders(unittest.TestCase):
    def test_low_confidence_match_halts_and_reports(self) -> None:
        matcher = SchemaMatcher.from_yaml(ROOT / "configs" / "schema_map.yaml")
        with self.assertRaises(SchemaMatchError) as ctx:
            matcher.match_columns(["t_min", "xqzv_mystery_col_99"])
        msg = str(ctx.exception)
        self.assertIn("xqzv_mystery_col_99", msg)
        self.assertIn("confidence", msg.lower())

    def test_fuzzy_and_regex_schema_matching_with_units(self) -> None:
        matcher = SchemaMatcher.from_yaml(ROOT / "configs" / "schema_map.yaml")
        matched = matcher.match_columns(["timestamp", "wind_kmh", "wind_from_deg", "temp_f", "rh_frac", "rain_mm"])
        self.assertEqual(matched["timestamp"].canonical, "t_min")
        self.assertEqual(matched["wind_kmh"].canonical, "wind_speed_ms")
        self.assertEqual(matched["wind_kmh"].unit_hint, "kmh")
        self.assertEqual(matched["wind_from_deg"].canonical, "wind_to_deg")
        self.assertEqual(matched["wind_from_deg"].unit_hint, "from_deg")
        self.assertEqual(matched["temp_f"].canonical, "temp_c")
        self.assertEqual(matched["temp_f"].unit_hint, "F")
        self.assertEqual(matched["rh_frac"].canonical, "rh_pct")
        self.assertEqual(matched["rh_frac"].unit_hint, "frac")
        self.assertEqual(matched["rain_mm"].canonical, "precip_mm")

    def test_all_five_formats_and_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            arr = np.arange(24, dtype=np.float32).reshape(4, 6) + 100.0

            # 1. GeoTIFF (with CRS, res, origin, nodata)
            tif_path = base / "dem.tif"
            arr_nd = arr.copy()
            arr_nd[0, 0] = -9999.0
            write_geotiff(tif_path, arr_nd, crs="EPSG:32610", res_m=50.0, origin_x=500000.0, origin_y=4200000.0, nodata=-9999.0)
            self.assertEqual(sniff_format(tif_path), "geotiff")
            gt = load_file(tif_path)
            self.assertEqual(gt["format"], "geotiff")
            np.testing.assert_allclose(gt["data"], arr_nd)
            self.assertEqual(gt["crs"], "EPSG:32610")
            self.assertAlmostEqual(gt["res_m"], 50.0)
            self.assertAlmostEqual(gt["nodata"], -9999.0)

            # Magic bytes override spoofed extension
            spoof_path = base / "actually_tiff.dat"
            spoof_path.write_bytes(tif_path.read_bytes())
            self.assertEqual(sniff_format(spoof_path), "geotiff")
            gt2 = load_file(spoof_path)
            np.testing.assert_allclose(gt2["data"], arr_nd)

            # 2. CSV
            csv_path = base / "weather.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_min", "temp_c", "rh_pct"])
                w.writerow([0, 22.5, 40.0])
                w.writerow([15, 23.0, 38.0])
            c_out = load_file(csv_path)
            self.assertEqual(c_out["format"], "csv")
            self.assertEqual(len(c_out["rows"]), 2)
            self.assertEqual(c_out["columns"], ["t_min", "temp_c", "rh_pct"])

            # 3. NetCDF (via HDF5/NetCDF-4 if xarray+h5netcdf available, else NetCDF-3 classic)
            nc_path = base / "dem.nc"
            write_netcdf(nc_path, {"elevation_m": arr}, attrs={"crs": "EPSG:32610", "res_m": 50.0})
            self.assertEqual(sniff_format(nc_path), "netcdf")
            nc_out = load_file(nc_path)
            self.assertEqual(nc_out["format"], "netcdf")
            np.testing.assert_allclose(nc_out["variables"]["elevation_m"], arr)
            self.assertEqual(nc_out["meta"]["crs"], "EPSG:32610")

            # 4. JSON
            json_path = base / "meta.json"
            json_path.write_text(json.dumps({"t_min": [0.0, 15.0], "temp_k": [295.15, 296.15]}), encoding="utf-8")
            j_out = load_file(json_path)
            self.assertEqual(j_out["format"], "json")
            self.assertEqual(j_out["data"]["temp_k"], [295.15, 296.15])

            # 5. NPY
            npy_path = base / "grid.npy"
            np.save(npy_path, arr, allow_pickle=False)
            self.assertEqual(sniff_format(npy_path), "npy")
            n_out = load_file(npy_path)
            self.assertEqual(n_out["format"], "npy")
            np.testing.assert_allclose(n_out["data"], arr)

            # Magic bytes override spoofed extension for NPY
            spoof_npy = base / "mystery.txt"
            spoof_npy.write_bytes(npy_path.read_bytes())
            self.assertEqual(sniff_format(spoof_npy), "npy")


if __name__ == "__main__":
    unittest.main()
