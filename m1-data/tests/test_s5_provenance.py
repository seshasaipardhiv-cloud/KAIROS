import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.provenance import ProvenanceStore


class TestS5Provenance(unittest.TestCase):
    def test_duckdb_tables_views_and_cell_lineage_query(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "provenance.duckdb"
            elev = np.arange(12, dtype=np.float32).reshape(3, 4) + 100.0
            with ProvenanceStore(db_path) as store:
                store.register_layer(
                    layer_name="raw_elevation",
                    source="fixture://raw_dem.tif",
                    native_res_m=100.0,
                    native_crs="EPSG:32610",
                    timestamp="2026-06-01T00:00:00Z",
                    quality="raw_with_sentinels",
                    tag="simulated",
                    checksum="abc123",
                )
                store.register_layer(
                    layer_name="elevation_m",
                    source="witness_m1.cleaning",
                    native_res_m=50.0,
                    native_crs="EPSG:32610",
                    timestamp="2026-06-01T00:00:00Z",
                    quality="cleaned_regridded",
                    tag="derived",
                    checksum="def456",
                )
                store.record_lineage(
                    output_layer="elevation_m",
                    input_layer="raw_elevation",
                    operation="sentinel_clean+area_weighted_regrid",
                    parameters={"src_res_m": 100.0, "dst_res_m": 50.0},
                )
                store.register_grid_cell_lineage(
                    layer_name="elevation_m",
                    values=elev,
                    source_layer="raw_elevation",
                    source_ref="fixture://raw_dem.tif",
                    method="area_weighted_regrid",
                    quality_flag="ok",
                    tag="derived",
                    checksum="def456",
                    overrides={(0, 1): ("nearest_fill", "sentinel_replaced")},
                )

            # Re-open persisted DuckDB file and query SQL views
            with ProvenanceStore(db_path) as store:
                ans = store.where_did_cell_come_from("elevation_m", 0, 1)
                self.assertEqual(len(ans), 1)
                rec = ans[0]
                self.assertEqual(rec["layer_name"], "elevation_m")
                self.assertEqual(rec["source"], "witness_m1.cleaning")
                self.assertEqual(rec["source_layer"], "raw_elevation")
                self.assertEqual(rec["raw_source"], "fixture://raw_dem.tif")
                self.assertEqual(rec["method"], "nearest_fill")
                self.assertEqual(rec["quality_flag"], "sentinel_replaced")
                self.assertEqual(rec["tag"], "derived")
                self.assertEqual(rec["checksum"], "def456")
                self.assertAlmostEqual(float(rec["value"]), float(elev[0, 1]), places=4)
                self.assertTrue(rec["code_version"])

                # Query layer summary view
                summary = store.layer_summary()
                names = {row["layer_name"] for row in summary}
                self.assertEqual(names, {"raw_elevation", "elevation_m"})
                elev_row = next(r for r in summary if r["layer_name"] == "elevation_m")
                self.assertEqual(int(elev_row["upstream_count"]), 1)

                # Invalid tag must be rejected
                with self.assertRaises(ValueError):
                    store.register_layer(
                        layer_name="bad",
                        source="x",
                        native_res_m=10.0,
                        native_crs="EPSG:32610",
                        timestamp="2026-06-01T00:00:00Z",
                        quality="ok",
                        tag="not_a_real_tag",
                        checksum="000",
                    )


if __name__ == "__main__":
    unittest.main()
