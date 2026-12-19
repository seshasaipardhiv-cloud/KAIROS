import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import make_synthetic as ms
from witness_data.audit import audit_directory
from witness_data.hashing import sha256_file


class TestS2Audit(unittest.TestCase):
    def test_audit_finds_every_injected_defect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw"
            out_dir = Path(td) / "audit"
            ms.make_synthetic(
                seed=13,
                rows=24,
                cols=28,
                cell_m=50.0,
                dt_min=15.0,
                duration_steps=64,
                out_dir=raw_dir,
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
            result = audit_directory(raw_dir, out_dir, expected_crs="EPSG:32610", expected_res_m=50.0, expected_dt_min=15.0)
            inv_path = Path(result["inventory_csv"])
            man_path = Path(result["manifest_json"])
            self.assertTrue(inv_path.is_file())
            self.assertTrue(man_path.is_file())

            with inv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            required_cols = {
                "file",
                "format",
                "layer",
                "shape",
                "columns",
                "dtypes",
                "crs",
                "extent",
                "resolution",
                "time_range",
                "nodata_count",
                "null_pct",
                "duplicates",
                "min",
                "median",
                "max",
                "issues",
            }
            self.assertTrue(required_cols.issubset(rows[0].keys()))

            manifest = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertIn("files", manifest)
            self.assertIn("defects_detected", manifest)
            # SHA-256 verification matches actual file hashes
            for entry in manifest["files"]:
                fp = raw_dir / entry["path"]
                self.assertEqual(entry["sha256"], sha256_file(fp))

            detected = set(manifest["defects_detected"])
            for expected in ("sentinels", "duplicates", "unit_errors", "wind_from", "time_gaps", "mixed_crs_res", "missing_layers"):
                self.assertIn(expected, detected, f"Audit missed defect: {expected}; got {detected}")

            # Verify exact SHA-256 determinism across repeated audit calls
            out_dir2 = Path(td) / "audit2"
            audit_directory(raw_dir, out_dir2, expected_crs="EPSG:32610", expected_res_m=50.0, expected_dt_min=15.0)
            self.assertEqual(sha256_file(inv_path), sha256_file(out_dir2 / "inventory.csv"))
            self.assertEqual(sha256_file(man_path), sha256_file(out_dir2 / "MANIFEST.json"))


if __name__ == "__main__":
    unittest.main()
