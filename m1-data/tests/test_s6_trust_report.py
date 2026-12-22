import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_data.report import emit_dataset_traceability, emit_quality_report
from witness_data.trust import compute_trust_map


class TestS6TrustReport(unittest.TestCase):
    def test_trust_map_range_agreement_and_disagreement(self) -> None:
        a = np.full((6, 6), 100.0, dtype=np.float32)
        b = a.copy()
        b[2, 3] = 200.0  # strong disagreement at (2, 3)
        c = a.copy()
        c[2, 3] = 50.0
        trust = compute_trust_map([a, b, c], scale=50.0)
        self.assertEqual(trust.shape, (6, 6))
        self.assertEqual(trust.dtype, np.float32)
        self.assertTrue(trust.flags["C_CONTIGUOUS"])
        self.assertGreaterEqual(float(trust.min()), 0.0)
        self.assertLessEqual(float(trust.max()), 1.0)
        # Agreeing cells have trust 1.0; disagreeing cell strictly lower
        self.assertAlmostEqual(float(trust[0, 0]), 1.0, places=5)
        self.assertLess(float(trust[2, 3]), 0.5)

        # Single estimate is capped at 0.85 (no cross-source verification) and penalty reduces trust cleanly
        pen = np.zeros((6, 6), dtype=np.float32)
        pen[1, 1] = 0.6
        t_pen = compute_trust_map([a], scale=50.0, missing_or_imputed_penalty=pen)
        self.assertAlmostEqual(float(t_pen[0, 0]), 0.85, places=5)
        self.assertAlmostEqual(float(t_pen[1, 1]), 0.85 * 0.4, places=5)

    def test_report_json_html_offline_and_traceability(self) -> None:
        self.assertTrue((ROOT / "docs" / "TRUST_FORMULA.md").is_file())
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            metrics = {
                "before_missing_pct": 12.5,
                "after_missing_pct": 0.0,
                "exact_duplicates_dropped": 2,
                "keyed_conflicts_resolved": 1,
                "outliers_clipped": 3,
                "unit_fixes": ["wind_speed_ms:km/h->m/s", "temp_c:F->C", "rh_pct:frac->pct"],
                "interpolated_fraction": 0.14,
                "long_gap_steps": 5,
                "arrays_for_hist": {
                    "elevation_m": np.linspace(100.0, 500.0, 64, dtype=np.float32),
                    "trust": np.linspace(0.5, 1.0, 64, dtype=np.float32),
                },
            }
            paths = emit_quality_report(out_dir, metrics)
            rj = json.loads(Path(paths["report_json"]).read_text(encoding="utf-8"))
            for key in (
                "before_missing_pct",
                "after_missing_pct",
                "exact_duplicates_dropped",
                "keyed_conflicts_resolved",
                "outliers_clipped",
                "unit_fixes",
                "interpolated_fraction",
                "dq_score",
                "histograms",
            ):
                self.assertIn(key, rj)
            self.assertGreaterEqual(float(rj["dq_score"]), 0.0)
            self.assertLessEqual(float(rj["dq_score"]), 1.0)

            html = Path(paths["report_html"]).read_text(encoding="utf-8")
            self.assertIn("<svg", html.lower())
            # Strictly offline: no external http(s) URLs in HTML assets
            self.assertNotIn("http://", html.lower())
            self.assertNotIn("https://", html.lower())
            self.assertNotIn("cdn", html.lower())

            trace_path = emit_dataset_traceability(out_dir)
            with Path(trace_path).open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 10)
            self.assertEqual(set(rows[0].keys()), {"core_dataset", "array_name", "artifact_file", "consuming_module", "tag"})
            modules = {r["consuming_module"] for r in rows}
            self.assertIn("m2-physics", modules)
            self.assertIn("m3-decision", modules)
            self.assertIn("m4-platform", modules)


if __name__ == "__main__":
    unittest.main()
