import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT.parent / "contracts" / "CONTRACT_v0.1.md"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "fixtures"))
sys.path.insert(0, str(ROOT / "tools"))

import build_fixtures as bf
import check_model_cards as cmc
import run_pipeline as rp
import verify_no_network as vnn
from witness_data.contract import (
    LANDSCAPE_SPEC,
    WEATHER_SPEC,
    load_npz_dict,
    validate_arrival_fields,
    validate_landscape,
    validate_meta,
    validate_observation,
    validate_scenario,
    validate_weather,
)
from witness_data.obs.operators import load_sensor_configs, observe
from witness_data.predict.calibration import emit_risk_arrival_fields
from witness_data.provenance import ProvenanceStore
import numpy as np


class TestContractConformance(unittest.TestCase):
    def test_contract_exists(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing contract: {CONTRACT_PATH}")
        content = CONTRACT_PATH.read_text(encoding="utf-8")
        self.assertIn("KAIROS Contract v0.1", content)
        self.assertIn("m1-data", content)

    def test_clean_and_defect_fixtures_end_to_end_conformance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx_dir = Path(td) / "fixtures"
            out_dir = Path(td) / "processed"
            bf.build_fixtures(fx_dir)

            # 1. Clean fixture conforms directly
            clean = fx_dir / "clean"
            self.assertEqual(validate_landscape(load_npz_dict(clean / "Landscape.npz"), (24, 32)), [])
            self.assertEqual(
                validate_meta(json.loads((clean / "landscape_meta.json").read_text(encoding="utf-8")), list(LANDSCAPE_SPEC)),
                [],
            )
            self.assertEqual(validate_weather(load_npz_dict(clean / "Weather.npz"), expected_dt_min=15.0), [])
            self.assertEqual(
                validate_meta(json.loads((clean / "weather_meta.json").read_text(encoding="utf-8")), list(WEATHER_SPEC)),
                [],
            )
            self.assertEqual(validate_scenario(json.loads((clean / "Scenario.json").read_text(encoding="utf-8"))), [])

            # 2. Defect-injected fixture audited + cleaned + provenance + trust + report
            cfg_yaml = Path(td) / "defect_cfg.yaml"
            cfg_yaml.write_text(
                "\n".join(
                    [
                        "seed: 2002",
                        "scenario_id: fixture_defects_24x32",
                        "grid:",
                        "  rows: 24",
                        "  cols: 32",
                        "  cell_m: 50.0",
                        "  dt_min: 15.0",
                        "  crs: EPSG:32610",
                        "  origin_x: 500000.0",
                        "  origin_y: 4200000.0",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            res = rp.run_pipeline(cfg_yaml, fx_dir / "defects", out_dir)
            self.assertEqual(
                set(res["defects_detected"]),
                {"duplicates", "missing_layers", "mixed_crs_res", "sentinels", "time_gaps", "unit_errors", "wind_from"},
            )
            self.assertEqual(validate_landscape(load_npz_dict(out_dir / "Landscape.npz"), (24, 32)), [])
            self.assertEqual(validate_weather(load_npz_dict(out_dir / "Weather.npz"), expected_dt_min=15.0), [])
            self.assertEqual(validate_scenario(json.loads((out_dir / "Scenario.json").read_text(encoding="utf-8"))), [])
            self.assertTrue((out_dir / "report" / "report.json").is_file())
            self.assertTrue((out_dir / "report" / "report.html").is_file())
            self.assertTrue((out_dir / "report" / "dataset_traceability.csv").is_file())
            with ProvenanceStore(out_dir / "provenance.duckdb") as store:
                ans = store.where_did_cell_come_from("elevation_m", 0, 0)
                self.assertEqual(len(ans), 1)

            # 3. Observation operator contract conformance
            sensors = load_sensor_configs()
            fine = np.zeros((24, 32), dtype=bool)
            fine[6:14, 10:20] = True
            for scfg in sensors.values():
                obs = observe(fine, t_min=30.0, sensor_cfg=scfg, cell_m=50.0, seed=2002)
                validate_observation(obs)

            # 4. ArrivalFields-compatible risk map conformance
            risk_out = emit_risk_arrival_fields(
                out_dir / "risk",
                np.full((24, 32), 0.25, dtype=np.float32),
                model_name="conformance_dummy",
                calibration_method="none",
                tag="simulated",
            )
            self.assertEqual(validate_arrival_fields(load_npz_dict(risk_out["npz_path"]), (24, 32)), [])

    def test_offline_and_model_card_gates(self) -> None:
        self.assertEqual(vnn.check_source_tree(ROOT / "src"), [])
        md_files = sorted((ROOT / "docs").rglob("*.md"))
        self.assertGreaterEqual(len(md_files), 4)
        self.assertEqual(cmc.scan_paths(md_files), [])


if __name__ == "__main__":
    unittest.main()
