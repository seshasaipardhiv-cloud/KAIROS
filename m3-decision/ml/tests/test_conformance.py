import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT.parents[1] / "contracts" / "CONTRACT_v0.1.md"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_claims as cc
import verify_no_network as vnn
from witness_ml.config import load_tier_config
from witness_ml.contract import validate_arrival_fields, validate_metrics, validate_scenario
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestContractConformance(unittest.TestCase):
    def test_contract_and_ml_rule_docs_exist(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file())
        self.assertTrue((ROOT / "KILL_CRITERIA.md").is_file())
        self.assertTrue((ROOT / "PRIOR_ART.md").is_file())
        self.assertTrue((ROOT / "INTERFACE.md").is_file())
        self.assertTrue((ROOT / "QUESTIONS.md").is_file())

    def test_stub_contracts_and_offline_claims_gates(self) -> None:
        cfg = load_tier_config("T0")
        land, wea, scen = make_stub_scenario(cfg["splits"]["eval_seed_start"], cfg)
        self.assertEqual(validate_scenario(scen), [])
        arr = generate_stub_arrival_fields(scen, land, wea)
        self.assertEqual(validate_arrival_fields(arr, (cfg["grid"]["rows"], cfg["grid"]["cols"])), [])
        eng = StubWildfireEngine(land, wea, scen, cfg)
        _, metrics = eng.rollout_policy(lambda e, s: [{"unit_id": u.unit_id, "kind": "hold", "cells": [], "amount": 0.0} for u in s.units], max_steps=2)
        self.assertEqual(validate_metrics(metrics), [])

        self.assertEqual(vnn.check_source_tree([ROOT / "src", ROOT / "tools", ROOT / "tests"]), [])
        self.assertEqual(cc.main([]), 0)

    def test_artifact_bundles_complete_when_present(self) -> None:
        art = ROOT / "artifacts"
        if not (art / "MANIFEST.json").is_file():
            self.skipTest("Run tools/train_all.py --tier T0 --out artifacts first")
        manifest = json.loads((art / "MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["tag"], "simulated-trained")
        self.assertTrue((art / "survival_table.md").is_file())
        surv_md = (art / "survival_table.md").read_text(encoding="utf-8")
        for row in manifest.get("survival", []):
            self.assertEqual(int(row["gate_violations"]), 0)
            matching = [ln for ln in surv_md.splitlines() if f"| {row['model']} |" in ln]
            self.assertEqual(len(matching), 1, f"Missing/duplicate survival row for {row['model']}")
            self.assertIn(f"**{row['status']}**", matching[0])
        for sub in ("model_8_alphafire", "model_9_world_model", "model_10_adversarial", "model_11_mappo", "distilled_policy"):
            d = art / sub
            for fname in ("model_card.md", "train_manifest.json", "metrics.json", "calibration.png", "ablation.csv", "scaling_curve.json", "scaling_curve.png"):
                self.assertTrue((d / fname).is_file(), f"Missing {d / fname}")
            tm = json.loads((d / "train_manifest.json").read_text(encoding="utf-8"))
            op = tm["onnx_parity"]
            self.assertTrue(op["parity_passed"], f"ONNX parity not verified for {sub}")
            self.assertNotIn("/", op["onnx_path"])
            self.assertNotIn("\\", op["onnx_path"])
            self.assertNotIn(":", op["onnx_path"])
            self.assertTrue(op.get("dynamic_batch", False))
            self.assertIn(4, op.get("batches_verified", []))
            sc = json.loads((d / "scaling_curve.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(sc["sizes"]), 4)
            if sub == "model_10_adversarial":
                self.assertIn("stress", sc["ylabel"].lower())


if __name__ == "__main__":
    unittest.main()
