import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.adversarial import build_stress_suite, generate_adversarial_scenarios
from witness_ml.baselines import tuned_heuristic_actions
from witness_ml.config import load_tier_config
from witness_ml.contract import validate_scenario


class TestS5Adversarial(unittest.TestCase):
    def test_stress_suite_and_adversarial_generator_contract_valid(self) -> None:
        cfg = load_tier_config("T0")
        suite = build_stress_suite(cfg)
        self.assertEqual(set(suite.keys()), {"stress_wind_shift", "stress_fewer_units", "stress_multi_ignition"})
        for _name, (_l, _w, scen, _a) in suite.items():
            self.assertEqual(validate_scenario(scen), [])

        def ref_fn(eng, arr):
            _, m = eng.rollout_policy(lambda e, s: tuned_heuristic_actions(e, s, arr, cfg["scenario"]["max_candidates"])[0], max_steps=3)
            return m["J"]

        def hold_fn(eng, _arr):
            _, m = eng.rollout_policy(lambda e, s: [{"unit_id": u.unit_id, "kind": "hold", "cells": [], "amount": 0.0} for u in s.units], max_steps=3)
            return m["J"]

        res = generate_adversarial_scenarios(cfg, hold_fn, ref_fn, seed=55, n_candidates=4, n_select=3)
        self.assertEqual(res["contract_valid_rate"], 1.0)
        self.assertEqual(len(res["selected"]), 3)
        self.assertGreater(res["diversity_score"], 0.0)
        for _l, _w, scen, _a in res["selected"]:
            self.assertEqual(validate_scenario(scen), [])
            for ig in scen["ignitions"]:
                self.assertEqual(int(_l["road_mask"][ig["row"], ig["col"]]), 0)
                self.assertEqual(int(_l["water_mask"][ig["row"], ig["col"]]), 0)
        # Adversarial seeds must stay disjoint from configured split ranges
        sp = cfg["splits"]
        reserved = set(range(sp["train_seed_start"], sp["train_seed_start"] + sp["train_count"]))
        reserved.update(range(sp["val_seed_start"], sp["val_seed_start"] + sp["val_count"]))
        reserved.update(range(sp["eval_seed_start"], sp["eval_seed_start"] + sp["eval_count"]))
        for _l, _w, scen, _a in res["selected"]:
            self.assertNotIn(scen["seed"], reserved)


if __name__ == "__main__":
    unittest.main()
