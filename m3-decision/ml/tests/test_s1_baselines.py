import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.baselines import full_rollout_actions, tuned_heuristic_actions
from witness_ml.config import load_tier_config
from witness_ml.ood import OODDetector
from witness_ml.safety import enforce_safety_gates
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestS1Baselines(unittest.TestCase):
    def test_split_seeds_disjoint(self) -> None:
        for tier in ("T0", "T1"):
            cfg = load_tier_config(tier)
            sp = cfg["splits"]
            tr = set(range(sp["train_seed_start"], sp["train_seed_start"] + sp["train_count"]))
            va = set(range(sp["val_seed_start"], sp["val_seed_start"] + sp["val_count"]))
            ev = set(range(sp["eval_seed_start"], sp["eval_seed_start"] + sp["eval_count"]))
            self.assertEqual(tr & va, set())
            self.assertEqual(tr & ev, set())
            self.assertEqual(va & ev, set())

    def test_heuristic_and_rollout_baselines_zero_violations_deterministic(self) -> None:
        cfg = load_tier_config("T0")
        land, wea, scen = make_stub_scenario(cfg["splits"]["eval_seed_start"], cfg)
        arr = generate_stub_arrival_fields(scen, land, wea)
        eng = StubWildfireEngine(land, wea, scen, cfg)

        def h_pol(e, s):
            acts, viol = tuned_heuristic_actions(e, s, arr, cfg["scenario"]["max_candidates"])
            self.assertEqual(viol, 0)
            return acts

        def r_pol(e, s):
            acts, viol = full_rollout_actions(e, s, arr, cfg["scenario"]["max_candidates"], rollout_depth=2)
            self.assertEqual(viol, 0)
            return acts

        _, m_h1 = eng.rollout_policy(h_pol, max_steps=6)
        _, m_h2 = eng.rollout_policy(h_pol, max_steps=6)
        self.assertEqual(m_h1["run_hash"], m_h2["run_hash"])
        _, m_r = eng.rollout_policy(r_pol, max_steps=6)
        self.assertTrue(np.isfinite(m_h1["J"]))
        self.assertTrue(np.isfinite(m_r["J"]))

    def test_safety_gate_blocks_unsafe_proposals(self) -> None:
        cfg = load_tier_config("T0")
        land, wea, scen = make_stub_scenario(9001, cfg)
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        water_rc = np.argwhere(land["water_mask"] == 1)[0]
        bad_acts = [
            {"unit_id": 0, "kind": "build_line", "cells": [[int(water_rc[0]), int(water_rc[1])]], "amount": 0.0},
            {"unit_id": 0, "kind": "drop", "cells": [[0, 0]], "amount": 9999.0},
            {"unit_id": 0, "kind": "hold", "cells": [], "amount": 0.0},
        ]
        safe, viol = enforce_safety_gates(eng, st, bad_acts)
        self.assertEqual(viol, 3)  # water cell, over-drop, duplicate unit_id
        for a in safe:
            self.assertEqual(a["kind"], "hold")

    def test_ood_detector_flags_extreme_and_nan(self) -> None:
        rng = np.random.Generator(np.random.PCG64(7))
        X = rng.normal(0.0, 1.0, size=(100, 6)).astype(np.float32)
        det = OODDetector.fit(X)
        self.assertFalse(det.score(X[0])[2])
        self.assertTrue(det.score(np.full(6, 50.0, dtype=np.float32))[2])
        self.assertTrue(det.score(np.array([np.nan, 0, 0, 0, 0, 0], dtype=np.float32))[2])


if __name__ == "__main__":
    unittest.main()
