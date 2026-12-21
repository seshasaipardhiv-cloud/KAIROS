import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.config import load_tier_config
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestSmoke(unittest.TestCase):
    def test_stub_engine_and_configs(self) -> None:
        cfg = load_tier_config("T0")
        land, wea, scen = make_stub_scenario(cfg["splits"]["train_seed_start"], cfg)
        arr = generate_stub_arrival_fields(scen, land, wea)
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        st2, _ = eng.step(st, [{"unit_id": 0, "kind": "hold", "cells": [], "amount": 0.0}])
        m = eng.compute_metrics(st2)
        self.assertIn("J", m)
        self.assertIn("burn_prob", arr)


if __name__ == "__main__":
    unittest.main()
