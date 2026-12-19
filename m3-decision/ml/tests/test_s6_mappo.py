import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.config import load_tier_config
from witness_ml.mappo import build_mappo_from_cfg, mappo_actions, train_mappo
from witness_ml.repro import set_deterministic
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestS6MAPPO(unittest.TestCase):
    def test_mappo_masked_updates_zero_violations(self) -> None:
        cfg = load_tier_config("T0")
        cfg["mappo"]["updates"] = 2
        cfg["mappo"]["episodes_per_update"] = 2
        set_deterministic(61)
        device = torch.device("cpu")

        scens = []
        for s in (1000, 1001):
            l, w, sc = make_stub_scenario(s, cfg)
            scens.append((l, w, sc, generate_stub_arrival_fields(sc, l, w)))

        net = build_mappo_from_cfg(cfg)
        info = train_mappo(net, scens, cfg, device, seed=61, max_steps=3)
        self.assertEqual(len(info["update_returns"]), 2)
        self.assertTrue(all(np.isfinite(x) for x in info["update_losses"]))
        self.assertEqual(info["gate_blocks_during_train"], 0)

        eng = StubWildfireEngine(scens[0][0], scens[0][1], scens[0][2], cfg)
        acts, viol, _ = mappo_actions(net, eng, eng.init_state(), scens[0][3], cfg, device)
        self.assertEqual(viol, 0)
        self.assertEqual(len(acts), len(eng.init_state().units))


if __name__ == "__main__":
    unittest.main()
