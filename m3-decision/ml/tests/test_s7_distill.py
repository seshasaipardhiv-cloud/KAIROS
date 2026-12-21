import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.alphafire import build_alphafire_from_cfg, collect_warmstart_samples
from witness_ml.config import load_tier_config
from witness_ml.distill import build_distilled_from_cfg, distilled_actions_with_fallback, train_distilled_policy
from witness_ml.repro import set_deterministic
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestS7Distill(unittest.TestCase):
    def test_distill_and_low_confidence_search_fallback(self) -> None:
        cfg = load_tier_config("T0")
        cfg["alphafire"]["mcts_simulations"] = 3
        set_deterministic(71)
        device = torch.device("cpu")

        l, w, sc = make_stub_scenario(1000, cfg)
        arr = generate_stub_arrival_fields(sc, l, w)
        samples, _ = collect_warmstart_samples([(l, w, sc, arr)], cfg, max_steps_per_scenario=2)
        teacher = build_alphafire_from_cfg(cfg)
        student = build_distilled_from_cfg(cfg)
        _, losses = train_distilled_policy(student, samples, epochs=3, batch_size=8, lr=5e-3, device=device, seed=71)
        self.assertTrue(all(np.isfinite(x) for x in losses))

        eng = StubWildfireEngine(l, w, sc, cfg)
        st = eng.init_state()
        # With confidence_threshold=1.01, every unit MUST fall back to AlphaFire search
        acts, viol, meta = distilled_actions_with_fallback(
            student, teacher, eng, st, arr, cfg, device, confidence_threshold=1.01
        )
        self.assertEqual(viol, 0)
        self.assertEqual(meta["search_fallbacks"], len(st.units))
        self.assertEqual(len(acts), len(st.units))


if __name__ == "__main__":
    unittest.main()
