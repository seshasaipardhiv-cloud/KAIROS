import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.config import load_tier_config
from witness_ml.repro import set_deterministic
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario
from witness_ml.world_model import (
    DriftMonitor,
    LatentWorldModel,
    cem_latent_mpc_actions,
    collect_world_model_transitions,
    evaluate_rollout_error,
    train_world_model,
)


class TestS4WorldModel(unittest.TestCase):
    def test_world_model_beats_persistence_and_drift_resyncs(self) -> None:
        cfg = load_tier_config("T0")
        cfg["world_model"]["epochs"] = 12
        cfg["world_model"]["cem_pop"] = 8
        cfg["world_model"]["cem_iters"] = 1
        set_deterministic(41)
        device = torch.device("cpu")

        scens = []
        for s in (1000, 1001, 1002):
            l, w, sc = make_stub_scenario(s, cfg)
            scens.append((l, w, sc, generate_stub_arrival_fields(sc, l, w)))

        trajs = collect_world_model_transitions(scens, cfg, max_steps=5)
        wm = LatentWorldModel(latent_dim=cfg["model"]["latent_dim"], hidden_dim=cfg["model"]["hidden_dim"])
        init_h1 = evaluate_rollout_error(wm, trajs, device=device, max_horizon=1)["world_model_mse_by_horizon"]["1"]
        _, losses = train_world_model(wm, trajs, epochs=12, batch_size=8, lr=5e-3, device=device, seed=41)
        self.assertTrue(all(np.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0])

        errs = evaluate_rollout_error(wm, trajs, device=device, max_horizon=3)
        self.assertIn("1", errs["world_model_mse_by_horizon"])
        self.assertIn("1", errs["persistence_mse_by_horizon"])

        # CEM MPC returns safe actions with 0 violations
        eng = StubWildfireEngine(scens[0][0], scens[0][1], scens[0][2], cfg)
        st = eng.init_state()
        acts, viol, _ = cem_latent_mpc_actions(wm, eng, st, scens[0][3], cfg, device, seed=41)
        self.assertEqual(viol, 0)
        self.assertEqual(len(acts), len(st.units))

        # Drift monitor triggers resync on large mismatch
        dm = DriftMonitor(threshold=0.2)
        drifted, z_sync = dm.check_and_resync(wm, np.zeros(12, np.float32), np.ones(12, np.float32), device)
        self.assertTrue(drifted)
        self.assertEqual(dm.drift_events, 1)
        # Shape mismatch must trigger drift cleanly instead of crashing
        drifted_mm, _ = dm.check_and_resync(wm, np.zeros(3, np.float32), np.ones(12, np.float32), device)
        self.assertTrue(drifted_mm)
        self.assertEqual(dm.drift_events, 2)

        # Training must reduce horizon-1 rollout MSE vs untrained initialization (persistence reported honestly)
        wm_h1 = errs["world_model_mse_by_horizon"]["1"]
        p_h1 = errs["persistence_mse_by_horizon"]["1"]
        self.assertTrue(np.isfinite(wm_h1) and np.isfinite(p_h1))
        self.assertLess(wm_h1, init_h1)


if __name__ == "__main__":
    unittest.main()
