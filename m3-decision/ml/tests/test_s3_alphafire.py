import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.alphafire import (
    alphafire_actions,
    build_alphafire_from_cfg,
    collect_warmstart_samples,
    cvar_from_quantiles,
    run_expert_iteration,
    train_alphafire_on_samples,
)
from witness_ml.config import config_hash, load_tier_config
from witness_ml.ood import OODDetector
from witness_ml.repro import load_checkpoint, save_checkpoint, set_deterministic
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestS3AlphaFire(unittest.TestCase):
    def test_cvar_lower_tail_calculation(self) -> None:
        q = np.array([-10.0, -5.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(cvar_from_quantiles(q, alpha=0.25), -7.5, places=6)

    def test_warmstart_expert_iter_zero_violations_checkpoint_resume_and_ood_fallback(self) -> None:
        cfg = load_tier_config("T0")
        cfg["alphafire"]["mcts_simulations"] = 4
        cfg["alphafire"]["warmstart_epochs"] = 2
        cfg["alphafire"]["expert_iters"] = 1
        cfg["alphafire"]["epochs_per_iter"] = 2

        set_deterministic(77)
        device = torch.device("cpu")
        scens = []
        for s in (1000, 1001):
            land, wea, scen = make_stub_scenario(s, cfg)
            arr = generate_stub_arrival_fields(scen, land, wea)
            scens.append((land, wea, scen, arr))

        samples, summaries = collect_warmstart_samples(scens, cfg, max_steps_per_scenario=2)
        self.assertGreater(len(samples), 0)
        ood = OODDetector.fit(summaries)

        net = build_alphafire_from_cfg(cfg)
        opt, losses = train_alphafire_on_samples(net, samples, epochs=2, batch_size=8, lr=3e-3, device=device, seed=77)
        self.assertTrue(all(np.isfinite(l) for l in losses))

        # Resume-safe checkpoint round-trip
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "af.pt"
            save_checkpoint(ck, net, opt, epoch=2, metrics={"loss": losses[-1]}, seed=77, cfg_hash=config_hash(cfg))
            net2 = build_alphafire_from_cfg(cfg)
            opt2 = torch.optim.Adam(net2.parameters(), lr=3e-3)
            meta = load_checkpoint(ck, net2, opt2)
            self.assertEqual(meta["epoch"], 2)
            for p1, p2 in zip(net.parameters(), net2.parameters()):
                torch.testing.assert_close(p1, p2)

        # Expert iteration runs cleanly
        _, ex_losses = run_expert_iteration(net, scens, cfg, device, samples, seed=77, max_steps_per_scenario=1)
        self.assertTrue(all(np.isfinite(l) for l in ex_losses))

        # Zero gate violations on held-out eval scenario
        e_land, e_wea, e_scen = make_stub_scenario(9000, cfg)
        e_arr = generate_stub_arrival_fields(e_scen, e_land, e_wea)
        eng = StubWildfireEngine(e_land, e_wea, e_scen, cfg)
        st = eng.init_state()
        acts, viol, used_fb = alphafire_actions(net, eng, st, e_arr, cfg, device, ood_detector=ood)
        self.assertEqual(viol, 0)
        self.assertEqual(len(acts), len(st.units))
        self.assertIsInstance(used_fb, bool)

        # Extreme OOD input triggers physics/heuristic fallback cleanly
        ood_bad = OODDetector(mean=np.zeros(summaries.shape[1], np.float32), std=np.ones(summaries.shape[1], np.float32), max_z_threshold=0.01, mean_z2_threshold=0.01)
        acts_fb, viol_fb, used_fb2 = alphafire_actions(net, eng, st, e_arr, cfg, device, ood_detector=ood_bad)
        self.assertTrue(used_fb2)
        self.assertEqual(viol_fb, 0)
        self.assertEqual(len(acts_fb), len(st.units))


if __name__ == "__main__":
    unittest.main()
