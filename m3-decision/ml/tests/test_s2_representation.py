import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.config import load_tier_config
from witness_ml.representation import SetTransformerEncoder, TOKEN_DIM, build_tokens
from witness_ml.repro import set_deterministic
from witness_ml.safety import build_candidate_segments
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario


class TestS2Representation(unittest.TestCase):
    def test_permutation_invariance_and_equivariance(self) -> None:
        set_deterministic(123)
        cfg = load_tier_config("T0")
        enc = SetTransformerEncoder(
            in_dim=TOKEN_DIM,
            d_model=cfg["model"]["d_model"],
            n_heads=cfg["model"]["n_heads"],
            n_layers=cfg["model"]["n_layers"],
        )
        enc.eval()

        rng = np.random.Generator(np.random.PCG64(123))
        tokens = rng.normal(0.0, 1.0, size=(1, 12, TOKEN_DIM)).astype(np.float32)
        valid = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=np.float32)
        perm = np.array([4, 1, 8, 0, 6, 3, 2, 7, 5, 11, 9, 10])

        with torch.no_grad():
            h1, p1 = enc(torch.from_numpy(tokens), torch.from_numpy(valid))
            h2, p2 = enc(torch.from_numpy(tokens[:, perm, :]), torch.from_numpy(valid[:, perm]))
        # Pooled embedding strictly permutation invariant
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)
        # Per-token embeddings strictly permutation equivariant
        torch.testing.assert_close(h1[:, perm, :], h2, rtol=1e-5, atol=1e-5)

    def test_variable_unit_counts_and_arrival_features(self) -> None:
        cfg = load_tier_config("T0")
        shapes = []
        for n_u in (1, 3):
            land, wea, scen = make_stub_scenario(1005, cfg, overrides={"n_units": n_u})
            arr = generate_stub_arrival_fields(scen, land, wea)
            eng = StubWildfireEngine(land, wea, scen, cfg)
            st = eng.init_state()
            cands = build_candidate_segments(eng, st, arr, cfg["scenario"]["max_candidates"])
            out = build_tokens(eng, st, arr, cands, active_unit_idx=0)
            self.assertEqual(out["unit_count"], n_u)
            self.assertEqual(out["tokens"].shape[1], TOKEN_DIM)
            self.assertFalse(np.isnan(out["tokens"]).any())
            shapes.append(out["tokens"].shape)
        self.assertEqual(shapes[0], shapes[1])


if __name__ == "__main__":
    unittest.main()
