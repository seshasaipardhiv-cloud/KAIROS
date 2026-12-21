import sys
import tempfile
import unittest
from pathlib import Path

import onnxruntime as ort
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from witness_ml.alphafire import build_alphafire_from_cfg
from witness_ml.config import load_tier_config
from witness_ml.distill import build_distilled_from_cfg
from witness_ml.export_onnx import export_and_verify_onnx
from witness_ml.mappo import build_mappo_from_cfg
from witness_ml.representation import SUMMARY_DIM, TOKEN_DIM
from witness_ml.repro import set_deterministic
from witness_ml.world_model import ACTION_FEAT_DIM, LatentWorldModel


class TestS8ExportParity(unittest.TestCase):
    def test_all_four_neural_models_export_and_match_onnxruntime_cpu(self) -> None:
        set_deterministic(81)
        cfg = load_tier_config("T0")
        max_c = int(cfg["scenario"]["max_candidates"])
        n_tok = int(cfg["scenario"]["max_front_tokens"]) + int(cfg["scenario"]["max_units"]) + max_c
        tol = float(cfg["eval"]["onnx_parity_tol"])

        toks = torch.randn(1, n_tok, TOKEN_DIM)
        vm = torch.ones(1, n_tok)
        fm = torch.ones(1, max_c)
        summ = torch.randn(1, SUMMARY_DIM)
        act_v = torch.randn(1, ACTION_FEAT_DIM)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            r_af = export_and_verify_onnx(
                build_alphafire_from_cfg(cfg),
                (toks, vm, fm),
                ["tokens", "valid_mask", "feasible_mask"],
                ["policy_logits", "value_quantiles"],
                base / "alphafire.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_af["parity_passed"])
            self.assertTrue(r_af["dynamic_batch"])
            self.assertIn(4, r_af["batches_verified"])
            # Explicit B=4 distinct-row onnxruntime check
            sess = ort.InferenceSession(str(base / "alphafire.onnx"), providers=["CPUExecutionProvider"])
            out_b4 = sess.run(
                ["policy_logits", "value_quantiles"],
                {
                    "tokens": np.random.default_rng(1).standard_normal((4, n_tok, TOKEN_DIM), dtype=np.float32),
                    "valid_mask": np.ones((4, n_tok), dtype=np.float32),
                    "feasible_mask": np.ones((4, max_c), dtype=np.float32),
                },
            )
            self.assertEqual(out_b4[0].shape, (4, max_c))
            self.assertEqual(out_b4[1].shape, (4, int(cfg["model"]["n_quantiles"])))
            self.assertTrue(np.all(np.diff(out_b4[1], axis=1) >= -1e-6))

            r_wm = export_and_verify_onnx(
                LatentWorldModel(latent_dim=cfg["model"]["latent_dim"], hidden_dim=cfg["model"]["hidden_dim"]),
                (summ, act_v),
                ["summary", "action_vec"],
                ["next_summary_pred", "reward_pred", "next_latent"],
                base / "world_model.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_wm["parity_passed"])
            self.assertIn(4, r_wm["batches_verified"])

            r_mp = export_and_verify_onnx(
                build_mappo_from_cfg(cfg),
                (toks, vm, fm),
                ["tokens", "valid_mask", "feasible_mask"],
                ["policy_logits", "state_value"],
                base / "mappo.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_mp["parity_passed"])
            self.assertIn(4, r_mp["batches_verified"])

            r_ds = export_and_verify_onnx(
                build_distilled_from_cfg(cfg),
                (toks, vm, fm),
                ["tokens", "valid_mask", "feasible_mask"],
                ["policy_logits"],
                base / "distilled_policy.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_ds["parity_passed"])
            self.assertIn(4, r_ds["batches_verified"])


if __name__ == "__main__":
    unittest.main()
