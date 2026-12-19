import sys
import tempfile
import unittest
from pathlib import Path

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
        n_tok = 8 + int(cfg["scenario"]["max_units"]) + max_c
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

            r_wm = export_and_verify_onnx(
                LatentWorldModel(latent_dim=cfg["model"]["latent_dim"], hidden_dim=cfg["model"]["hidden_dim"]),
                (summ, act_v),
                ["summary", "action_vec"],
                ["next_summary_pred", "reward_pred", "next_latent"],
                base / "world_model.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_wm["parity_passed"])

            r_mp = export_and_verify_onnx(
                build_mappo_from_cfg(cfg),
                (toks, vm, fm),
                ["tokens", "valid_mask", "feasible_mask"],
                ["policy_logits", "state_value"],
                base / "mappo.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_mp["parity_passed"])

            r_ds = export_and_verify_onnx(
                build_distilled_from_cfg(cfg),
                (toks, vm, fm),
                ["tokens", "valid_mask", "feasible_mask"],
                ["policy_logits"],
                base / "distilled_policy.onnx",
                parity_tol=tol,
            )
            self.assertTrue(r_ds["parity_passed"])


if __name__ == "__main__":
    unittest.main()
