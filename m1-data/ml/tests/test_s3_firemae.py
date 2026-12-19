from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from models.firemae_model import FireMAE, FireMAEConfig
from utils import count_params


def test_firemae_tier_param_ranges_and_contract_encode() -> None:
    t0_cfg = json.loads((ML_ROOT / "models" / "firemae" / "T0" / "config.json").read_text(encoding="utf-8"))
    t1_cfg = json.loads((ML_ROOT / "models" / "firemae" / "T1" / "config.json").read_text(encoding="utf-8"))
    m0 = FireMAE(FireMAEConfig(**{k: t0_cfg[k] for k in ("in_chans", "patch_t", "patch_h", "patch_w", "embed_dim", "depth", "num_heads", "decoder_dim", "decoder_depth", "mlp_ratio", "compute_tier")}))
    p0 = count_params(m0)
    assert 5_000_000 <= p0 <= 15_000_000, f"T0 params out of range: {p0}"

    m1 = FireMAE(FireMAEConfig(**{k: t1_cfg[k] for k in ("in_chans", "patch_t", "patch_h", "patch_w", "embed_dim", "depth", "num_heads", "decoder_dim", "decoder_depth", "mlp_ratio", "compute_tier")}))
    p1 = count_params(m1)
    assert 30_000_000 <= p1 <= 100_000_000, f"T1 params out of range: {p1}"

    # Verify all 5 masking strategies and contract encode() on tiny CPU config
    small = FireMAE(FireMAEConfig(in_chans=8, patch_t=3, patch_h=8, patch_w=8, embed_dim=32, depth=1, num_heads=4, decoder_dim=32, decoder_depth=1))
    x = torch.rand(2, 6, 8, 32, 32)
    for strat in ("random", "block", "whole_time_slice", "sensor_coarse", "unobserved_region"):
        out = small.forward_mae(x, strategy=strat)  # type: ignore[arg-type]
        assert torch.isfinite(out["loss"])

    tokens, cell = small.encode(
        landscape_tensor=np.zeros((3, 32, 32), dtype=np.float32),
        weather_window=np.zeros((6, 3), dtype=np.float32),
        fire_history=np.zeros((6, 32, 32), dtype=np.int8),
        obs_masks=np.ones((6, 32, 32), dtype=np.uint8),
    )
    assert tokens.ndim == 2 and tokens.shape[1] == 32
    assert cell.shape == (32, 32, 32)
