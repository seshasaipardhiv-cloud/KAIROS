from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from models.defect_model import DataDefectModel, modulate_trust
from models.fire_np import FireNP, sample_synthetic_ros_tasks
from models.regime_encoder import RegimeEncoder, augment_weather_window, infonce_loss


def test_defect_model_interface_and_trust_modulation() -> None:
    m = DataDefectModel(in_chans=4, base_ch=8, num_kinds=7)
    layers = np.random.default_rng(0).normal(0, 1, size=(4, 16, 16)).astype(np.float32)
    det = m.detect(layers)
    assert det["defect_prob"].shape == (16, 16)
    assert det["kind_logits"].shape == (7,)
    vm = np.ones((16, 16), dtype=np.float32)
    vm[2:5, 2:5] = 0.0
    inp = m.inpaint(layers, vm)
    assert inp.shape == layers.shape
    assert np.allclose(inp[:, 0, 0], layers[:, 0, 0])
    trust = np.ones((16, 16), dtype=np.float32)
    t_mod = modulate_trust(trust, det["defect_prob"])
    assert (t_mod >= 0.0).all() and (t_mod <= 1.0).all()


def test_regime_encoder_interface_and_infonce() -> None:
    m = RegimeEncoder(in_chans=6, hidden_dim=16, embed_dim=12, n_regimes=4)
    w = np.random.default_rng(1).normal(0, 1, size=(8, 6)).astype(np.float32)
    emb = m.encode(w)
    assert emb.shape == (12,)
    assert 0 <= m.regime(w) < 4
    batch = torch.randn(6, 8, 6)
    loss = infonce_loss(m(augment_weather_window(batch)), m(augment_weather_window(batch)))
    assert torch.isfinite(loss)


def test_fire_np_zero_gradient_adapt() -> None:
    m = FireNP(feat_dim=4, hidden_dim=24, num_heads=4)
    xs, ys = sample_synthetic_ros_tasks(n_tasks=2, n_cells=16, feat_dim=4, seed=9)
    ctx = [{"cell_features": xs[0, i], "observed_arrival_min": float(ys[0, i, 0])} for i in range(6)]
    out = m.adapt(ctx, xs[0, 6:])
    assert out["mult_mean"].shape == (10,)
    assert out["mult_sigma"].shape == (10,)
    assert (out["mult_sigma"] > 0.0).all()
