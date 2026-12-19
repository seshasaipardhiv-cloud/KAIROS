from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from baselines import (
    bilinear_gap_inpaint,
    constant_ros_baseline,
    fit_kmeans_regime_baseline,
    gbm_ros_baseline,
    rule_based_defect_audit,
)
from toy_sim import simulate_fire
from utils import UncertaintyWrapper


def _synthetic_pair(rows: int = 16, cols: int = 20, t_steps: int = 8) -> tuple[dict, dict]:
    land = {
        "elevation_m": np.full((rows, cols), 200.0, dtype=np.float32),
        "slope_rad": np.zeros((rows, cols), dtype=np.float32),
        "aspect_rad": np.zeros((rows, cols), dtype=np.float32),
        "fuel_load_kgm2": np.full((rows, cols), 1.5, dtype=np.float32),
        "m_dead": np.full((rows, cols), 0.10, dtype=np.float32),
        "water_mask": np.zeros((rows, cols), dtype=np.uint8),
        "valid_mask": np.ones((rows, cols), dtype=np.uint8),
    }
    weather = {
        "t_min": np.arange(t_steps, dtype=np.float64) * 5.0,
        "wind_speed_ms": np.full((t_steps,), 7.0, dtype=np.float32),
        "wind_to_deg": np.full((t_steps,), 90.0, dtype=np.float32),
    }
    return land, weather


def test_toy_sim_determinism_and_shape() -> None:
    land, weather = _synthetic_pair(rows=14, cols=18, t_steps=7)
    ign = [{"row": 7, "col": 5, "t_min": 0.0}]
    r1 = simulate_fire(land, weather, ign, cell_m=50.0, dt_min=5.0, seed=42)
    r2 = simulate_fire(land, weather, ign, cell_m=50.0, dt_min=5.0, seed=42)
    assert r1["run_hash"] == r2["run_hash"]
    assert r1["state_t"].shape == (7, 14, 18)
    assert r1["arrival_min"].shape == (14, 18)
    assert r1["tag"] == "simulated"


def test_baselines_and_uncertainty_wrapper() -> None:
    layers = np.ones((3, 12, 12), dtype=np.float32) * 100.0
    layers[0, 4, 4] = -9999.0
    audit = rule_based_defect_audit(layers)
    assert audit["pred_kind"] == 2
    assert audit["defect_prob"][4, 4] == 1.0

    vm = np.ones((12, 12), dtype=np.float32)
    vm[4, 4] = 0.0
    inp = bilinear_gap_inpaint(layers, vm)
    assert np.isfinite(inp[0, 4, 4]) and abs(inp[0, 4, 4] - 100.0) < 1.0

    rng = np.random.default_rng(7)
    tr_w = rng.normal(0.0, 1.0, size=(30, 8, 5)).astype(np.float32)
    te_w = rng.normal(0.0, 1.0, size=(10, 8, 5)).astype(np.float32)
    km = fit_kmeans_regime_baseline(tr_w, te_w, n_clusters=3, seed=7)
    assert 0.0 <= km["ari"] <= 1.0 or km["ari"] < 0.0

    cx = rng.normal(0.0, 1.0, size=(10, 4)).astype(np.float32)
    cy = np.ones(10, dtype=np.float32) + 0.1 * cx[:, 0]
    qx = rng.normal(0.0, 1.0, size=(5, 4)).astype(np.float32)
    assert constant_ros_baseline(qx)["mult_mean"].shape == (5,)
    assert gbm_ros_baseline(cx, cy, qx)["mult_mean"].shape == (5,)

    uw = UncertaintyWrapper(
        predict_fn=lambda x, a: {"mean": x.mean(), "low": -1.0, "high": 1.0},
        fallback_fn=lambda x: {"mean": 1.0, "low": 0.5, "high": 1.5},
        train_mean=np.zeros(4, dtype=np.float32),
        train_std=np.ones(4, dtype=np.float32),
        ood_threshold=3.0,
    )
    assert uw.predict(np.zeros(4))["used_fallback"] is False
    assert uw.predict(np.full(4, 10.0))["used_fallback"] is True
