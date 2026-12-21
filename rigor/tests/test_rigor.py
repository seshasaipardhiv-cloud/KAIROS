"""Automated regression tests for all 8 KAIROS rigor features + N5 deployment audit."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rigor.conformal_posterior import conformal_arrival_intervals, conformal_binary_posterior_sets
from rigor.credit import compute_unit_credit
from rigor.deployment import audit_deployment_matrix
from rigor.failure_taxonomy import classify_run_failure
from rigor.ppc import evaluate_ppc, sample_gp_correlated_errors
from rigor.reachability import brute_force_reachable_mask, compute_unit_reachability
from rigor.scenario_grammar import assert_splits_disjoint, build_landscape_and_ros, sample_scenario_params
from rigor.sensitivity import run_sensitivity_analysis
from rigor.voi import evaluate_decision_voi


def test_scenario_grammar_reproducible_and_disjoint() -> None:
    p1 = sample_scenario_params("eval", 3, rows=12, cols=14, cell_m=80.0, dt_min=15.0)
    p2 = sample_scenario_params("eval", 3, rows=12, cols=14, cell_m=80.0, dt_min=15.0)
    assert p1 == p2 and p1.digest() == p2.digest()
    assert abs((p1.wind_from_deg + 180.0) % 360.0 - p1.wind_to_deg) < 1e-3

    tr = [sample_scenario_params("train", i) for i in range(6)]
    tu = [sample_scenario_params("tune", i) for i in range(4)]
    ev = [sample_scenario_params("eval", i) for i in range(6)]
    st = [sample_scenario_params("stress", i) for i in range(4)]
    assert_splits_disjoint(tr, tu, ev, st)

    land = build_landscape_and_ros(p1)
    assert land["elevation_m"].shape == (12, 14)
    assert land["elevation_m"].flags["C_CONTIGUOUS"]

    # Leakage detection triggers on overlap
    with pytest.raises(ValueError, match="leakage"):
        assert_splits_disjoint(tr, [tr[0]])


def test_ppc_distinguishes_calibrated_vs_overconfident_and_underdispersed() -> None:
    rng = np.random.default_rng(7)
    n_ev = 24
    obs_cal, ens_cal, ens_over, ens_under = [], [], [], []
    for _ in range(n_ev):
        y = rng.normal(0.0, 1.0, size=(8, 8))
        e = rng.normal(0.0, 1.0, size=(40, 8, 8))
        obs_cal.append(y)
        ens_cal.append(e)
        ens_over.append(e * 0.25)   # sharply overconfident (too narrow)
        ens_under.append(e * 3.0)   # wildly underconfident / overdispersed

    r_cal = evaluate_ppc(obs_cal, ens_cal, alpha=0.10, n_boot=200, seed=11)
    r_over = evaluate_ppc(obs_cal, ens_over, alpha=0.10, n_boot=200, seed=11)
    r_under = evaluate_ppc(obs_cal, ens_under, alpha=0.10, n_boot=200, seed=11)

    assert 0.80 <= r_cal["empirical_coverage"] <= 0.96
    assert r_over["empirical_coverage"] < 0.50  # exposes overconfidence
    assert r_under["empirical_coverage"] > 0.98  # exposes overdispersion
    assert r_cal["rank_hist_norm_entropy"] > r_over["rank_hist_norm_entropy"]


def test_gp_correlated_errors_have_positive_spatial_autocorr() -> None:
    g = sample_gp_correlated_errors((12, 12), n_samples=16, std=1.0, length_scale=3.0, seed=5)
    assert g.shape == (16, 12, 12)
    ac = np.corrcoef(g[:, :, :-1].ravel(), g[:, :, 1:].ravel())[0, 1]
    assert ac > 0.6


def test_unit_credit_exact_shapley_and_dummy_unit_zero() -> None:
    # Unit 0 saves 3.0, Unit 1 saves 5.0, Unit 2 is a dummy contributing 0.0
    contrib = {0: 3.0, 1: 5.0, 2: 0.0}

    def eval_fn(coalition: tuple[int, ...], seed: int) -> float:
        noise = 0.01 * (seed % 3 - 1)
        return 20.0 + noise - sum(contrib[u] for u in coalition)

    res = compute_unit_credit([0, 1, 2], [1, 2, 3, 4], eval_fn, method="auto")
    assert res["exact_shapley"] is True
    assert res["efficiency_residual"] == 0.0
    by_u = {row["unit_id"]: row["mean_credit"] for row in res["units"]}
    assert by_u[0] == pytest.approx(3.0, abs=1e-6)
    assert by_u[1] == pytest.approx(5.0, abs=1e-6)
    assert by_u[2] == pytest.approx(0.0, abs=1e-6)

    # > 8 units auto-selects explicitly labelled LOO fallback
    res_big = compute_unit_credit(list(range(9)), [1, 2], lambda c, s: 10.0 - len(c), method="auto")
    assert res_big["exact_shapley"] is False
    assert "fallback" in res_big["method"]


def test_conformal_posterior_binary_and_arrival_intervals() -> None:
    rng = np.random.default_rng(19)
    cal_p = np.clip(rng.uniform(0.1, 0.9, size=40), 0, 1)
    cal_y = (rng.uniform(0, 1, size=40) < cal_p).astype(int)
    cal_e = np.array([f"c_{i // 10}" for i in range(40)])
    te_p = np.clip(rng.uniform(0.1, 0.9, size=40), 0, 1)
    te_y = (rng.uniform(0, 1, size=40) < te_p).astype(int)
    te_e = np.array([f"t_{i // 10}" for i in range(40)])
    b_res = conformal_binary_posterior_sets(cal_p, cal_y, cal_e, te_p, te_y, te_e, alpha=0.10)
    assert b_res["event_disjoint"] is True

    # Event-level arrival conformal
    cal_mu = [np.zeros((4, 4)) for _ in range(20)]
    cal_sg = [np.ones((4, 4)) for _ in range(20)]
    cal_tr = [rng.normal(0.0, 1.0, size=(4, 4)) for _ in range(20)]
    te_mu = [np.zeros((4, 4)) for _ in range(20)]
    te_sg = [np.ones((4, 4)) for _ in range(20)]
    te_tr = [rng.normal(0.0, 1.0, size=(4, 4)) for _ in range(20)]
    a_res = conformal_arrival_intervals(
        cal_mu, cal_sg, cal_tr, [f"c{i}" for i in range(20)],
        te_mu, te_sg, te_tr, [f"t{i}" for i in range(20)],
        alpha=0.15,
    )
    assert a_res["n_cal_events"] == 20
    assert a_res["event_simultaneous_coverage"] >= 0.65

    # Overlap must raise ValueError
    with pytest.raises(ValueError, match="disjoint"):
        conformal_arrival_intervals(
            cal_mu[:2], cal_sg[:2], cal_tr[:2], ["e0", "e1"],
            te_mu[:2], te_sg[:2], te_tr[:2], ["e1", "e2"],
        )


def test_sensitivity_tornado_preserves_baseline_and_ranks_drivers(tmp_path: Path) -> None:
    base_cfg = {"spread_mult": 1.0, "obs_latency_min": 10.0, "unit_speed": 1.5, "wind_speed_ms": 6.0}
    orig = copy.deepcopy(base_cfg)

    def eval_fn(cfg: dict, sd: int) -> dict:
        j = 10.0 * cfg["spread_mult"] + 0.5 * cfg["wind_speed_ms"] + 0.05 * cfg["obs_latency_min"] - 0.8 * cfg["unit_speed"]
        return {"J": j, "ha_lost": j * 2.0, "feasible": cfg["obs_latency_min"] < 20.0}

    res = run_sensitivity_analysis(base_cfg, [1, 2, 3], eval_fn, plot_path=tmp_path / "tornado.png")
    assert base_cfg == orig
    assert len(res["rows"]) == 7
    assert (tmp_path / "tornado.png").is_file()
    assert res["dominant_driver"] in ("spread_+20pct", "spread_-20pct")


def test_voi_zero_for_useless_sensor_and_blocks_future_leakage() -> None:
    res = evaluate_decision_voi(
        [1, 2, 3, 4],
        decision_time_min=20.0,
        obs_available_time_fn=lambda s: 15.0,
        plan_eval_fn=lambda s, has_obs: {"J": 10.0 + (s % 2), "ha_lost": 5.0},
        obs_cost_J=0.0,
    )
    assert res["mean_net_voi_J"] == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError, match="leakage"):
        evaluate_decision_voi(
            [1],
            decision_time_min=10.0,
            obs_available_time_fn=lambda s: 12.0,
            plan_eval_fn=lambda s, has_obs: {"J": 5.0},
        )


def test_reachability_matches_brute_force_and_respects_fire_arrival() -> None:
    fire_arr = np.full((6, 6), 100.0, dtype=np.float64)
    fire_arr[2, 2:] = 1.0  # fast burning wall blocking row 2 cols 2..5
    slope = np.zeros((6, 6), dtype=np.float64)
    slope[4, 1] = 45.0  # impassable steep cell
    barrier = np.zeros((6, 6), dtype=np.uint8)
    barrier[3, 3] = 1

    dij = compute_unit_reachability(
        (0, 0), fire_arr, slope, barrier,
        cell_m=100.0, unit_speed_mps=1.0, max_slope_deg=35.0, horizon_min=20.0, safety_margin_min=1.0,
    )
    bf = brute_force_reachable_mask(
        (0, 0), fire_arr, slope, barrier,
        cell_m=100.0, unit_speed_mps=1.0, max_slope_deg=35.0, horizon_min=20.0, safety_margin_min=1.0,
    )
    assert np.array_equal(dij["reachable_mask"], bf)
    assert not dij["reachable_mask"][2, 3]
    assert not dij["reachable_mask"][4, 1]
    assert dij["ui_overlay"]["layer"] == "reachability"


def test_failure_taxonomy_diagnoses_all_five_faults() -> None:
    assert classify_run_failure({"corrupt_input": True})["dominant_cause"] == "data_provenance"
    assert classify_run_failure({"posterior_cov_error": 0.35})["dominant_cause"] == "observation_inference"
    assert classify_run_failure({"plan_feasible": False})["dominant_cause"] == "planning"
    assert classify_run_failure({"unreachable_assignments": 2})["dominant_cause"] == "dispatch_execution"
    luck = classify_run_failure({"realized_J": 18.0, "expected_J_under_plan": 10.0, "oracle_full_info_J": 9.5})
    assert luck["dominant_cause"] == "luck_stochastic"


def test_deployment_matrix_and_physics_only_fallback() -> None:
    mat = audit_deployment_matrix(ROOT)
    assert mat["physics_only_fallback_available"] is True
    assert mat["summary"]["total_models"] == 14
