"""Execute N1-N4 gap tests, N5 deployment audit, and 8 rigor feature demos offline.

Does NOT train any new N1-N4 neural networks. Uses only existing models, simple
baselines, and deterministic synthetic diagnostics where real data are absent.
Writes outputs to docs/rigor/results/gap_gate_results.json and docs/rigor/plots/.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "ml"))

from rigor.conformal_posterior import conformal_arrival_intervals
from rigor.credit import compute_unit_credit
from rigor.deployment import audit_deployment_matrix
from rigor.failure_taxonomy import classify_run_failure
from rigor.ppc import evaluate_ppc, sample_gp_correlated_errors
from rigor.reachability import brute_force_reachable_mask, compute_unit_reachability
from rigor.scenario_grammar import assert_splits_disjoint, build_landscape_and_ros, sample_scenario_params
from rigor.sensitivity import run_sensitivity_analysis
from rigor.voi import evaluate_decision_voi
from models.posterior_generator import PosteriorGenerator  # type: ignore
from smc import run_defensive_smc, run_plain_pf  # type: ignore
from toy_planner import mtt_dijkstra  # type: ignore

OUT_DIR = ROOT / "docs" / "rigor" / "results"
PLOT_DIR = ROOT / "docs" / "rigor" / "plots"


def _run_n1_diagnostic() -> dict[str, Any]:
    """Synthetic-only residual predictability diagnostic (real-event N1 is BLOCKED)."""
    rows, cols = 12, 12
    train_p = [sample_scenario_params("train", i, rows=rows, cols=cols) for i in range(16)]
    test_p = [sample_scenario_params("eval", i, rows=rows, cols=cols) for i in range(12)]
    assert_splits_disjoint(train_p, test_p)

    def make_event_xy(params):
        land = build_landscape_and_ros(params)
        # Nominal physics ROS vs perturbed fuel-dependent true ROS (synthetic diagnostic)
        ros_nom = np.full((rows, cols), 0.35 + 0.03 * params.wind_speed_ms, dtype=np.float32)
        ros_true = np.clip(ros_nom * (0.75 + 0.18 * land["fuel_load_kgm2"] - 0.6 * land["m_dead"]), 0.08, 3.0).astype(np.float32)
        w_rad = np.deg2rad(params.wind_to_deg)
        wx = float((params.wind_speed_ms / 10.0) * np.sin(w_rad))
        wy = float((params.wind_speed_ms / 10.0) * np.cos(w_rad))
        t_nom = mtt_dijkstra(ros_nom, wind_xy=(wx, wy), ignitions=[params.ignition_rc], cell_m=params.cell_m)
        t_true = mtt_dijkstra(ros_true, wind_xy=(wx, wy), ignitions=[params.ignition_rc], cell_m=params.cell_m)
        fin = np.isfinite(t_nom) & np.isfinite(t_true)
        x = np.stack([
            land["fuel_load_kgm2"][fin],
            land["m_dead"][fin],
            land["slope_rad"][fin],
            np.full(int(np.sum(fin)), params.wind_speed_ms, dtype=np.float32),
            t_nom[fin],
        ], axis=1)
        res = (t_true[fin] - t_nom[fin]).astype(np.float64)
        return x, res, t_nom[fin].astype(np.float64), t_true[fin].astype(np.float64)

    x_tr_list, y_tr_list = [], []
    for p in train_p:
        x, y, _, _ = make_event_xy(p)
        x_tr_list.append(x)
        y_tr_list.append(y)
    gbr = GradientBoostingRegressor(max_depth=3, n_estimators=60, learning_rate=0.08, random_state=42)
    gbr.fit(np.vstack(x_tr_list), np.concatenate(y_tr_list))

    ev_mae_phys, ev_mae_gbr, ev_r2 = [], [], []
    for p in test_p:
        x, res, t_nom, t_true = make_event_xy(p)
        pred_res = gbr.predict(x)
        ev_mae_phys.append(float(np.mean(np.abs(t_true - t_nom))))
        ev_mae_gbr.append(float(np.mean(np.abs(t_true - (t_nom + pred_res)))))
        denom = float(np.sum((res - np.mean(res)) ** 2))
        ev_r2.append(float(1.0 - np.sum((res - pred_res) ** 2) / max(denom, 1e-9)))

    diffs = np.asarray(ev_mae_phys) - np.asarray(ev_mae_gbr)
    rng = np.random.default_rng(101)
    idx = rng.integers(0, len(test_p), size=(1000, len(test_p)))
    r2_boot = np.asarray(ev_r2)[idx].mean(axis=1)
    diff_boot = diffs[idx].mean(axis=1)
    return {
        "real_event_verdict": "BLOCKED",
        "reason": "Zero real wildfire events available (see docs/rigor/paired_data_audit.md).",
        "synthetic_diagnostic_only": True,
        "n_train_events": len(train_p),
        "n_test_events": len(test_p),
        "mae_physics_only_min": round(float(np.mean(ev_mae_phys)), 4),
        "mae_gbr_residual_min": round(float(np.mean(ev_mae_gbr)), 4),
        "mae_improvement_pct": round(100.0 * float(np.mean(diffs)) / max(float(np.mean(ev_mae_phys)), 1e-9), 2),
        "mae_improvement_ci95_min": [round(float(np.quantile(diff_boot, 0.025)), 4), round(float(np.quantile(diff_boot, 0.975)), 4)],
        "r2_residual_mean": round(float(np.mean(ev_r2)), 4),
        "r2_residual_ci95": [round(float(np.quantile(r2_boot, 0.025)), 4), round(float(np.quantile(r2_boot, 0.975)), 4)],
        "note": "Synthetic-only recovery check; NOT real-world N1 validation.",
    }


def _run_n2_benchmark() -> dict[str, Any]:
    """Benchmark existing PosteriorGenerator + SMC against real 40.0 ms T0 CPU budget."""
    budget_ms = 40.0  # Discovered from m3-decision/ml/configs/t0_cpu.yaml:91
    pg_weights = ROOT / "m2-physics" / "ml" / "artifacts" / "posterior_generator" / "weights.pt"
    has_weights = pg_weights.is_file()
    if has_weights:
        sd = torch.load(pg_weights, map_location="cpu", weights_only=False)
        hidden_ch = int(sd["net.0.weight"].shape[0])
        model = PosteriorGenerator(cond_chans=3, hidden_ch=hidden_ch)
        model.load_state_dict(sd)
    else:
        model = PosteriorGenerator(cond_chans=3, hidden_ch=32)
    model.eval()

    rng = np.random.default_rng(7)
    r, c = 16, 16
    true_prob = np.clip(np.exp(-((np.arange(r)[:, None] - 8) ** 2 + (np.arange(c)[None, :] - 8) ** 2) / 14.0), 0.0, 1.0).astype(np.float32)
    mask = (rng.uniform(0.0, 1.0, size=(r, c)) > 0.35).astype(np.float32)
    obs = (true_prob + rng.normal(0.0, 0.05, size=(r, c))).astype(np.float32) * mask
    ros_norm = np.full((r, c), 0.5, dtype=np.float32)
    prior_particles = np.clip(
        obs[None, :, :] + rng.normal(0.0, 0.25, size=(16, r, c)).astype(np.float32), 0.0, 1.0
    )

    def run_once(n_samples: int, n_steps: int, seed: int) -> tuple[float, float, float, float]:
        t0 = time.perf_counter()
        gen_p = model.sample(obs, mask, ros_norm, n_samples=n_samples, n_steps=n_steps, seed=seed)
        out = run_defensive_smc(prior_particles[:n_samples], gen_p, obs, mask, true_prob, seed=seed)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return dt_ms, float(out["ess"]), float(out["iou"]), float(out["mae"])

    # Cold start
    cold_ms, _, _, _ = run_once(16, 12, 1)
    for w in range(3):
        run_once(16, 12, 10 + w)

    tracemalloc.start()
    times_ms, ess_vals, ious, maes = [], [], [], []
    for k in range(25):
        dt, ess, iou, mae = run_once(16, 12, 100 + k)
        times_ms.append(dt)
        ess_vals.append(ess)
        ious.append(iou)
        maes.append(mae)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pf_t0 = time.perf_counter()
    pf_out = run_plain_pf(prior_particles, obs, mask, true_prob, seed=100)
    pf_ms = (time.perf_counter() - pf_t0) * 1000.0

    p95 = float(np.percentile(times_ms, 95))
    med = float(np.median(times_ms))
    verdict = "KILL" if p95 <= budget_ms else "PASS"
    return {
        "budget_ms_source": "m3-decision/ml/configs/t0_cpu.yaml:91 (eval.latency_budget_ms=40.0)",
        "replan_py_has_wall_clock_budget": False,
        "weights_loaded": has_weights,
        "grid": [r, c],
        "n_particles": 16,
        "n_denoising_steps": 12,
        "cold_start_ms": round(cold_ms, 3),
        "warm_median_ms": round(med, 3),
        "warm_p95_ms": round(p95, 3),
        "warm_max_ms": round(float(np.max(times_ms)), 3),
        "samples_per_sec": round(16.0 / max(med / 1000.0, 1e-9), 1),
        "ess_per_sec": round(float(np.mean(ess_vals)) / max(med / 1000.0, 1e-9), 1),
        "mean_ess_ratio": round(float(np.mean(ess_vals)) / 16.0, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_mae": round(float(np.mean(maes)), 4),
        "peak_python_bytes": int(peak_bytes),
        "plain_pf_ms": round(pf_ms, 3),
        "plain_pf_ess_ratio": round(float(pf_out["ess"]) / 16.0, 4),
        "plain_pf_iou": float(pf_out["iou"]),
        "plain_pf_mae": float(pf_out["mae"]),
        "verdict": verdict,
        "reason": (
            f"Full-step PosteriorGenerator + SMC warm P95={p95:.2f} ms <= 40.0 ms T0 CPU budget -> KILL N2."
            if verdict == "KILL"
            else f"Full-step PosteriorGenerator + SMC warm P95={p95:.2f} ms > 40.0 ms T0 CPU budget -> distillation warranted."
        ),
    }


def _run_n3_ppc_diagnostic() -> dict[str, Any]:
    """Synthetic PPC diagnostic under ASSUMED correlated error vs uniform perturbation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(2026)
    n_events = 20
    obs_gp, ens_unif, ens_gp = [], [], []
    for i in range(n_events):
        # ASSUMED true weather error field: spatially correlated RBF GP (std=1.5, len=3.0)
        y = sample_gp_correlated_errors((10, 10), 1, std=1.5, length_scale=3.0, seed=1000 + i)[0]
        # Existing uniform i.i.d. perturbation baseline (too narrow / uncorrelated)
        eu = rng.uniform(-1.0, 1.0, size=(24, 10, 10))
        # ASSUMED GP correlated fallback (NOT empirically learned)
        eg = sample_gp_correlated_errors((10, 10), 24, std=1.5, length_scale=3.0, seed=2000 + i)
        obs_gp.append(y)
        ens_unif.append(eu)
        ens_gp.append(eg)

    ppc_unif = evaluate_ppc(obs_gp, ens_unif, alpha=0.10, n_boot=300, seed=17)
    ppc_gp = evaluate_ppc(obs_gp, ens_gp, alpha=0.10, n_boot=300, seed=17)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, res, title, col in (
        (axes[0], ppc_unif, "Uniform i.i.d. (synthetic stress)", "#d9534f"),
        (axes[1], ppc_gp, "ASSUMED GP Fallback", "#2a9d8f"),
    ):
        edges = np.array(res["rank_hist_edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.bar(centers, res["rank_hist_counts"], width=(edges[1] - edges[0]) * 0.9, color=col, alpha=0.85)
        ax.set_title(f"{title}\ncov90={res['empirical_coverage']:.3f}, KS p={res['event_blocked_ks_pval_median']:.3f}")
        ax.set_xlabel("Randomized PIT")
    axes[0].set_ylabel("Count (pooled display; KS is event-blocked)")
    fig.suptitle("N3 Synthetic PPC Diagnostic (NOT Real Paired Forecast-Obs Data)")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "n3_ppc_rank_hist.png", dpi=140)
    plt.close(fig)

    return {
        "real_paired_data_verdict": "BLOCKED",
        "reason": "Zero real paired forecast-observation data (docs/rigor/paired_data_audit.md). Do NOT train learned N3.",
        "assumed_gp_fallback_tag": "ASSUMED",
        "uniform_baseline_ppc": ppc_unif,
        "assumed_gp_fallback_ppc": ppc_gp,
        "plot": "docs/rigor/plots/n3_ppc_rank_hist.png",
    }


def _run_n4_diagnostic() -> dict[str, Any]:
    """Synthetic planted-confounder + negative-control check (real-event N4 is BLOCKED)."""
    rows, cols = 10, 10
    train_p = [sample_scenario_params("train", i, rows=rows, cols=cols) for i in range(16)]
    test_p = [sample_scenario_params("eval", i, rows=rows, cols=cols) for i in range(12)]
    assert_splits_disjoint(train_p, test_p)
    rng = np.random.default_rng(77)

    def make_residuals(params, suppress: bool):
        land = build_landscape_and_ros(params)
        near_road = land["road_mask"].astype(np.float64)
        noise = rng.normal(0.0, 0.05, size=(rows, cols))
        res = (-0.25 * near_road if suppress else 0.0) + noise
        return near_road.ravel(), res.ravel()

    # Negative control: zero suppression -> correlation should be near 0
    neg_corrs = []
    for p in test_p:
        x, y = make_residuals(p, suppress=False)
        if np.std(x) > 0:
            neg_corrs.append(float(stats.spearmanr(x, y).statistic))
    # Planted suppression diagnostic
    pos_corrs = []
    for p in test_p:
        x, y = make_residuals(p, suppress=True)
        if np.std(x) > 0:
            pos_corrs.append(float(stats.spearmanr(x, y).statistic))

    return {
        "real_event_verdict": "BLOCKED",
        "dinesh_md_present": False,
        "reason": "Zero real perimeter/suppression records exist; Dinesh.md absent from repository.",
        "negative_control_mean_spearman": round(float(np.mean(neg_corrs)), 4),
        "planted_suppression_mean_spearman": round(float(np.mean(pos_corrs)), 4),
        "causal_claim": False,
        "note": "Correlation with road/asset proxies is NOT causal evidence of suppression.",
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Feature demos for report completeness
    base_cfg = {"spread_mult": 1.0, "obs_latency_min": 10.0, "unit_speed": 1.5, "wind_speed_ms": 6.0}
    sens = run_sensitivity_analysis(
        base_cfg,
        [1, 2, 3, 4],
        lambda cfg, sd: {
            "J": 12.0 * cfg["spread_mult"] + 0.6 * cfg["wind_speed_ms"] + 0.08 * cfg["obs_latency_min"] - 1.1 * cfg["unit_speed"],
            "ha_lost": 20.0 * cfg["spread_mult"] + 0.8 * cfg["wind_speed_ms"],
            "feasible": cfg["obs_latency_min"] <= 20.0,
            "reachable_frac": min(1.0, 0.45 * cfg["unit_speed"] / max(cfg["spread_mult"], 0.1)),
        },
        plot_path=PLOT_DIR / "sensitivity_tornado.png",
    )

    credit_demo = compute_unit_credit([0, 1, 2], [10, 11, 12], lambda c, s: 25.0 - sum({0: 4.0, 1: 6.0, 2: 0.0}[u] for u in c), method="auto")
    voi_demo = evaluate_decision_voi(
        [10, 11, 12, 13],
        decision_time_min=20.0,
        obs_available_time_fn=lambda s: 12.0,
        plan_eval_fn=lambda s, has_obs: {"J": 12.0 if has_obs else 15.0, "ha_lost": 6.0 if has_obs else 8.5, "feasible": True},
        obs_cost_J=0.5,
    )
    n5 = audit_deployment_matrix(ROOT)

    results = {
        "n1_hybrid_forecaster": _run_n1_diagnostic(),
        "n2_distilled_sampler": _run_n2_benchmark(),
        "n3_forecast_error_generator": _run_n3_ppc_diagnostic(),
        "n4_suppression_deconfounding": _run_n4_diagnostic(),
        "n5_deployment_audit": n5,
        "feature_demos": {
            "sensitivity": sens,
            "unit_credit_exact_shapley": credit_demo,
            "voi_demo": voi_demo,
        },
    }
    out_path = OUT_DIR / "gap_gate_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print("N1:", results["n1_hybrid_forecaster"]["real_event_verdict"], "| synth MAE imp%:", results["n1_hybrid_forecaster"]["mae_improvement_pct"])
    print("N2:", results["n2_distilled_sampler"]["verdict"], "| warm P95 ms:", results["n2_distilled_sampler"]["warm_p95_ms"])
    print("N3:", results["n3_forecast_error_generator"]["real_paired_data_verdict"], "| unif cov90:", results["n3_forecast_error_generator"]["uniform_baseline_ppc"]["empirical_coverage"], "| gp cov90:", results["n3_forecast_error_generator"]["assumed_gp_fallback_ppc"]["empirical_coverage"])
    print("N4:", results["n4_suppression_deconfounding"]["real_event_verdict"], "| neg_rho:", results["n4_suppression_deconfounding"]["negative_control_mean_spearman"], "| pos_rho:", results["n4_suppression_deconfounding"]["planted_suppression_mean_spearman"])
    print("N5:", n5["summary"], "| physics_only_ok:", n5["physics_only_fallback_available"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
