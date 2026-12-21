"""Generate publication-grade Phase 5.1 diagnostic plots (offline, Matplotlib Agg)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "experiments" / "phase5_1" / "metrics"
PLOTS = ROOT / "experiments" / "phase5_1" / "plots"

BG = "#0f172a"
PANEL = "#1e293b"
FG = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "#334155"
C_BLUE = "#38bdf8"
C_TEAL = "#2dd4bf"
C_AMBER = "#fbbf24"
C_RED = "#f87171"
C_PURPLE = "#a78bfa"
C_GREEN = "#4ade80"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)


def plot_instruction_audit():
    d = json.loads((MET / "instruction_dataset_audit.json").read_text(encoding="utf-8"))
    ds = d["datasets"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=BG)
    labels = [x["source_id"].replace(".csv", "") for x in ds]
    x = np.arange(len(labels))
    ret = [x["status_counts"].get("retained_safe_instructional", 0) for x in ds]
    qua = [x["status_counts"].get("quarantined_needs_review", 0) for x in ds]
    exc = [x["status_counts"].get("excluded", 0) for x in ds]
    w = 0.55
    axes[0].bar(x, ret, w, label="Retained (INSTRUCTIONAL TEXT)", color=C_TEAL)
    axes[0].bar(x, qua, w, bottom=ret, label="Quarantined", color=C_AMBER)
    axes[0].bar(x, exc, w, bottom=np.array(ret) + np.array(qua), label="Excluded", color=C_RED)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[0], "Audit Disposition (5,000 rows each)", "", "Row Count")

    flags = ["placeholder_or_omitted", "fabricated_table_or_csv_output", "truncated_or_unbalanced_fence", "implausible_unit_values", "false_or_unverified_validation_claim"]
    flabels = ["Placeholder/\nOmitted", "Synthetic\nCSV Output", "Truncated/\nUnbal Fence", "Implausible\nUnit Value", "False\nValidation"]
    fx = np.arange(len(flags))
    axes[1].bar(fx - 0.18, [ds[0].get(k, 0) for k in flags], 0.35, label="propagation_dynamics", color=C_BLUE)
    axes[1].bar(fx + 0.18, [ds[1].get(k, 0) for k in flags], 0.35, label="simulation_instruct", color=C_PURPLE)
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(flabels, fontsize=7.5)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[1], "Defect Flag Counts (Post-FP Audit)", "", "Flagged Rows")

    fig.suptitle("Phase 5.1 Instruction Dataset Audit (UNVERIFIED TEXT ONLY — NEVER GROUND TRUTH)", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "instruction_dataset_audit.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_4track_comparison():
    d = json.loads((MET / "reliability_and_physics.json").read_text(encoding="utf-8"))
    order = [
        ("prevalence_baseline", "Prev.\nBaseline", MUTED),
        ("track2a_legacy_fast_planner", "T2a Legacy\nHeuristic", C_RED),
        ("track1_authoritative_m2_fcst", "T1 Auth M2\n(fcst wx)", C_AMBER),
        ("track2b_rothermel_ens24", "T2b Roth.\nEns24", C_BLUE),
        ("track2c_rothermel_obs_assim", "T2c Roth.+\nObs Assim", C_TEAL),
        ("track3_convlstm_ens3", "T3 ConvLSTM\nEns3", C_PURPLE),
        ("track4_hybrid_perhead", "T4 Hybrid\nPer-Head", C_GREEN),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor=BG)
    ev = d["eval_tracks_n8"]
    st = d["stress_tracks_n4"]
    x = np.arange(len(order))
    ev_m = [ev[k]["macro_all_4head_brier"] for k, _, _ in order]
    ev_lo = [ev_m[i] - ev[k]["macro_all_4head_brier_ci95"][0] for i, (k, _, _) in enumerate(order)]
    ev_hi = [ev[k]["macro_all_4head_brier_ci95"][1] - ev_m[i] for i, (k, _, _) in enumerate(order)]
    st_m = [st[k]["macro_all_4head_brier"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    lbls = [l for _, l, _ in order]
    axes[0].bar(x - 0.19, ev_m, 0.36, yerr=[ev_lo, ev_hi], capsize=3, color=cols, alpha=0.95, label="Eval (n=8, 95% CI)")
    axes[0].bar(x + 0.19, st_m, 0.36, color=cols, alpha=0.45, hatch="//", edgecolor=FG, linewidth=0.4, label="Stress (n=4, OOD)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, fontsize=7.5)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
    _style(axes[0], "4-Head Mean Brier (Lower = Better, Equal Evidence)", "", "Brier Score")

    # Right panel: Arrival-time MAE & Bias
    arr = d["arrival_error_compare"]
    akeys = list(arr.keys())
    albls = ["T1 M2\n(fcst wx)", "T2a Legacy\np50", "T2b Roth.\np50", "T2c Roth.\nAssim p50"]
    ax_x = np.arange(len(akeys))
    axes[1].bar(ax_x - 0.18, [arr[k]["eval_mae_min"] for k in akeys], 0.34, color=C_BLUE, label="Eval MAE (min)")
    axes[1].bar(ax_x + 0.18, [abs(arr[k]["eval_bias_min"]) for k in akeys], 0.34, color=C_AMBER, label="Eval |Bias| (min)")
    for i, k in enumerate(akeys):
        axes[1].text(i + 0.18, abs(arr[k]["eval_bias_min"]) + 1.5, f"{arr[k]['eval_bias_min']:+.0f}", ha="center", color=FG, fontsize=7.5)
    axes[1].set_xticks(ax_x)
    axes[1].set_xticklabels(albls, fontsize=8)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
    _style(axes[1], "Arrival-Time Error (Eval n=8, Minutes)", "", "Minutes")

    fig.suptitle("Phase 5.1 Fair 4-Track Physics vs Learning Comparison (SIMULATED EVIDENCE ONLY)", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "physics_learning_4track.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_ppc_and_conformal():
    d = json.loads((MET / "reliability_and_physics.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), facecolor=BG)

    # 1. PPC variance-source ablation
    ab = d["ppc_variance_source_ablation"]
    keys = ["legacy_gaussian_synth", "weather_only", "fuel_moisture_ros_only", "init_state_only", "all_sources_m24", "all_sources_calibrated_m24"]
    lbls = ["Legacy\nSynth", "Weather\nOnly", "Fuel/M/ROS\nOnly", "Init-State\nOnly", "All Src\nM=24", "All Src\nCalib M=24"]
    covs = [ab[k]["empirical_coverage"] for k in keys]
    ssrs = [ab[k]["spread_skill_ratio"] for k in keys]
    x = np.arange(len(keys))
    axes[0].bar(x - 0.18, covs, 0.35, color=C_BLUE, label="Emp. 90% Cov")
    axes[0].bar(x + 0.18, ssrs, 0.35, color=C_TEAL, label="Spread/Skill")
    axes[0].axhline(0.90, color=C_GREEN, linestyle="--", linewidth=1.1, label="Nominal 0.90")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, fontsize=7.2)
    axes[0].set_ylim(0, 1.35)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.2)
    _style(axes[0], "PPC Variance-Source Ablation (Eval n=8)", "", "Ratio / Coverage")

    # 2. Conformal coverage vs width (Eval vs Stress)
    cs = d["conformal_repair_suite"]
    cmodes = [("A_legacy_max_norm", "A Legacy\nmax_norm"), ("B_rothermel_max_norm", "B Roth.\nmax_norm"), ("C_rothermel_q95_norm", "C Roth.\nq95_norm"), ("D_rothermel_q95_abs", "D Roth.\nq95_abs"), ("E_rothermel_max_abs", "E Roth.\nmax_abs")]
    cx = np.arange(len(cmodes))
    w_ev = [cs[f"{k}__eval"]["mean_width_min"] or 0.0 for k, _ in cmodes]
    w_st = [cs[f"{k}__stress"]["mean_width_min"] or 0.0 for k, _ in cmodes]
    axes[1].bar(cx - 0.18, w_ev, 0.35, color=C_AMBER, label="Eval width (min)")
    axes[1].bar(cx + 0.18, w_st, 0.35, color=C_RED, alpha=0.7, label="Stress width (min)")
    for i, (k, _) in enumerate(cmodes):
        cov_e = cs[f"{k}__eval"]["event_ge95pct_cell_cov"] if "q95" in k else cs[f"{k}__eval"]["event_simultaneous_100pct_cov"]
        cov_s = cs[f"{k}__stress"]["event_ge95pct_cell_cov"] if "q95" in k else cs[f"{k}__stress"]["event_simultaneous_100pct_cov"]
        axes[1].text(i - 0.18, w_ev[i] + 10, f"{cov_e:.2f}", ha="center", color=C_GREEN if cov_e >= 0.90 else C_RED, fontsize=6.5)
        axes[1].text(i + 0.18, w_st[i] + 10, f"{cov_s:.2f}", ha="center", color=C_GREEN if cov_s >= 0.90 else C_RED, fontsize=6.5)
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([l for _, l in cmodes], fontsize=7.2)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.2)
    _style(axes[1], "Conformal Width (min) & Event Rate Label", "", "Mean Width (min)")

    # 3. Reliability curve (new_affected_6, Eval n=8)
    rc = d["calibration_reliability_curves_eval_n8"]
    axes[2].plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1.0, label="Perfect")
    for tn, lbl, col in [("track2b_rothermel_ens24", "T2b Roth. Ens24", C_BLUE), ("track3_convlstm_ens3", "T3 ConvLSTM Ens3", C_PURPLE), ("track4_hybrid_perhead", "T4 Hybrid", C_GREEN)]:
        pts = [(b["mean_pred"], b["emp_freq"]) for b in rc[tn]["new_affected_6"] if b["count"] >= 10]
        if pts:
            axes[2].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, linewidth=1.8, markersize=4.5, label=lbl)
    axes[2].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[2], "Reliability Curve: new_affected_6 (+60m)", "Mean Predicted Prob", "Observed Frequency")

    fig.suptitle("Phase 5.1 Posterior Reliability, Conformal Calibration & Probability Calibration", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS / "ppc_ablation_and_calibration.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_voi_and_shapley():
    d = json.loads((MET / "closed_loop_voi_and_shapley.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), facecolor=BG)

    va = d["voi_aggregate_eval8"]
    pols = [("No_Observation", "No Obs", MUTED), ("Fixed_Schedule_Obs", "Fixed\nSched", C_BLUE), ("Greedy_InfoGain_Obs", "Greedy\nInfoGain", C_AMBER), ("DecisionUnit_VOI", "Decision\nVOI", C_TEAL), ("RiskAware_DecisionUnit_VOI", "Risk-Aware\nVOI", C_GREEN), ("PerfectInfo_Oracle", "PerfectInfo\nOracle", C_PURPLE)]
    x = np.arange(len(pols))
    dj = [va[k]["mean_delta_J_vs_no_obs"] for k, _, _ in pols]
    lo = [dj[i] - va[k]["delta_J_ci95"][0] for i, (k, _, _) in enumerate(pols)]
    hi = [va[k]["delta_J_ci95"][1] - dj[i] for i, (k, _, _) in enumerate(pols)]
    axes[0].bar(x, dj, 0.58, yerr=[lo, hi], capsize=3.5, color=[c for _, _, c in pols])
    axes[0].axhline(0.0, color=FG, linewidth=0.9)
    for i, (k, _, _) in enumerate(pols):
        axes[0].text(i, dj[i] + (hi[i] + 0.8 if dj[i] >= 0 else -lo[i] - 2.2), f"chg={va[k]['mean_decision_changes']:.1f}", ha="center", color=FG, fontsize=6.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l for _, l, _ in pols], fontsize=7.6)
    _style(axes[0], "Multi-Step Closed-Loop VOI vs No-Obs (Eval n=8)", "", "ΔJ Saved vs No-Obs (+ = Better)")

    sh = d["shapley_multievent_eval8"]["aggregate_by_unit"]
    uids = list(sh.keys())
    means = [sh[u]["mean_shapley_J"] for u in uids]
    mins = [sh[u]["min_shapley_J"] for u in uids]
    maxs = [sh[u]["max_shapley_J"] for u in uids]
    ux = np.arange(len(uids))
    axes[1].bar(ux, means, 0.55, color=[C_GREEN if m > 0 else (C_RED if m < 0 else MUTED) for m in means], label="8-event mean φ")
    for i in range(len(uids)):
        axes[1].plot([i, i], [mins[i], maxs[i]], color=FG, linewidth=1.6, marker="_", markersize=8)
    axes[1].axhline(0.0, color=FG, linewidth=0.9)
    axes[1].set_xticks(ux)
    axes[1].set_xticklabels([f"{u}\n({sh[u]['unit_type']})" for u in uids], fontsize=7.5)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[1], "Exact 6-Unit Shapley Across 8 Eval Events (min/max bar)", "", "Loss J Reduction φ (+ = Helpful)")

    fig.suptitle("Phase 5.1 Multi-Step Closed-Loop VOI & Multi-Event Exact Shapley (SIMULATED)", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "voi_and_multievent_shapley.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_sensitivity_fixed():
    r = json.loads((MET / "reliability_and_physics.json").read_text(encoding="utf-8"))
    v = json.loads((MET / "closed_loop_voi_and_shapley.json").read_text(encoding="utf-8"))
    sf = r["sensitivity_fixed"]
    os_d = v["operational_sensitivity_eval8"]
    # Swing (max - min) in Brier for inference factors
    inf_swings = [
        ("T3 Obs Delay (+0..60m)", sf["track3_obs_delay_and_comms_latency"]),
        ("T3 Obs Missing (0..80%)", sf["track3_obs_missingness"]),
        ("T3 Wind Dir (FIXED 0..180°)", sf["track3_wind_direction_FIXED"]),
        ("T3 Wind Speed (FIXED 0..6m/s)", sf["track3_wind_speed_bias_FIXED"]),
        ("T2b Wind Dir (0..180°)", sf["track2b_wind_direction"]),
        ("T2b Wind Speed (0..6m/s)", sf["track2b_wind_speed_bias"]),
        ("T2b Fuel Moisture (-4..+10%)", sf["track2b_fuel_moisture"]),
        ("T2b Spread Rate (0.7..1.3x)", sf["track2b_spread_rate_pert"]),
        ("T2b Init Timing (0..30m)", sf["track2b_initial_state_uncertainty"]),
    ]
    labels, vals = [], []
    for name, dic in inf_swings:
        vs = list(dic.values())
        labels.append(name)
        vals.append(max(vs) - min(vs))
    order = np.argsort(vals)
    labels = [labels[i] for i in order]
    vals = [vals[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), facecolor=BG)
    axes[0].barh(labels, vals, color=C_AMBER)
    _style(axes[0], "Forecasting Brier Sensitivity Range (Eval n=8)", "Max - Min Mean Brier", "")

    op_items = [
        ("Unit Speed\n(0.6x..1.5x)", os_d["unit_speed_mult"]),
        ("Suppression Eff\n(0.5x..1.0x)", os_d["suppression_eff"]),
        ("Comms Latency\n(0..40 min)", os_d["comms_delay_steps"]),
    ]
    olbls = [a for a, _ in op_items]
    ovals = [max(b.values()) - min(b.values()) for _, b in op_items]
    axes[1].bar(olbls, ovals, 0.5, color=C_TEAL)
    for i, (_, dic) in enumerate(op_items):
        axes[1].text(i, ovals[i] + 0.3, f"{min(dic.values()):.1f}–{max(dic.values()):.1f}", ha="center", color=FG, fontsize=8)
    _style(axes[1], "Operational Dispatch Sensitivity Range (Mean J)", "", "Max - Min Mean Loss J")

    fig.suptitle("Phase 5.1 Fixed 10-Factor Sensitivity Analysis (SIMULATED EVIDENCE ONLY)", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "sensitivity_fixed_tornado.png", dpi=140, facecolor=BG)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_instruction_audit()
    plot_4track_comparison()
    plot_ppc_and_conformal()
    plot_voi_and_shapley()
    plot_sensitivity_fixed()
    print("Generated 5 Phase 5.1 plots under", PLOTS)


if __name__ == "__main__":
    main()
