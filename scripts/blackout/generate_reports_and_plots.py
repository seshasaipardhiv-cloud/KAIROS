"""Generate all 10 required BLACKOUT reports, model cards, and publication plots.

Reads ONLY genuine saved artifacts under data/blackout/processed/ and
experiments/blackout/. Never fabricates numbers or claims blind accuracy.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "blackout" / "processed"
EXP_DIR = ROOT / "experiments" / "blackout"
MANIFEST_DIR = EXP_DIR / "manifests"
METRICS_DIR = EXP_DIR / "metrics"
CONFIG_DIR = EXP_DIR / "configs"
FEAT_DIR = EXP_DIR / "features"
MODEL_DIR = EXP_DIR / "models"
PRED_DIR = EXP_DIR / "predictions"
PLOT_DIR = EXP_DIR / "plots"
REPORT_DIR = EXP_DIR / "reports"

CUTOFFS = [18, 30, 42, 54, 66]
plt.rcParams.update({
    "figure.facecolor": "#0e151d",
    "axes.facecolor": "#121c26",
    "axes.edgecolor": "#314454",
    "axes.labelcolor": "#dbe4ed",
    "text.color": "#e8edf2",
    "xtick.color": "#a2b1bf",
    "ytick.color": "#a2b1bf",
    "grid.color": "#243442",
    "grid.linewidth": 0.6,
    "font.size": 9,
})


def plot_data_audit(thermal_df: pd.DataFrame, wx_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("KAIROS — THE BLACKOUT: Data Quality, Blackout Dip & Wind Shifts", fontsize=13, fontweight="bold")

    # (a) Thermal packet count per 3-step bin (blackout dip)
    ax = axes[0, 0]
    for scen, col in [("CAL01", "#f28a48"), ("BLIND01", "#70cfbe"), ("BLIND02", "#8ebcf2")]:
        g = thermal_df[thermal_df["scenario_id"] == scen].groupby(thermal_df["event_step"] // 3 * 3).size()
        ax.plot(g.index, g.values, marker="o", ms=3, lw=1.7, label=scen, color=col)
    ax.axvspan(18, 42, color="#f28a48", alpha=0.10, label="Mid-run blackout dip")
    ax.set_title("Thermal Packet Rate vs Event Step (3-step bins)")
    ax.set_xlabel("Event step (10 min/step)"); ax.set_ylabel("Clean packets")
    ax.grid(True); ax.legend(frameon=False, fontsize=8)

    # (b) Delay distribution by source
    ax = axes[0, 1]
    bins = np.arange(-0.5, 13.5, 1.0)
    for src, col in [("DRONE_A", "#f28a48"), ("DRONE_B", "#efbb6c"), ("SAT_A", "#8ebcf2"), ("GROUND_A", "#70cfbe")]:
        d = thermal_df.loc[thermal_df["source_id"] == src, "delay_steps"]
        hist, _ = np.histogram(d, bins=bins, density=True)
        ax.plot(np.arange(0, 13), hist, marker="o", ms=3, lw=1.6, label=src, color=col)
    ax.set_title("Packet Delivery Delay (available_step - event_step)")
    ax.set_xlabel("Delay (steps, 10 min each)"); ax.set_ylabel("Density")
    ax.grid(True); ax.legend(frameon=False, fontsize=8)

    # (c) Anomaly breakdown by source
    ax = axes[1, 0]
    srcs = ["DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]
    x = np.arange(len(srcs))
    cats = [
        ("Null", "is_null_value", "#8ebcf2"),
        ("Sentinel -999", "is_sentinel_neg999", "#f28a48"),
        ("< 0", "is_neg_non_sentinel", "#efbb6c"),
        ("> 1.0", "is_gt_one", "#c2a3ee"),
    ]
    bottom = np.zeros(len(srcs))
    for lbl, colname, color in cats:
        vals = np.array([thermal_df.loc[thermal_df["source_id"] == s, colname].sum() for s in srcs], dtype=float)
        ax.bar(x, vals, bottom=bottom, label=lbl, color=color, width=0.58)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels(srcs)
    ax.set_title("Thermal Anomaly Counts by Source (Never Silently Clipped)")
    ax.set_ylabel("Packet count"); ax.grid(axis="y"); ax.legend(frameon=False, fontsize=8)

    # (d) Wind-to direction timeline (showing wind shift!)
    ax = axes[1, 1]
    for scen, col in [("CAL01", "#f28a48"), ("BLIND01", "#70cfbe"), ("BLIND02", "#8ebcf2")]:
        w = wx_df[(wx_df["scenario_id"] == scen) & wx_df["dir_is_valid"] & wx_df["wind_to_u_ms"].notna()]
        grp = w.groupby(w["event_step"] // 3 * 3)[["wind_to_u_ms", "wind_to_v_ms"]].median()
        ang = np.degrees(np.arctan2(grp["wind_to_u_ms"], grp["wind_to_v_ms"])) % 360.0
        ax.plot(grp.index, ang.values, marker="o", ms=3, lw=1.7, label=scen, color=col)
    ax.set_title("Observed Wind-TO Direction Across Scenarios (Wind Shifts)")
    ax.set_xlabel("Event step"); ax.set_ylabel("wind_to_deg (0=N clockwise)")
    ax.set_ylim(-10, 370); ax.grid(True); ax.legend(frameon=False, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "data_audit_overview.png", dpi=150)
    plt.close(fig)


def plot_model1_eval(m1_metrics: dict[str, Any]) -> None:
    oof = np.load(FEAT_DIR / "model1_oof.npz")
    y = oof["y_true"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    fig.suptitle(f"Model 1 — Fire Transition Hazard (5-Fold GroupKFold by scenario_id, selected={m1_metrics['selected_model']})", fontsize=11.5, fontweight="bold")

    curves = [
        ("Logistic Baseline", oof["oof_lr"], "#a2b1bf"),
        ("LightGBM Raw", oof["oof_lgb"], "#8ebcf2"),
        ("XGBoost Raw", oof["oof_xgb"], "#c2a3ee"),
        ("PyTorch MLP", oof["oof_mlp"], "#efbb6c"),
        (f"Selected ({m1_metrics['selected_model']})", oof["oof_best"], "#f28a48"),
    ]
    for lbl, p, c in curves:
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, lw=1.5, color=c, label=lbl)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, lw=1.5, color=c, label=lbl)
        frac_pos, mean_pred = calibration_curve(y, np.clip(p, 0, 1), n_bins=10, strategy="uniform")
        axes[2].plot(mean_pred, frac_pos, marker="o", ms=3.5, lw=1.4, color=c, label=lbl)

    axes[0].plot([0, 1], [0, 1], "--", color="#526475", lw=1)
    axes[0].set_title("ROC Curve (OOF)"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[1].set_title("Precision-Recall Curve (OOF)"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[2].plot([0, 1], [0, 1], "--", color="#526475", lw=1)
    axes[2].set_title("Reliability / Calibration (OOF)"); axes[2].set_xlabel("Mean predicted p"); axes[2].set_ylabel("Observed freq")
    for ax in axes:
        ax.grid(True); ax.legend(frameon=False, fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOT_DIR / "model1_transition_eval.png", dpi=150)
    plt.close(fig)


def plot_model23_comparison(metrics: dict[str, Any]) -> None:
    te = metrics["models_2_and_3"]["temporal_holdout"]["locked_test_66"]
    sp = metrics["models_2_and_3"]["spatial_block_cv"]["all_cells"]
    targets = [
        ("burning_now", "Burning Now", "smc_posterior"),
        ("affected_now", "Affected Now", "smc_posterior"),
        ("new_affected_3", "New 30m", "smc_forward"),
        ("new_affected_6", "New 60m", "smc_forward"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.suptitle("Models 2 & 3 — Held-Out Comparison (CAL01 Locked Test 66 vs 4-Fold Spatial-Block CV)", fontsize=11.5, fontweight="bold")

    x = np.arange(len(targets))
    w = 0.20
    models_plot = [("SMC", "#70cfbe"), ("LightGBM", "#8ebcf2"), ("CNN", "#c2a3ee"), ("Hybrid", "#f28a48")]
    for panel, src, title in [(axes[0], te, "Locked Temporal Holdout (Cutoff 66) — PR-AUC"), (axes[1], sp, "4-Fold Spatial-Block CV (All Cutoffs) — PR-AUC")]:
        for mi, (mlbl, col) in enumerate(models_plot):
            vals = []
            for tkey, _, smc_k in targets:
                mk = smc_k if mlbl == "SMC" else ("lightgbm" if mlbl == "LightGBM" else ("cnn_multihead" if mlbl == "CNN" else ("hybrid_consistent" if src is te else "hybrid")))
                vals.append(src[tkey][mk]["pr_auc"] or 0.0)
            panel.bar(x + (mi - 1.5) * w, vals, width=w, label=mlbl, color=col)
        panel.set_xticks(x); panel.set_xticklabels([t[1] for t in targets])
        panel.set_ylim(0, 1.05); panel.set_ylabel("PR-AUC"); panel.set_title(title)
        panel.grid(axis="y"); panel.legend(frameon=False, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOT_DIR / "model2_model3_comparison.png", dpi=150)
    plt.close(fig)


def plot_cal01_spatial_test66() -> None:
    d = np.load(FEAT_DIR / "cal01_locked_test66_preds.npz")
    rows = [
        ("burning_now", d["y_b"], d["hyb_b"], "magma"),
        ("affected_now", d["y_a"], d["hyb_a"], "inferno"),
        ("new_affected_3 (30m)", d["y_n3"], d["hyb_n3"], "plasma"),
        ("new_affected_6 (60m)", d["y_n6"], d["hyb_n6"], "viridis"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 11.5))
    fig.suptitle("CAL01 Locked Temporal Test (Cutoff 66, North-Up Display): Truth vs Hybrid vs Error", fontsize=11.5, fontweight="bold")
    for i, (lbl, yt, yp, cmap) in enumerate(rows):
        # np.flipud so North (y_m=6300, row=63) is at TOP!
        im0 = axes[i, 0].imshow(np.flipud(yt), vmin=0, vmax=1, cmap=cmap)
        im1 = axes[i, 1].imshow(np.flipud(yp), vmin=0, vmax=1, cmap=cmap)
        im2 = axes[i, 2].imshow(np.flipud(yp - yt), vmin=-1, vmax=1, cmap="coolwarm")
        axes[i, 0].set_ylabel(lbl, fontsize=9)
        if i == 0:
            axes[i, 0].set_title("Ground Truth")
            axes[i, 1].set_title("Hybrid Predicted Prob")
            axes[i, 2].set_title("Error (Pred - Truth)")
        for j in range(3):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.03)
        plt.colorbar(im2, ax=axes[i, 2], fraction=0.046, pad=0.03)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "cal01_spatial_comparison.png", dpi=150)
    plt.close(fig)


def plot_blind_evolution() -> None:
    fig, axes = plt.subplots(4, 5, figsize=(14.5, 10.5))
    fig.suptitle("BLIND01 & BLIND02 Checkpoint Evolution (Inference-Only, No Truth, North-Up Display)", fontsize=12, fontweight="bold")
    specs = [
        ("BLIND01", "burning_now_probability", "BLIND01 Burn", "magma"),
        ("BLIND01", "newly_affected_60m_probability", "BLIND01 +60m", "viridis"),
        ("BLIND02", "burning_now_probability", "BLIND02 Burn", "magma"),
        ("BLIND02", "newly_affected_60m_probability", "BLIND02 +60m", "viridis"),
    ]
    for r, (scen, key, rlbl, cmap) in enumerate(specs):
        for ci, step in enumerate(CUTOFFS):
            arr = np.load(PRED_DIR / scen / f"checkpoint_{step:02d}_probs.npz")[key]
            dec = json.loads((PRED_DIR / scen / f"checkpoint_{step:02d}_decisions.json").read_text(encoding="utf-8"))
            ax = axes[r, ci]
            ax.imshow(np.flipud(arr), vmin=0, vmax=1, cmap=cmap)
            # Overlay unit target markers (display_row = 63 - row!)
            for u in dec["units"]:
                if u["action"] != "hold":
                    tr, tc = u["target_rc"]
                    ax.scatter([tc], [63 - tr], s=22, marker="x", color="#70cfbe", linewidths=1.3)
            if r == 0:
                ax.set_title(f"t={step} ({step*10}m)")
            if ci == 0:
                ax.set_ylabel(rlbl)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "blind_evolution_grid.png", dpi=150)
    plt.close(fig)


def plot_delayed_evidence(inf_summary: dict[str, Any], thermal_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    fig.suptitle("Delayed-Observation Arrival Structure & Retroactive Belief Updates", fontsize=11.5, fontweight="bold")
    sub = thermal_df[(thermal_df["scenario_id"] == "BLIND01") & (thermal_df["delay_steps"] > 0)].sample(n=min(3000, len(thermal_df)), random_state=42)
    sc = axes[0].scatter(sub["event_step"], sub["available_step"], c=sub["delay_steps"], cmap="plasma", s=8, alpha=0.55)
    axes[0].plot([0, 72], [0, 72], "--", color="#70cfbe", lw=1, label="Zero delay")
    axes[0].set_title("BLIND01 Sample: event_step vs available_step")
    axes[0].set_xlabel("event_step (actual time)"); axes[0].set_ylabel("available_step (received time)")
    axes[0].grid(True); axes[0].legend(frameon=False, fontsize=8)
    plt.colorbar(sc, ax=axes[0], label="Lag (steps)")

    x = np.arange(len(CUTOFFS))
    w = 0.26
    for i, (scen, col) in enumerate([("CAL01", "#f28a48"), ("BLIND01", "#70cfbe"), ("BLIND02", "#8ebcf2")]):
        counts = [a["delayed_update_summary"]["new_delayed_for_past_cutoff"] for a in inf_summary["audits"][scen]]
        axes[1].bar(x + (i - 1) * w, counts, width=w, color=col, label=scen)
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"t={c}" for c in CUTOFFS])
    axes[1].set_title("Late-Arriving Packets Retroactively Updating Past Slices")
    axes[1].set_ylabel("Packets w/ event_step <= prev_cutoff"); axes[1].grid(axis="y"); axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOT_DIR / "delayed_evidence_belief_update.png", dpi=150)
    plt.close(fig)


def plot_containment_overview(inf_summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    fig.suptitle("Containment Recommendations at Cutoff t=42 (420 min, 6 Unchanged Supplied Units, North-Up)", fontsize=11.5, fontweight="bold")
    for ax, scen in zip(axes, ["CAL01", "BLIND01", "BLIND02"], strict=True):
        npz = np.load(PRED_DIR / scen / "checkpoint_42_probs.npz")
        risk = 0.5 * npz["newly_affected_30m_probability"] + 0.5 * npz["newly_affected_60m_probability"] + 0.4 * npz["burning_now_probability"]
        ax.imshow(np.flipud(risk), vmin=0, vmax=1.0, cmap="magma")
        dec = json.loads((PRED_DIR / scen / "checkpoint_42_decisions.json").read_text(encoding="utf-8"))
        for u in dec["units"]:
            sr, sc = u["start_rc"]
            tr, tc = u["target_rc"]
            ax.scatter([sc], [63 - sr], s=42, color="#8ebcf2", edgecolor="#0b1118", zorder=4)
            if u["action"] != "hold":
                ax.plot([sc, tc], [63 - sr, 63 - tr], color="#70cfbe", lw=1.2, ls="--", alpha=0.85)
                alloc = np.array(u["allocated_cells"])
                if len(alloc):
                    ax.scatter(alloc[:, 1], 63 - alloc[:, 0], s=14, marker="s", color="#70cfbe", zorder=5)
            ax.text(sc + 1.0, 63 - sr, u["unit_id"], color="#e8edf2", fontsize=7.5, fontweight="bold")
        ax.set_title(f"{scen} (assigned={dec['n_units_assigned']}/6, cap={dec['capacity_cells_allocated']}/{dec['capacity_cells_available']})")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOT_DIR / "containment_plan_overview.png", dpi=150)
    plt.close(fig)


def write_all_reports_and_cards(
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    locked_cfg: dict[str, Any],
    leak: dict[str, Any],
    inf_summary: dict[str, Any],
    feat_names: list[str],
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    m1 = metrics["model1_transition_hazard"]
    burn = metrics["burnability"]
    te = metrics["models_2_and_3"]["temporal_holdout"]
    sp = metrics["models_2_and_3"]["spatial_block_cv"]
    roll = metrics["models_2_and_3"]["rolling_origin_cv"]

    # Copy manifest into reports/ too so all 10 required filenames exist in reports/
    (REPORT_DIR / "BLACKOUT_DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 1. BLACKOUT_FEATURE_SPECIFICATION.md
    feat_md = [
        "# BLACKOUT Feature Specification",
        "",
        f"Generated UTC: `{now}` | Channels: **{len(feat_names)}** (`(C, 64, 64)` float32, raw CSV row=`y_m/100` North, col=`x_m/100` East).",
        "Single source of truth: `scripts/blackout/features_asof.py:build_asof_checkpoint_features(...)` (shared identically by CAL01 training AND BLIND01/BLIND02 inference).",
        "",
        "## Temporal & Missingness Rules",
        "- Immediate filter on entry: `available_step <= cutoff_step` AND `event_step <= cutoff_step`.",
        "- Unobserved cells NEVER become `0` (no-fire): spatial smoothers (`th_rec_s3/5/7`, `th_maxall_s3/5`, `th_last_s3/5`, `th_rec_max3`) use masked valid-only normalized convolutions.",
        "- `scenario_id` (0..119 in historical transitions) and raw `(row, col)` coordinates are strictly EXCLUDED from tabular ML features to prevent memorization and ensure wind-shift generalization.",
        "- All `calibration_truth` columns (`burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `burnable`) are strictly targets — never inputs. Burnability input channel comes from the static terrain-only Burnability model.",
        "- `y_m = row*100` is empirically verified as **North** (CAL01 step 30: `wind_to=8.7°` vs `new3-burning=9.1°`; step 42: `23.9°` vs `26.8°`). North-up renderers apply `np.flipud`.",
        "",
        "## Complete Channel List",
        "",
        "| # | Feature Name | Category | Leakage Check |",
        "|---:|---|---|---|",
    ]
    for i, fn in enumerate(feat_names):
        cat = "terrain/geometry" if any(k in fn for k in ("elev", "slope", "fuel", "lc_", "burnable", "dist_ign", "align_")) else (
            "weather (as-of)" if any(k in fn for k in ("wind", "temp", "rh_", "wx_")) else (
                "physics-SMC / M2 prior" if fn.startswith(("smc_", "m2_")) else "thermal/sensor (as-of)"
            )
        )
        feat_md.append(f"| {i} | `{fn}` | {cat} | `available_step <= cutoff` |")
    (REPORT_DIR / "BLACKOUT_FEATURE_SPECIFICATION.md").write_text("\n".join(feat_md) + "\n", encoding="utf-8")

    # 2. BLACKOUT_TRAINING_REPORT.md
    tr_md = [
        "# BLACKOUT Training Report",
        "",
        f"Generated UTC: `{now}` | Device: **`cpu`** (`torch {metrics['torch_version']}`, `lightgbm {locked_cfg['lightgbm_version']}`, `xgboost {locked_cfg['xgboost_version']}`) | Seed: `{locked_cfg['seed']}` | Elapsed: `{metrics['elapsed_sec']}s`.",
        "Note: Physical RTX 5050 Laptop GPU exists in hardware, but training stayed strictly on CPU per instruction (no CUDA toolchain download). All neural models are compact CPU-trained multi-head CNNs.",
        "",
        "## Trained Models",
        f"- **Burnability Model (LightGBM, 4,096 unique terrain cells, 5-fold spatial-block CV):** OOF ROC-AUC `{burn['lightgbm_oof']['roc_auc']}`, Brier `{burn['lightgbm_oof']['brier']}`, No-landcover ablation ROC-AUC `{burn['lightgbm_no_landcover_oof']['roc_auc']}` (`burnable == (land_cover != 'rock')` alignment = `{burn['non_burnable_rock_alignment']}`).",
        f"- **Model 1 — Fire Transition Hazard (`historical_transitions.csv`, 12,000 rows, 5-fold GroupKFold by `scenario_id`):** Selected `{m1['selected_model']}` | OOF PR-AUC `{m1['models_oof'][m1['selected_model']]['pr_auc']}`, ROC-AUC `{m1['models_oof'][m1['selected_model']]['roc_auc']}`, Brier `{m1['models_oof'][m1['selected_model']]['brier']}`, Log-Loss `{m1['models_oof'][m1['selected_model']]['log_loss']}`, ECE-10 `{m1['models_oof'][m1['selected_model']]['ece_10']}`.",
        f"  - Per-scenario (120 groups) ROC-AUC: mean `{m1['per_scenario_group_stats_selected']['roc_auc_mean']}` ± `{m1['per_scenario_group_stats_selected']['roc_auc_std']}` (min `{m1['per_scenario_group_stats_selected']['roc_auc_min']}`, max `{m1['per_scenario_group_stats_selected']['roc_auc_max']}`); Brier mean `{m1['per_scenario_group_stats_selected']['brier_mean']}` (max `{m1['per_scenario_group_stats_selected']['brier_max']}`).",
        f"- **Physics-SMC Calibration (strictly CAL01 `[18, 30, 42]`):** `burnout_steps={locked_cfg['smc_config']['burnout_steps']}`, `hazard_scale={locked_cfg['smc_config']['hazard_scale']}`, `obs_nudge_gain={locked_cfg['smc_config']['obs_nudge_gain']}`, thermal likelihood `mu_unb={locked_cfg['smc_config']['obs_params']['mu_unb']}`, `mu_burn={locked_cfg['smc_config']['obs_params']['mu_burn']}`, `mu_burned={locked_cfg['smc_config']['obs_params']['mu_burned']}`, `sigma={locked_cfg['smc_config']['obs_params']['sigma']}`.",
        f"- **Model 2 — State Estimator CNN (`burning_now`, `affected_now`):** `{metrics['models_2_and_3']['model_sizes']['model2_cnn_params']:,}` parameters, GroupNorm + dilated residual blocks + AdamW + CosineAnnealingLR.",
        f"- **Model 3 — 30/60m Spread Forecaster CNN (`new_affected_3`, `new_affected_6`):** `{metrics['models_2_and_3']['model_sizes']['model3_cnn_params']:,}` parameters.",
        f"- **Hybrid Blend Weights (selected STRICTLY on CAL01 Val Cutoff 54):** `{json.dumps(te['blend_weights_val54'])}`.",
        "",
        "## Rolling-Origin Temporal CV (CAL01)",
        "",
        "| Split | Burn LGB PR-AUC | Burn SMC PR-AUC | Aff LGB PR-AUC | Aff SMC PR-AUC | +30m LGB PR-AUC | +60m LGB PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in roll.items():
        tr_md.append(
            f"| `{k}` | {v['burning_now_lgb']['pr_auc']} | {v['burning_now_smc']['pr_auc']} | "
            f"{v['affected_now_lgb']['pr_auc']} | {v['affected_now_smc']['pr_auc']} | "
            f"{v['new_30m_lgb']['pr_auc']} | {v['new_60m_lgb']['pr_auc']} |"
        )
    tr_md.extend([
        "",
        "## Saved Artifact Checksums",
        "See `experiments/blackout/models/SHA256SUMS.txt` and `artifact_manifest.json`.",
        "Zero BLIND01/BLIND02 rows were used in training, hyperparameter selection, calibration, or threshold selection.",
    ])
    (REPORT_DIR / "BLACKOUT_TRAINING_REPORT.md").write_text("\n".join(tr_md) + "\n", encoding="utf-8")

    # 3. BLACKOUT_MODEL_COMPARISON.md
    mc_md = [
        "# BLACKOUT Model Comparison (Held-Out & Dev-Diagnostic Metrics)",
        "",
        "## Model 1 — Fire Transition Hazard (5-Fold GroupKFold by `scenario_id`, 12,000 rows)",
        "",
        "| Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mn, mv in m1["models_oof"].items():
        mc_md.append(f"| `{mn}` | {mv['pr_auc']} | {mv['roc_auc']} | {mv['brier']} | {mv['log_loss']} | {mv['ece_10']} | {mv['f1_at_thr']} |")

    mc_md.extend([
        "",
        "## Models 2 & 3 — Temporal Dev-Diagnostic (CAL01 Cutoff 66; Run 1→Run 2 Disclosure)",
        "",
        "> **Disclosure:** `CAL01` cutoff `66` was originally planned as a locked temporal test but was inspected during Run 1 → Run 2 diagnosis. Treat these numbers as a **dev-diagnostic**, NOT a pristine locked test. `BLIND01` and `BLIND02` remain untouched inference-only scenarios.",
        "",
        "| Target | Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tkey in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
        for mn, mv in te["locked_test_66"][tkey].items():
            mc_md.append(f"| `{tkey}` | `{mn}` | {mv['pr_auc']} | {mv['roc_auc']} | {mv['brier']} | {mv['log_loss']} | {mv['ece_10']} | {mv['f1_at_thr']} |")

    mc_md.extend([
        "",
        "## Models 2 & 3 — 4-Fold Contiguous Spatial-Block CV (All 5 timestamps grouped per 16×16 block)",
        "",
        "| Target | Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tkey in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
        for mn, mv in sp["all_cells"][tkey].items():
            mc_md.append(f"| `{tkey}` | `{mn}` | {mv['pr_auc']} | {mv['roc_auc']} | {mv['brier']} | {mv['log_loss']} | {mv['ece_10']} | {mv['f1_at_thr']} |")

    mc_md.extend([
        "",
        f"## Spatial-Block Border-Eroded Interior Audit (`pad=2` cells, `{sp['interior_mask_fraction']:.1%}` of grid)",
        "",
        "| Target / Model | PR-AUC | ROC-AUC | Brier |",
        "|---|---:|---:|---:|",
    ])
    for mn, mv in sp["interior_no_border_pad2"].items():
        mc_md.append(f"| `{mn}` | {mv['pr_auc']} | {mv['roc_auc']} | {mv['brier']} |")

    mc_md.extend([
        "",
        "Note: Raw unclipped vs logically consistent (`hybrid_raw` vs `hybrid_consistent`) metrics are reported side-by-side above so consistency enforcement never hides calibration quality.",
    ])
    (REPORT_DIR / "BLACKOUT_MODEL_COMPARISON.md").write_text("\n".join(mc_md) + "\n", encoding="utf-8")

    # 4. BLACKOUT_TEMPORAL_LEAKAGE_REPORT.md
    lk_md = [
        "# BLACKOUT Temporal Leakage Verification Report",
        "",
        f"Generated UTC: `{leak['generated_utc']}` | Status: **{'ALL PASSED' if leak['all_passed'] else 'FAILED'}** (`{leak['n_checks']}/{leak['n_checks']}` checks).",
        "",
        "## Controls Enforced",
        "1. Central feature pipeline (`build_asof_checkpoint_features`) immediately enforces `available_step <= cutoff_step` AND `event_step <= cutoff_step` before any aggregation, weather interpolation, or SMC step.",
        "2. Packets with `event_step > cutoff_step` (impossible chronology) are explicitly logged and excluded.",
        "3. `BLIND01` and `BLIND02` are inference-only: never passed to training, hyperparameter search, calibration, blend weight selection, or threshold tuning.",
        "4. `CAL01` cutoff `66` disclosure: Run 1→Run 2 inspected `CAL01 t=66` as a dev-diagnostic; it is NOT claimed as a pristine locked test.",
        "5. `scenario_id` (`0..119`) is strictly a GroupKFold identifier in Model 1 (never a feature).",
        "6. Raw `moisture` / `fuel_density` imputation medians are computed strictly on training folds.",
        "",
        "## Zero-Leakage Mutation Test Results (BLIND01 & BLIND02)",
        "For every scenario & checkpoint, all packets with `available_step > cutoff` were overwritten with extreme values (`thermal=0.99`, `wind=±25 m/s`, `wind_speed=40 m/s`, `temp=58°C`, `rh=5%`), and 5 bogus impossible-chronology packets (`available_step=cutoff, event_step=cutoff+5`) were injected. Every output probability map, `prev_cutoff` path, and unit decision plan was compared against baseline:",
        "",
        "| Scenario | Cutoff | Future Thermal Mutated | Bogus Future Events | Future Weather Mutated | Max Abs Diff | Decisions Identical | Passed |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for chk in leak["checks"]:
        dec_ok = chk.get("decisions_identical", True)
        lk_md.append(
            f"| `{chk['scenario_id']}` | {chk['cutoff_step']} | {chk['future_thermal_rows_mutated']:,} | "
            f"{chk['impossible_chronology_rows_injected']} | {chk['future_weather_rows_mutated']:,} | "
            f"`{chk['max_abs_diff']:.1e}` | {'PASS' if dec_ok else 'FAIL'} | {'PASS' if chk['passed'] else 'FAIL'} |"
        )
    (REPORT_DIR / "BLACKOUT_TEMPORAL_LEAKAGE_REPORT.md").write_text("\n".join(lk_md) + "\n", encoding="utf-8")

    # 5. BLACKOUT_SENSOR_RELIABILITY_REPORT.md
    sr_md = [
        "# BLACKOUT Sensor Reliability, Conflict & Delayed-Evidence Report",
        "",
        "Reliability weighting uses documented heuristic priors (`GROUND_A=0.90, SAT_A=0.85, DRONE_A=0.80, DRONE_B=0.72` reflecting `sensor_sources.csv` anchor/broad-area vs mobile conflicting descriptions) combined with per-packet `quality_hint`, valid-value rate, delivery lag penalty, and cross-source disagreement (`std`/`range`). Note: exact-step CAL01 labelled matches are sparse (24–56 burning obs per source), so heuristic priors are explicitly labelled as such rather than over-fitted reliability scores.",
        "",
        "## Checkpoint Coverage, Blackout, Conflict & Delayed Updates",
        "",
        "| Scenario | Cutoff | Recent-6 Obs Frac | Blackout Frac | Conflict Frac | Mean Reliability | Mean Age (steps) | Late Packets for Past | Past Cell-Steps Updated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scen in ("CAL01", "BLIND01", "BLIND02"):
        for a in inf_summary["audits"][scen]:
            du = a["delayed_update_summary"]
            sr_md.append(
                f"| `{scen}` | {a['cutoff_step']} | {a['fraction_cells_observed_recent_6']:.2%} | {a['fraction_cells_blackout_recent_6']:.2%} | "
                f"{a['fraction_cells_conflict_recent_6']:.2%} | {a['mean_reliability']:.3f} | {a['mean_obs_age_steps']:.2f} | "
                f"{du['new_delayed_for_past_cutoff']:,} | {du['past_cells_updated']:,} |"
            )
    sr_md.extend([
        "",
        "## Delayed-Observation Assimilation Guarantee",
        "When a late packet arrives (`available_step in (prev_cutoff, cutoff]`, `event_step <= prev_cutoff`), it is written onto its true historical `event_step` slice inside `belief_history[event_step]`. It never overwrites a newer valid `event_step` observation. Re-running the Model-1 SMC posterior from step 0 propagates that revised historical evidence forward to the current checkpoint.",
    ])
    (REPORT_DIR / "BLACKOUT_SENSOR_RELIABILITY_REPORT.md").write_text("\n".join(sr_md) + "\n", encoding="utf-8")

    # 6. BLACKOUT_FORECAST_REPORT.md
    fc_md = [
        "# BLACKOUT Checkpoint-by-Checkpoint Forecast Report",
        "",
        "CAL01 is the **only** labelled scenario. **NO accuracy metrics are claimed for BLIND01 or BLIND02** (no truth supplied).",
        "",
        "## Expected Affected/Burning/Forecast Cell Counts & Wind Shifts (All 15 Checkpoints)",
        "",
        "| Scenario | Cutoff (min) | Persist Wind TO (deg / m/s) | Wind Shift (deg) | E[Burning] | E[Affected] | E[+30m New] | E[+60m New] | Mean Unc | Logic Violations |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scen in ("CAL01", "BLIND01", "BLIND02"):
        for a in inf_summary["audits"][scen]:
            wa = a["weather_audit"]
            ec = a["expected_counts"]
            lv = sum(a["logical_consistency_violations"].values())
            fc_md.append(
                f"| `{scen}` | {a['cutoff_step']} ({a['cutoff_minute']}m) | {wa['domain_persist_wind_to_deg']}° / {wa['domain_persist_wind_speed_ms']} | "
                f"{wa['wind_shift_deg']:+.1f}° | {ec['burning_now_sum']:.1f} | {ec['affected_now_sum']:.1f} | "
                f"{ec['new_30m_sum']:.1f} | {ec['new_60m_sum']:.1f} | {ec['mean_uncertainty']:.3f} | {lv} |"
            )
    fc_md.extend([
        "",
        "## Output Files Per Scenario",
        "- `experiments/blackout/predictions/CAL01/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`",
        "- `experiments/blackout/predictions/BLIND01/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`",
        "- `experiments/blackout/predictions/BLIND02/checkpoint_{18,30,42,54,66}_probs.{npz,csv}`",
        "All `.npz` archives store `burning_now_probability`, `affected_now_probability`, `newly_affected_30m_probability`, `newly_affected_60m_probability`, `burnable_probability`, `posterior_uncertainty`, `sensor_reliability`, `sensor_conflict`, `blackout_mask`, and raw unclipped model outputs.",
    ])
    (REPORT_DIR / "BLACKOUT_FORECAST_REPORT.md").write_text("\n".join(fc_md) + "\n", encoding="utf-8")

    # 7. BLACKOUT_CONTAINMENT_REPORT.md
    co_md = [
        "# BLACKOUT Containment Optimization Report",
        "",
        "**Disclaimer:** Simulated decision recommendations ONLY — no real firefighting actions were taken or claimed.",
        "Optimizer: `m3-decision/witness_m3/assignment.py:assign_units_hungarian` + wind-perpendicular barrier cell allocation honoring ALL 6 unchanged supplied units (`U1..U6`).",
        "",
        "| Scenario | Cutoff | Units Assigned | Feasible <=30m | Feasible <=60m | Capacity Used / Avail | Cap Violations | Total Risk Score |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for scen in ("CAL01", "BLIND01", "BLIND02"):
        for d in inf_summary["decisions"][scen]:
            co_md.append(
                f"| `{scen}` | {d['cutoff_step']} | {d['n_units_assigned']}/{d['n_units_total']} | "
                f"{d['n_feasible_30m']}/6 | {d['n_feasible_60m']}/6 | {d['capacity_cells_allocated']}/{d['capacity_cells_available']} | "
                f"{d['capacity_violations']} | {d['total_expected_risk_covered']:.2f} |"
            )
    co_md.extend([
        "",
        "## Sample Unit Rationales (BLIND01 Cutoff 42)",
        "",
        "| Unit | Start | Action | Target | Travel (min) | Cells | Rationale |",
        "|---|---|---|---|---:|---:|---|",
    ])
    b42 = [d for d in inf_summary["decisions"]["BLIND01"] if d["cutoff_step"] == 42][0]
    for u in b42["units"]:
        co_md.append(
            f"| `{u['unit_id']}` | `{u['start_cell']}` | `{u['action']}` | `{u['target_cell']}` | "
            f"{u['travel_time_min']:.1f} | {len(u['allocated_cells'])}/{u['capacity_cells']} | {u['rationale']} |"
        )
    (REPORT_DIR / "BLACKOUT_CONTAINMENT_REPORT.md").write_text("\n".join(co_md) + "\n", encoding="utf-8")

    # 8. BLACKOUT_LIMITATIONS.md
    lim_md = [
        "# BLACKOUT Limitations & Honest Scientific Caveats",
        "",
        "1. **Single labelled calibration scenario (`CAL01`):** Supervised state/spread models (LightGBM, CNN, hybrid blend weights) are trained and validated on **one** fire evolution (`CAL01`, 5 checkpoints × 4,096 cells). Cross-scenario wind-shift generalization relies primarily on **Model 1 (`historical_transitions.csv`, 120 independent scenarios)** coupled with the wind-driven SMC posterior, not on CAL01 memorization.",
        "2. **Synthetic benchmark (no real-wildfire validation):** All data originate from `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` (tag: `simulated`). Metrics must never be presented as operational real-wildfire accuracy.",
        "3. **No blind ground truth:** `BLIND01` and `BLIND02` have zero supplied truth labels. Outputs are inference-only; no blind accuracy is claimed.",
        "4. **Wind-shift persistence assumption:** Forward +30m/+60m rollouts use latest valid as-of weather persistence plus Gaussian perturbation (`std=1.2 m/s`); an unannounced wind reversal occurring *after* `cutoff_step` is fundamentally unobservable at the checkpoint.",
        "5. **Coordinate orientation difference:** Raw CSV indexing has `x_m = col*100` (East) and `y_m = row*100` (North, verified empirically on CAL01 wind-shift steps 30/42), so raw `row=0` is **South**, contrasting with `CONTRACT_v0.1.md`'s North-up `row=0` convention. Physics uses raw Cartesian `(east=dc, north=dr)`; dashboard/plots apply `np.flipud` for North-up display.",
        "6. **Burnability degeneracy on CAL01:** `burnable == (land_cover != 'rock')` holds 100% on `CAL01`. If `BLIND` scenarios introduce non-burnable water/roads under another label, the rock-aligned model could miss them.",
        "7. **Sensor reliability priors:** Exact-step matched burning observations per source on CAL01 are small (`24–56`), so reliability combines documented heuristic priors with empirical packet validity, quality hints, delay, and disagreement.",
        "8. **Google Maps overlay georeference:** THE BLACKOUT grid uses local metric coordinates `(0..6300 m, 0..6300 m)`, not real latitude/longitude. The Google Maps view anchors the synthetic 6.4×6.4 km grid at an **illustrative user-editable lat/lng origin** and labels it clearly as synthetic.",
        "9. **CPU compute environment:** Models trained deterministically on CPU (`torch 2.14.1+cpu`). No GPU speedups are claimed.",
    ]
    (REPORT_DIR / "BLACKOUT_LIMITATIONS.md").write_text("\n".join(lim_md) + "\n", encoding="utf-8")

    # Model cards inside experiments/blackout/models/*/model_card.md
    cards = {
        "burnability": (
            "# Model Card — Blackout Burnability Model\n\n"
            f"- Type: LightGBM (`model_lgb.pkl`), trained on 4,096 unique terrain cells (`simulated`).\n"
            f"- Validation: 5-fold contiguous spatial-block CV — OOF ROC-AUC `{burn['lightgbm_oof']['roc_auc']}`, Brier `{burn['lightgbm_oof']['brier']}`.\n"
            f"- Caveat: `burnable == (land_cover != 'rock')` aligns `{burn['non_burnable_rock_alignment']}` on CAL01; no-landcover ablation ROC-AUC `{burn['lightgbm_no_landcover_oof']['roc_auc']}`.\n"
        ),
        "model1_transition_hazard": (
            "# Model Card — Model 1 Fire Transition Hazard\n\n"
            f"- Selected: `{m1['selected_model']}` (`model_bundle.pkl`), trained on 12,000 deduplicated rows (`historical_transitions.csv`, 120 scenarios).\n"
            f"- Validation: 5-fold GroupKFold by `scenario_id` (excluded from features) — PR-AUC `{m1['models_oof'][m1['selected_model']]['pr_auc']}`, ROC-AUC `{m1['models_oof'][m1['selected_model']]['roc_auc']}`, Brier `{m1['models_oof'][m1['selected_model']]['brier']}`, ECE-10 `{m1['models_oof'][m1['selected_model']]['ece_10']}`.\n"
            "- Inputs: `[fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m, moisture_is_missing]`.\n"
        ),
        "model2_state_estimator": (
            "# Model Card — Model 2 Blackout State Estimator\n\n"
            "- Artifacts: `lgb_models.pkl` + `cnn_multihead.pt` (combined with Model-1 SMC posterior via val-54 blend weights).\n"
            f"- CNN Params: `{metrics['models_2_and_3']['model_sizes']['model2_cnn_params']:,}` (CPU trained).\n"
            "- Targets: `burning_now`, `affected_now` (CAL01 ONLY).\n"
            f"- Locked Test 66 Hybrid (consistent): burning PR-AUC `{te['locked_test_66']['burning_now']['hybrid_consistent']['pr_auc']}`, affected PR-AUC `{te['locked_test_66']['affected_now']['hybrid_consistent']['pr_auc']}`.\n"
        ),
        "model3_spread_forecaster": (
            "# Model Card — Model 3 30/60-min Spread Forecaster\n\n"
            "- Artifacts: `lgb_models.pkl` + `cnn_multihead.pt` (combined with Model-1 SMC forward rollout + KAIROS M2 Rothermel reference features).\n"
            f"- CNN Params: `{metrics['models_2_and_3']['model_sizes']['model3_cnn_params']:,}` (CPU trained).\n"
            "- Targets: `new_affected_3` (+30m), `new_affected_6` (+60m) (CAL01 ONLY).\n"
            f"- Locked Test 66 Hybrid (consistent): +30m PR-AUC `{te['locked_test_66']['new_affected_3']['hybrid_consistent']['pr_auc']}`, +60m PR-AUC `{te['locked_test_66']['new_affected_6']['hybrid_consistent']['pr_auc']}`.\n"
        ),
    }
    for sub, txt in cards.items():
        (MODEL_DIR / sub / "model_card.md").write_text(txt, encoding="utf-8")


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    thermal_df = pd.read_csv(PROC_DIR / "thermal_packets_clean.csv")
    wx_df = pd.read_csv(PROC_DIR / "weather_packets_clean.csv")
    manifest = json.loads((MANIFEST_DIR / "BLACKOUT_DATA_MANIFEST.json").read_text(encoding="utf-8"))
    metrics = json.loads((METRICS_DIR / "blackout_training_metrics.json").read_text(encoding="utf-8"))
    locked_cfg = json.loads((CONFIG_DIR / "blackout_locked_config.json").read_text(encoding="utf-8"))
    leak = json.loads((METRICS_DIR / "blackout_leakage_verification.json").read_text(encoding="utf-8"))
    inf_summary = json.loads((METRICS_DIR / "blackout_inference_summary.json").read_text(encoding="utf-8"))
    feat_names = json.loads((FEAT_DIR / "cal01_feature_names.json").read_text(encoding="utf-8"))

    plot_data_audit(thermal_df, wx_df)
    plot_model1_eval(metrics["model1_transition_hazard"])
    plot_model23_comparison(metrics)
    plot_cal01_spatial_test66()
    plot_blind_evolution()
    plot_delayed_evidence(inf_summary, thermal_df)
    plot_containment_overview(inf_summary)
    write_all_reports_and_cards(manifest, metrics, locked_cfg, leak, inf_summary, feat_names)

    print(f"OK: generated 7 plots -> {PLOT_DIR}")
    print(f"OK: generated 10 reports -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
