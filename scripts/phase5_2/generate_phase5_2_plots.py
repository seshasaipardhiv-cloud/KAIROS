"""Generate Phase 5.2 external real-event & inverse-crime diagnostic plots (offline Matplotlib Agg)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "experiments" / "phase5_2" / "metrics"
PLOTS = ROOT / "experiments" / "phase5_2" / "plots"

BG, PANEL, FG, MUTED, GRID = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8", "#334155"
C_BLUE, C_TEAL, C_AMBER, C_RED, C_PURPLE, C_GREEN = "#38bdf8", "#2dd4bf", "#fbbf24", "#f87171", "#a78bfa", "#4ade80"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=FG, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8.5)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)


def plot_geo_coverage():
    df = pd.read_csv(MET / "real_events_catalog.csv")
    fig, ax = plt.subplots(figsize=(7.6, 5.8), facecolor=BG)
    pt = df[df["dataset_id"] == "pt_firesprd_v2"]
    nwe_ok = df[(df["dataset_id"] == "nwe_fire_perimeters") & (df["jump_gt15km_flag"] == 0)]
    nwe_bad = df[(df["dataset_id"] == "nwe_fire_perimeters") & (df["jump_gt15km_flag"] == 1)]
    ax.scatter(pt["lon_wgs84"], pt["lat_wgs84"], s=np.clip(np.sqrt(pt["area_ha_summary"]) * 1.4, 12, 160), alpha=0.75, color=C_AMBER, label=f"PT-FireSprd v2.0 (n={len(pt)}, RECONSTRUCTED)")
    ax.scatter(nwe_ok["lon_wgs84"], nwe_ok["lat_wgs84"], s=np.clip(np.sqrt(nwe_ok["area_ha_summary"]) * 1.4, 12, 160), alpha=0.75, color=C_TEAL, label=f"NW Europe Clean (n={len(nwe_ok)}, OBSERVED)")
    ax.scatter(nwe_bad["lon_wgs84"], nwe_bad["lat_wgs84"], s=26, marker="x", alpha=0.85, color=C_RED, label=f"NW Europe >15km Jump Flag (n={len(nwe_bad)})")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
    _style(ax, "Phase 5.2 Real Wildfire Event Geographic Coverage (361 Events, ~800 km Gap)", "Longitude (deg WGS-84)", "Latitude (deg WGS-84)")
    fig.tight_layout()
    fig.savefig(PLOTS / "real_events_geographic_map.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_inverse_crime():
    d = json.loads((MET / "inverse_crime_audit.json").read_text(encoding="utf-8"))
    by_p = d["by_perturbation"]
    keys = list(by_p.keys())
    lbls = [k.replace("_", "\n") for k in keys]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), facecolor=BG)
    w = 0.2
    axes[0].bar(x - 1.5 * w, [by_p[k]["brier_t1_m2"] for k in keys], w, color=C_AMBER, label="T1 M2")
    axes[0].bar(x - 0.5 * w, [by_p[k]["brier_t2b_roth"] for k in keys], w, color=C_BLUE, label="T2b Roth Ens16")
    axes[0].bar(x + 0.5 * w, [by_p[k]["brier_t3_conv"] for k in keys], w, color=C_PURPLE, label="T3 ConvLSTM")
    axes[0].bar(x + 1.5 * w, [by_p[k]["brier_t4_hyb"] for k in keys], w, color=C_GREEN, label="T4 Hybrid")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, fontsize=6.5)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[0], "4-Head Brier: In-Family vs Out-of-Family (Lower = Better)", "", "Mean Brier")

    covs = [by_p[k]["ppc_cov90_mean"] or 0.0 for k in keys]
    axes[1].bar(x, covs, 0.55, color=[C_GREEN if c >= 0.85 else C_RED for c in covs])
    axes[1].axhline(0.90, color=C_TEAL, linestyle="--", linewidth=1.1, label="Nominal 0.90")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls, fontsize=6.5)
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[1], "T2b Multi-Source PPC 90% Coverage Collapse Under Mismatch", "", "Empirical 90% Coverage")

    fig.suptitle("Phase 5.2 Inverse-Crime Audit: In-Family (n=8) vs Out-of-Family (n=28) [SIMULATED]", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS / "inverse_crime_audit.png", dpi=140, facecolor=BG)
    plt.close(fig)


def plot_real_validation():
    d = json.loads((MET / "real_event_validation.json").read_text(encoding="utf-8"))
    groups = [("pt_cal_2022", "PT Cal 2022\n(RECONSTRUCTED)"), ("pt_eval_2023_2024", "PT Eval 2023–24\n(RECONSTRUCTED)"), ("nwe_external_region_test", "NW Europe\n(OBSERVED VIIRS)")]
    groups = [(k, l) for k, l in groups if d[k]["n_events"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), facecolor=BG)
    x = np.arange(len(groups))
    w = 0.14
    series = [
        ("b0_persistence_soft_iou", "B0 Persist", MUTED),
        ("t1_pers_soft_iou", "T1 M2 (pers wx)", C_RED),
        ("t1_era5_soft_iou", "T1 M2 (ERA5)", C_AMBER),
        ("t2b_roth_soft_iou", "T2b Roth Ens24", C_BLUE),
        ("t3_conv_zero_shot_soft_iou", "T3 Conv ZeroShot", C_PURPLE),
        ("t4_hybrid_soft_iou", "T4 Hybrid", C_GREEN),
    ]
    for si, (col, lbl, clr) in enumerate(series):
        vals = [d[k][col]["mean"] or 0.0 for k, _ in groups]
        axes[0].bar(x + (si - 2.5) * w, vals, w, color=clr, label=lbl)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{l}\n(n={d[k]['n_events']})" for k, l in groups], fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.0, ncol=2)
    _style(axes[0], "Real-Event Native-Scale Soft IoU (Higher = Better)", "", "Mean Soft IoU")

    # Right: Posterior area 90% CI coverage & interval-censored ring cov90
    ac = [d[k]["ens24_area_cov90"] for k, _ in groups]
    rc = [d[k]["ring_cov90_mean"] or 0.0 for k, _ in groups]
    axes[1].bar(x - 0.18, ac, 0.34, color=C_BLUE, label="Area 90% CI Coverage")
    axes[1].bar(x + 0.18, rc, 0.34, color=C_TEAL, label="Ring Interval Cov90")
    axes[1].axhline(0.90, color=C_GREEN, linestyle="--", linewidth=1.1, label="Nominal 0.90 (Synth=0.958)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{l}\n(n={d[k]['n_events']})" for k, l in groups], fontsize=8)
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5)
    _style(axes[1], "Real-Event Posterior Coverage (M=24 Rothermel + ERA5)", "", "Empirical Coverage")

    fig.suptitle("Phase 5.2 Frozen Zero-Retraining Real Wildfire Evaluation (Retrospective ERA5)", color=FG, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS / "real_event_validation.png", dpi=140, facecolor=BG)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_geo_coverage()
    plot_inverse_crime()
    if (MET / "real_event_validation.json").exists():
        plot_real_validation()
    print("Generated Phase 5.2 plots under", PLOTS)


if __name__ == "__main__":
    main()
