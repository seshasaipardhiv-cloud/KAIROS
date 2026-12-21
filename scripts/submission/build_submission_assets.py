"""Build consolidated submission assets: architecture diagrams, GEFS rank-histogram plot,
consolidated experiment ledger (JSON+CSV), dataset & checkpoint manifests, and copied authentic plots.

Read-only with respect to all training/data/rigor artifacts. Does NOT retrain or run tests.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submission"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel: str) -> dict:
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def draw_architecture_diagrams() -> None:
    out_dir = SUB / "architecture"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Diagram 1: 7-Layer KAIROS Architecture
    fig, ax = plt.subplots(figsize=(14, 8.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(50, 96.5, "KAIROS — 7-Layer Evidence-Scoped Wildfire Digital Twin Architecture",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#0f172a")
    ax.text(50, 93.2, "Frozen Contract: contracts/CONTRACT_v0.1.md  |  Solid boxes = Core / Audited  |  Dashed badges = Research Components (Offline)",
            ha="center", va="center", fontsize=9.2, color="#475569")

    layers = [
        ("L1  Evidence & Data\n      Provenance", "#1e3a8a", "#eff6ff",
         "M1 Data Pipeline  •  CONTRACT_v0.1  •  observed / derived / forecast / simulated tags  •  trust map\n"
         "Real public sources: Sen2Fire (127), EO4Wildfires (327), FPA-FOD v2 (33.6k), NOAA ISD + Open-Meteo (41.5k), GEFS v12 (361)"),
        ("L2  Observation & Evidence\n      Extraction", "#0f766e", "#f0fdfa",
         "Observation Operator observe(fine_mask, t_min, sensor_cfg)  [mask=0 NEVER means no-fire]\n"
         "Research ML: DataDefectModel (PARTIAL), FireMAE v2 (KEPT), SegFormerMiT (P2 best), MultimodalCrossAttn (P1 best), P6 GP/LGB"),
        ("L3  Hidden Fire-State\n      Inference", "#6d28d9", "#f5f3ff",
         "Scale-Bridge Posterior: Defensive SMC Particle Filter  +  PosteriorGenerator (Model 7, KEPT)\n"
         "Outputs: ArrivalFields.npz (p20 / p50 / p80_min, burn_prob)  •  Preserves uncertainty (never deterministic mask)"),
        ("L4  Physics-Based Fire\n      Propagation", "#b45309", "#fffbeb",
         "Authoritative Pure-Stdlib Engine: m2-physics/py/engine.py  (spec/physics.md + SplitMix64 rng.md, 1,024/1,024 vectors)\n"
         "DiffEikonal (VALIDATED, autograd cal)  •  EikonalOperatorV2 (PARTIAL, 32x screening surrogate ONLY — never safety gate)"),
        ("L5  Risk-Aware\n      Planning", "#be123c", "#fff1f2",
         "M3 Core (witness_m3 / witness-cut): Min-cut & Bottleneck Fireline Planning  •  Time-feasible construction\n"
         "Arrival-time uncertainty & intensity constraints  •  CVaR-aware objective  •  Time-dependent Reachability (rigor/reachability.py)"),
        ("L6  Information-Aware\n      Dispatch", "#0369a1", "#f0f9ff",
         "Action primitives: move | build_line | drop | direct_attack | observe | hold  (Actions.json)\n"
         "Decision-unit VOI (rigor/voi.py)  •  AlphaFire / WorldModel / Adversarial (SURVIVE, sim-trained)  •  Congestion pricing"),
        ("L7  Accountability &\n      Evaluation", "#334155", "#f8fafc",
         "M4 Platform: witness-validate, CRN eval harness, Canvas 2D offline UI, replay.html, twist drills\n"
         "Rigor suite (8/8): PPC, Exact Shapley/LOO credit, Conformal sets, Sensitivity, VOI, Scenario Grammar, Reachability, Failure Taxonomy"),
    ]

    top = 88.5
    h = 10.0
    gap = 2.1
    for i, (label, border, bg, body) in enumerate(layers):
        y = top - i * (h + gap) - h
        # Layer container
        box = mpatches.FancyBboxPatch((3, y), 94, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                      facecolor=bg, edgecolor=border, linewidth=1.8)
        ax.add_patch(box)
        # Left header pill
        pill = mpatches.FancyBboxPatch((3.6, y + 0.7), 20.8, h - 1.4, boxstyle="round,pad=0.1,rounding_size=0.9",
                                       facecolor=border, edgecolor=border, linewidth=0.5)
        ax.add_patch(pill)
        ax.text(14.0, y + h / 2, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        # Body text
        ax.text(26.2, y + h / 2, body, ha="left", va="center", fontsize=7.9, color="#0f172a", linespacing=1.45)
        # Down arrow to next layer
        if i < len(layers) - 1:
            ax.annotate("", xy=(50, y - gap + 0.25), xytext=(50, y - 0.1),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.6))

    # Vertical safety/contract rail on right edge
    ax.text(98.2, 47, "CONTRACT_v0.1  •  100% OFFLINE  •  DETERMINISTIC SEED  •  NO PHYSICS BYPASS",
            rotation=90, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#64748b")

    fig.tight_layout(pad=0.4)
    fig.savefig(out_dir / "kairos_7layer_architecture.png", dpi=170, bbox_inches="tight")
    fig.savefig(out_dir / "kairos_7layer_architecture.svg", bbox_inches="tight")
    plt.close(fig)

    # Diagram 2: Contract Data & Inference Flow
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")
    ax.text(50, 33.2, "KAIROS — End-to-End Contract Data, Inference & Decision Flow (CONTRACT_v0.1)",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")

    nodes = [
        (3, 14, 15, 13, "#eff6ff", "#1e3a8a", "Inputs\n(M1 + Public)\n\nLandscape.npz\nWeather.npz\nScenario.json"),
        (21, 14, 15, 13, "#f0fdfa", "#0f766e", "Evidence &\nObs Operator\n\nObservation.json\nmask=0 != no-fire\nTrust + Defects"),
        (39, 14, 16, 13, "#f5f3ff", "#6d28d9", "Posterior\nInference (M2)\n\nSMC + Model 7\nArrivalFields.npz\np20/p50/p80, burn_p"),
        (58, 14, 15, 13, "#fff1f2", "#be123c", "Risk-Aware\nPlan / Dispatch\n\nMin-Cut + VOI\nAlphaFire (sim)\nActions.json"),
        (76, 14, 21, 13, "#fffbeb", "#b45309", "Audited Engine\n& Platform (M2/M4)\n\nengine.py step()\nTrace.npz + run_hash\nMetrics.json + replay.html"),
    ]
    for x, y, w, h, bg, bd, txt in nodes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0",
                                             facecolor=bg, edgecolor=bd, linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#0f172a", linespacing=1.35)
    for (x1, _, w1, _, _, _, _), (x2, _, _, _, _, _, _) in zip(nodes[:-1], nodes[1:]):
        ax.annotate("", xy=(x2 - 0.3, 20.5), xytext=(x1 + w1 + 0.3, 20.5),
                    arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.7))

    # Feedback loop: Engine -> Observation & Posterior; Platform -> Rigor Accountability
    ax.annotate("", xy=(28.5, 13.7), xytext=(86.5, 13.7),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.3, connectionstyle="arc3,rad=0.14", ls="--"))
    ax.text(57.5, 5.2, "Next tick: simulated ground state -> noisy Observation.json (mask, latency) -> SMC posterior update  |  Rigor Audit: PPC, Shapley/LOO, Conformal, Sensitivity, Failure Taxonomy",
            ha="center", va="center", fontsize=7.6, color="#334155",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f5f9", edgecolor="#94a3b8"))

    fig.tight_layout(pad=0.4)
    fig.savefig(out_dir / "kairos_data_inference_flow.png", dpi=170, bbox_inches="tight")
    fig.savefig(out_dir / "kairos_data_inference_flow.svg", bbox_inches="tight")
    plt.close(fig)


def draw_gefs_rank_histograms(gefs: dict) -> None:
    out_dir = SUB / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    vars_meta = [("2t", "2m Temperature (°C)"), ("2r", "2m Rel. Humidity (%)"), ("wind_ms", "10m Wind Speed (m/s)")]
    leads = [("f006", "Lead f006 (6h)"), ("f024", "Lead f024 (24h)")]
    for ri, (lh, llbl) in enumerate(leads):
        for ci, (vk, vlbl) in enumerate(vars_meta):
            d = gefs["by_var_lead"][vk][lh]
            hist = d["rank_hist_6bins"]
            ax = axes[ri, ci]
            bars = ax.bar(range(6), hist, color="#2563eb" if vk != "2t" else "#dc2626", alpha=0.85, edgecolor="white")
            exp = sum(hist) / 6.0
            ax.axhline(exp, color="#0f172a", ls="--", lw=1.2, label=f"Uniform ({exp:.1f})")
            ax.set_xticks(range(6))
            ax.set_title(f"{vlbl} — {llbl}\nRMSE={d['rmse']:.2f}, bias={d['bias']:+.2f}, s/s={d['spread_skill_ratio']:.2f}, CRPS={d['mean_crps']:.2f}", fontsize=8.8)
            ax.set_xlabel("Obs Rank (0..5, 5 members)")
            ax.set_ylabel("Count")
            for b, v in zip(bars, hist):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=7.5)
            ax.legend(fontsize=7)
    fig.suptitle("NOAA GEFS v12 (5-Member) Rank Histograms vs 24 US NOAA ISD Stations (361 Cases, 2024 Jan/Jul/Oct)\n"
                 "2t shows cold forecast bias (obs > max member, right-skewed) + underdispersion; 2r & wind_ms show symmetric U-shaped underdispersion",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "gefs_rank_histograms.png", dpi=150)
    plt.close(fig)


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    (SUB / "results" / "plots").mkdir(parents=True, exist_ok=True)
    (SUB / "manifests").mkdir(parents=True, exist_ok=True)

    draw_architecture_diagrams()
    gefs = load_json("experiments/public_multimodal/phase4_gefs_multidate/metrics.json")
    draw_gefs_rank_histograms(gefs)

    # Copy authentic experimental plots
    plot_copies = [
        ("experiments/public_multimodal/phase4_sen2fire/architecture_comparison.png", "p2_sen2fire_arch_comparison.png"),
        ("experiments/public_multimodal/phase4_sen2fire/failure_cases_scene4.png", "p2_sen2fire_failure_cases.png"),
        ("experiments/public_multimodal/phase4_eo4w_fusion/fusion_and_robustness.png", "p1_eo4w_fusion_robustness.png"),
        ("experiments/public_multimodal/p5_fpa_fod_v2/p5_v2_diagnostics.png", "p5_fpa_fod_v2_diagnostics.png"),
        ("experiments/public_multimodal/p6_n3_weather_v2/p6_v2_diagnostics.png", "p6_weather_v2_diagnostics.png"),
        ("docs/rigor/plots/n3_ppc_rank_hist.png", "rigor_n3_ppc_rank_hist.png"),
        ("docs/rigor/plots/sensitivity_tornado.png", "rigor_sensitivity_tornado.png"),
    ]
    for src, dst in plot_copies:
        sp = ROOT / src
        if sp.is_file():
            shutil.copy2(sp, SUB / "results" / "plots" / dst)

    # Sen2Fire exact reconciliation manifest
    sm = load_json("data/public/raw/sen2fire/meta/smoke_manifest.json")
    p52 = load_json("data/public/raw/sen2fire/meta/pilot52_manifest.json")
    p4e = load_json("data/public/raw/sen2fire/meta/phase4_expand_manifest.json")
    s1 = {r["name"] for r in sm.get("results", [])}
    s2 = {r["name"] for r in p52.get("results", [])}
    s3 = {r["name"] for r in p4e.get("results", [])}
    recon = {
        "smoke_manifest_count": len(s1),
        "pilot52_manifest_count": len(s2),
        "phase3_unique_total": len(s1 | s2),
        "phase4_expand_manifest_count": len(s3),
        "overlap_between_batches": sorted((s1 | s2) & s3),
        "formula": f"{len(s1)} + {len(s2)} + {len(s3)} - {len((s1 | s2) & s3)} = {len(s1 | s2 | s3)}",
        "unique_patches_total": len(s1 | s2 | s3),
        "explanation": "scene4/scene_4_patch_15_12.npz was selected independently in both pilot52_manifest.json (seed 2026) and phase4_expand_manifest.json (seed 4040), where fetch_sen2fire_range.py detected it on disk and logged status='cached' rather than duplicating it.",
    }
    (SUB / "manifests" / "sen2fire_reconciliation.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    # Consolidated experiment ledger (JSON + CSV)
    s2_m = load_json("experiments/public_multimodal/phase4_sen2fire/metrics.json")
    eo_m = load_json("experiments/public_multimodal/phase4_eo4w_fusion/metrics.json")
    p5_v1 = load_json("experiments/public_multimodal/p5_fpa_fod/metrics.json")
    p5_v2 = load_json("experiments/public_multimodal/p5_fpa_fod_v2/metrics.json")
    p6_v1 = load_json("experiments/public_multimodal/p6_n3_weather/metrics.json")
    p6_v2 = load_json("experiments/public_multimodal/p6_n3_weather_v2/metrics.json")
    p1_v1 = load_json("experiments/public_multimodal/p1_eo4wildfires_v1/metrics.json")
    p2_v1 = load_json("experiments/public_multimodal/p2_sen2fire_v1/metrics.json")
    reg = load_json("KAIROS_MODEL_REGISTRY.json")
    gg = load_json("docs/rigor/results/gap_gate_results.json")

    ledger = {
        "schema": "kairos-final-experiment-ledger-v1",
        "frozen_utc": now,
        "git_branch": "kairos/rigor-gap-gates",
        "base_commit": "4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2",
        "sen2fire_reconciliation": recon,
        "core_simulated_models_registry": reg.get("models", []),
        "rigor_gap_gates": gg,
        "public_data_experiments": {
            "P1_eo4wildfires_v1_phase3": p1_v1,
            "P1_eo4wildfires_phase4_fusion_33models": {k: v for k, v in eo_m.items() if k != "runs"},
            "P2_sen2fire_v1_phase3": {k: v for k, v in p2_v1.items() if k != "runs"},
            "P2_sen2fire_phase4_20models": {k: v for k, v in s2_m.items() if k != "runs"},
            "P5_fpa_fod_v1_pilot_biased": p5_v1,
            "P5_fpa_fod_v2_unbiased_33600": p5_v2,
            "P6_weather_v1_4station_winter": p6_v1,
            "P6_weather_v2_24station_prevruns": p6_v2,
            "P6_gefs_multidate_5mem_361cases": gefs,
        },
    }
    (SUB / "results" / "consolidated_experiment_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    csv_rows = []
    for m in reg.get("models", []):
        csv_rows.append({
            "track": f"Core-{m.get('member','')}",
            "experiment": m.get("id") or m.get("name"),
            "data_type": "simulated-trained" if m.get("id") != "diff_eikonal" else "physics-validated",
            "metric_name": "verdict_summary",
            "value": m.get("verdict"),
            "notes": m.get("notes", ""),
        })
    for k, v in eo_m.get("aggregated", {}).items():
        csv_rows.append({
            "track": "P1-EO4W-Phase4",
            "experiment": k,
            "data_type": "real-public (CC BY-SA 4.0, 327 events)",
            "metric_name": "clean_PR_AUC_3seed",
            "value": v["clean_pr_auc_mean"],
            "notes": f"std={v['clean_pr_auc_std']} ROC={v['clean_roc_auc_mean']} F1={v['clean_f1_mean']} evF1={v['clean_event_macro_f1_mean']} noOpt={v['no_optical_pr_auc_mean']} noSAR={v['no_sar_pr_auc_mean']}",
        })
    for k, v in s2_m.get("aggregated", {}).items():
        csv_rows.append({
            "track": "P2-Sen2Fire-Phase4",
            "experiment": k,
            "data_type": "real-public (CC BY 4.0, 127 patches)",
            "metric_name": "scene4_PR_AUC",
            "value": v["pr_auc_mean"],
            "notes": f"seeds={v['n_seeds']} std={v['pr_auc_std']} ROC={v['roc_auc_mean']} F1={v['f1_mean']} IoU={v['iou_mean']} Brier={v['brier_mean']}",
        })
    if p5_v2:
        t = p5_v2["temporal_holdout"]
        csv_rows.append({"track": "P5-FPA-FOD-v2", "experiment": "LightGBM_3seed_ens", "data_type": "real-public (USFS PD, 33600 rows)", "metric_name": "temporal_log1p_R2", "value": t["lightgbm"]["ensemble_reg"]["log1p_r2"], "notes": f"MAE={t['lightgbm']['ensemble_reg']['log1p_mae']} PR-AUC={t['lightgbm']['ensemble_cls']['pr_auc']} ROC={t['lightgbm']['ensemble_cls']['roc_auc']}"})
        csv_rows.append({"track": "P5-FPA-FOD-v2", "experiment": "XGBoost_3seed_ens", "data_type": "real-public (USFS PD, 33600 rows)", "metric_name": "temporal_log1p_R2", "value": t["xgboost"]["ensemble_reg"]["log1p_r2"], "notes": f"MAE={t['xgboost']['ensemble_reg']['log1p_mae']} PR-AUC={t['xgboost']['ensemble_cls']['pr_auc']} ROC={t['xgboost']['ensemble_cls']['roc_auc']}"})
    if p6_v2:
        for var in ("temp_c", "rh_pct", "wind_speed_ms"):
            lr = p6_v2["loso_day1"][var]
            csv_rows.append({"track": "P6-Weather-v2", "experiment": f"LOSO_{var}_GP", "data_type": "real-public (ISD PD + Open-Meteo CC BY 4.0, 41515 pairs)", "metric_name": "RMSE_day1", "value": lr["gp_residual"]["rmse"], "notes": f"raw={lr['raw']['rmse']} lgb={lr['lgb_residual']['rmse']} cov90={lr['gp_residual']['cov90']} KS={lr['gp_residual']['pit_ks_stat']}"})
    for vk in ("2t", "2r", "wind_ms"):
        for lh in ("f006", "f024"):
            d = gefs["by_var_lead"][vk][lh]
            csv_rows.append({"track": "P6-GEFS-MultiDate", "experiment": f"{vk}_{lh}", "data_type": "real-public (NOAA GEFS PD, 5 mem, 361 cases)", "metric_name": "CRPS", "value": d["mean_crps"], "notes": f"RMSE={d['rmse']} bias={d['bias']} s/s={d['spread_skill_ratio']} rank={d['rank_hist_6bins']}"})
    with (SUB / "results" / "consolidated_experiment_ledger.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["track", "experiment", "data_type", "metric_name", "value", "notes"])
        w.writeheader()
        w.writerows(csv_rows)

    # Checkpoint manifest (ALL .pt / .txt / .json model checkpoints across repo, zero binary duplication!)
    ckpt_rows = []
    scan_dirs = [
        ("m1-ml", ROOT / "m1-data/ml/artifacts"),
        ("m2-ml", ROOT / "m2-physics/ml/artifacts"),
        ("m3-ml", ROOT / "m3-decision/ml/work/weights"),
        ("phase3-p1", ROOT / "experiments/public_multimodal/p1_eo4wildfires_v1"),
        ("phase3-p2", ROOT / "experiments/public_multimodal/p2_sen2fire_v1"),
        ("phase3-p5v1", ROOT / "experiments/public_multimodal/p5_fpa_fod"),
        ("phase3-p5v2", ROOT / "experiments/public_multimodal/p5_fpa_fod_v2"),
        ("phase4-p1", ROOT / "experiments/public_multimodal/phase4_eo4w_fusion"),
        ("phase4-p2", ROOT / "experiments/public_multimodal/phase4_sen2fire"),
    ]
    for grp, d in scan_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in (".pt", ".pth", ".onnx") or (p.suffix in (".txt", ".json") and p.name.startswith(("lgb_", "xgb_"))):
                ckpt_rows.append({
                    "group": grp,
                    "path": p.relative_to(ROOT).as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "excluded_from_source_zip": "Yes (large/regenerable binary; referenced via manifest)" if p.suffix in (".pt", ".pth", ".onnx") else "No",
                })
    with (SUB / "manifests" / "checkpoint_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "path", "bytes", "sha256", "excluded_from_source_zip"])
        w.writeheader()
        w.writerows(ckpt_rows)

    # Copy dataset manifest catalog CSV into submission/manifests/
    cat_csv = ROOT / "data/public/manifests/public_dataset_catalog.csv"
    if cat_csv.is_file():
        shutil.copy2(cat_csv, SUB / "manifests" / "dataset_manifest.csv")
    cat_xlsx = ROOT / "data/public/manifests/public_dataset_catalog.xlsx"
    if cat_xlsx.is_file():
        shutil.copy2(cat_xlsx, SUB / "results" / "public_dataset_catalog.xlsx")

    print(f"Built submission assets: ledger={len(csv_rows)} rows, checkpoints={len(ckpt_rows)} files, plots={len(list((SUB/'results'/'plots').glob('*.png')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
