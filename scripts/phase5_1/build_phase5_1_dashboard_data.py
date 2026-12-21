"""Assemble compact offline Phase 5.1 dashboard bundle `m4-platform/dist/phase5_1_data.json`.

Strictly segregates OBSERVED / DERIVED / FORECAST / SIMULATED / INSTRUCTIONAL TEXT.
Never copies raw personal paths or large raw CSV archives.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "experiments" / "phase5_1" / "metrics"
CORPUS = ROOT / "experiments" / "phase5_1" / "instruction_corpus" / "filtered_instruction_corpus.jsonl"
OUT = ROOT / "m4-platform" / "dist" / "phase5_1_data.json"


def main() -> None:
    inst = json.loads((MET / "instruction_dataset_audit.json").read_text(encoding="utf-8"))
    rel = json.loads((MET / "reliability_and_physics.json").read_text(encoding="utf-8"))
    voi = json.loads((MET / "closed_loop_voi_and_shapley.json").read_text(encoding="utf-8"))
    probe = json.loads((MET / "real_world_dataset_probe.json").read_text(encoding="utf-8"))

    # Keep small preview (6 curated excerpts, strictly tagged unverified instructional text)
    excerpts = []
    if CORPUS.exists():
        for line in CORPUS.read_text(encoding="utf-8").splitlines()[:6]:
            if line.strip():
                rec = json.loads(line)
                excerpts.append({
                    "source_id": rec["source_id"],
                    "row_id": rec["row_id"],
                    "topic": rec["topic"],
                    "quality_score": rec["quality_score"],
                    "verified_evidence": False,
                    "provenance_tag": "instructional_text",
                    "prompt_excerpt": rec["prompt_excerpt"][:240],
                    "completion_excerpt": rec["completion_excerpt"][:300],
                })

    # Recompute obs-coverage disclosure note using Phase 5.1 last_obs fix
    bundle = {
        "schema": "kairos_phase5_1_dashboard_data_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "real_fine_grid_validated": False,
        "evidence_categories": [
            {"tag": "OBSERVED", "examples": "EO4WildFires (327), Sen2Fire (127), FPA-FOD v2 (33,600), NOAA ISD v2 (41,515)"},
            {"tag": "DERIVED", "examples": "Slope/aspect, reliability maps, conformal intervals, reachability masks, Shapley φ"},
            {"tag": "FORECAST", "examples": "NOAA GEFS v12 (361), noisy causal forecast wind timelines (persisted past cutoff)"},
            {"tag": "SIMULATED", "examples": "THE BLACKOUT (CAL01 + 2 blind), Phase 5 M2 corpus (42 events, 32x32, 100 m, 10 min)"},
            {"tag": "INSTRUCTIONAL TEXT", "examples": "Two supplied LLM-style CSVs (10,000 rows audited, unverified — NEVER numeric truth)"},
        ],
        "instruction_audit": {
            "numeric_training_allowed": False,
            "scientific_ground_truth_allowed": False,
            "combined": inst["combined"],
            "datasets": [
                {
                    "source_id": d["source_id"],
                    "sha256": d["sha256"][:16] + "...",
                    "n_rows": d["n_rows"],
                    "mean_score": d["quality_score_mean"],
                    "status_counts": d["status_counts"],
                    "placeholder": d["placeholder_or_omitted"],
                    "fabricated_csv": d["fabricated_table_or_csv_output"],
                    "truncated": d["truncated_or_unbalanced_fence"],
                    "false_validation": d["false_or_unverified_validation_claim"],
                    "implausible_units": d["implausible_unit_values"],
                    "distinguishes_evidence": d["distinguishes_observed_sim_forecast_hyp"],
                    "numeric_claim_mentions": d["total_numeric_claim_mentions"],
                }
                for d in inst["datasets"]
            ],
            "sample_excerpts_unverified": excerpts,
        },
        "rothermel_parity": rel["rothermel_vector_parity"],
        "hybrid_selection_val_only": rel["hybrid_selection_val_only"],
        "tracks_eval_n8": {
            k: {
                "macro_all_4head_brier": v["macro_all_4head_brier"],
                "ci95": v["macro_all_4head_brier_ci95"],
                "burn_pr": v["heads"]["burning_now"]["pr_auc"],
                "aff_pr": v["heads"]["affected_now"]["pr_auc"],
                "n3_pr": v["heads"]["new_affected_3"]["pr_auc"],
                "n6_pr": v["heads"]["new_affected_6"]["pr_auc"],
                "n6_ece": v["heads"]["new_affected_6"]["ece_10"],
            }
            for k, v in rel["eval_tracks_n8"].items()
        },
        "tracks_stress_n4": {
            k: {
                "macro_all_4head_brier": v["macro_all_4head_brier"],
                "ci95": v["macro_all_4head_brier_ci95"],
            }
            for k, v in rel["stress_tracks_n4"].items()
        },
        "arrival_error_compare": rel["arrival_error_compare"],
        "runtime_and_memory": rel["runtime_and_memory"],
        "ppc_ablation": {
            k: {
                "empirical_coverage": v["empirical_coverage"],
                "nominal_coverage": v["nominal_coverage"],
                "mean_interval_width": v["mean_interval_width"],
                "spread_skill_ratio": v["spread_skill_ratio"],
                "ks_pval": v["event_blocked_ks_pval_median"],
                "n_events": v["n_events"],
            }
            for k, v in rel["ppc_variance_source_ablation"].items()
        },
        "conformal_suite": {
            k: {
                "score_mode": v["score_mode"],
                "sim100": v["event_simultaneous_100pct_cov"],
                "ge95": v["event_ge95pct_cell_cov"],
                "cell_cov": v["mean_per_cell_cov"],
                "width_min": v["mean_width_min"],
                "q_hat": v["q_hat"],
                "failures": v["failure_events"],
            }
            for k, v in rel["conformal_repair_suite"].items()
        },
        "binary_conformal_new6": rel["binary_conformal_new6"],
        "sensitivity_fixed": rel["sensitivity_fixed"],
        "operational_sensitivity": voi["operational_sensitivity_eval8"],
        "objective_definition": voi["objective_definition"],
        "voi_eval8": voi["voi_aggregate_eval8"],
        "voi_stress4": voi["voi_aggregate_stress4"],
        "shapley_eval8": {
            "n_events": voi["shapley_multievent_eval8"]["n_events"],
            "max_efficiency_residual": voi["shapley_multievent_eval8"]["max_efficiency_residual"],
            "aggregate_by_unit": voi["shapley_multievent_eval8"]["aggregate_by_unit"],
            "top_synergy": voi["shapley_multievent_eval8"]["top_synergistic_pairs_J"],
            "top_redundancy": voi["shapley_multievent_eval8"]["top_redundant_pairs_J"],
        },
        "failure_taxonomy_10mode": voi["failure_taxonomy_10mode"],
        "real_world_probe": [
            {
                "zenodo_id": r["zenodo_id"],
                "label": r["label"],
                "license": r.get("license"),
                "total_mb": r.get("total_mb"),
                "n_files": r.get("n_files"),
                "status": "BLOCKED (46.1 GB ZIP)" if r["zenodo_id"] == 8006177 else ("TOP CANDIDATE (not yet ingested)" if r["zenodo_id"] == 16279793 else "PROBED / INSPECTED"),
            }
            for r in probe
        ],
    }
    OUT.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
