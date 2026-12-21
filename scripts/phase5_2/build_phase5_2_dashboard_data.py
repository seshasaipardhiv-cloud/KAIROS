"""Build compact Git-safe Phase 5.2 dashboard JSON bundle for kairos_master.html.

Reads ONLY saved Phase 5.2 metrics/manifests/catalogs (zero retraining, zero raw
third-party geometries, zero BLIND01/BLIND02 access). Emits:
  m4-platform/dist/phase5_2_data.json
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
METRICS = REPO / "experiments" / "phase5_2" / "metrics"
MANIFESTS = REPO / "experiments" / "phase5_2" / "manifests"
OUT_JSON = REPO / "m4-platform" / "dist" / "phase5_2_data.json"


def _median(vals: list[float]) -> float | None:
    clean = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not clean:
        return None
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return round(clean[mid], 4)
    return round(0.5 * (clean[mid - 1] + clean[mid]), 4)


def _float_or_none(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    v = float(raw)
    return v if math.isfinite(v) else None


def _summarize_area_bias(rows: list[dict[str, str]], label: str) -> dict[str, Any]:
    a0 = [_float_or_none(r.get("a0_ha")) for r in rows]
    a1 = [_float_or_none(r.get("a1_ha")) for r in rows]
    growth = [
        (r1 / r0) for r0, r1 in zip(a0, a1) if r0 is not None and r1 is not None and r0 > 0
    ]
    q05 = [_float_or_none(r.get("ens24_q05_ha")) for r in rows]
    q95 = [_float_or_none(r.get("ens24_q95_ha")) for r in rows]
    return {
        "group": label,
        "n_events": len(rows),
        "a0_ha_median": _median([v for v in a0 if v is not None]),
        "a1_ha_median": _median([v for v in a1 if v is not None]),
        "growth_ratio_median": _median(growth),
        "t1_era5_area_err_median": _median(
            [v for v in (_float_or_none(r.get("t1_era5_area_err")) for r in rows) if v is not None]
        ),
        "t2b_area_err_median": _median(
            [v for v in (_float_or_none(r.get("t2b_area_err")) for r in rows) if v is not None]
        ),
        "t3_area_err_median": _median(
            [v for v in (_float_or_none(r.get("t3_area_err")) for r in rows) if v is not None]
        ),
        "t4_area_err_median": _median(
            [v for v in (_float_or_none(r.get("t4_area_err")) for r in rows) if v is not None]
        ),
        "ens24_q05_ha_median": _median([v for v in q05 if v is not None]),
        "ens24_q95_ha_median": _median([v for v in q95 if v is not None]),
    }


def main() -> None:
    ingestion = json.loads((METRICS / "real_ingestion_validation.json").read_text(encoding="utf-8"))
    pt_audit = json.loads((METRICS / "pt_firesprd_audit.json").read_text(encoding="utf-8"))
    nwe_audit = json.loads((METRICS / "nwe_audit.json").read_text(encoding="utf-8"))
    inv = json.loads((METRICS / "inverse_crime_audit.json").read_text(encoding="utf-8"))
    val = json.loads((METRICS / "real_event_validation.json").read_text(encoding="utf-8"))
    acq = json.loads((MANIFESTS / "real_dataset_acquisition_manifest.json").read_text(encoding="utf-8"))

    # Compact event point list for offline canvas geographic map:
    # [lon, lat, ds_code (0=PT, 1=NWE), area_ha, jump_flag, split, event_id]
    map_points: list[list[Any]] = []
    lons_pt: list[float] = []
    lats_pt: list[float] = []
    lons_nwe: list[float] = []
    lats_nwe: list[float] = []
    with (METRICS / "real_events_catalog.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lon = _float_or_none(row.get("lon_wgs84"))
            lat = _float_or_none(row.get("lat_wgs84"))
            if lon is None or lat is None:
                continue
            ds_code = 0 if row["dataset_id"] == "pt_firesprd_v2" else 1
            area_ha = round(float(row.get("area_ha_summary") or 0.0), 2)
            jump_flag = int(row.get("jump_gt15km_flag") or 0)
            map_points.append([
                round(lon, 4),
                round(lat, 4),
                ds_code,
                area_ha,
                jump_flag,
                row.get("split", ""),
                row.get("event_id", ""),
            ])
            if ds_code == 0:
                lons_pt.append(lon)
                lats_pt.append(lat)
            else:
                lons_nwe.append(lon)
                lats_nwe.append(lat)

    eval_rows: list[dict[str, str]] = []
    with (METRICS / "real_event_eval_per_event.csv").open("r", encoding="utf-8", newline="") as f:
        eval_rows = list(csv.DictReader(f))

    pt_eval_rows = [r for r in eval_rows if r["dataset_id"] == "pt_firesprd_v2" and r["split"] == "eval"]
    pt_all_rows = [r for r in eval_rows if r["dataset_id"] == "pt_firesprd_v2"]
    nwe_rows = [r for r in eval_rows if r["dataset_id"] != "pt_firesprd_v2"]

    dataset_checksums = []
    for ds in acq.get("datasets", []):
        files_summary = [
            {
                "key": fi["key"],
                "bytes": fi["download"]["bytes"],
                "md5": fi["download"]["md5"],
                "sha256_prefix16": fi["download"]["sha256"][:16],
                "extracted_files": fi["extracted"]["extracted_file_count"],
            }
            for fi in ds.get("files", [])
        ]
        dataset_checksums.append({
            "zenodo_id": ds["zenodo_id"],
            "label": ds["label"],
            "doi": ds["doi"],
            "license": ds["license"],
            "total_archive_mb": round(ds["total_archive_bytes"] / (1024 * 1024), 2),
            "files": files_summary,
        })

    # Compact per-event evaluation summary table for interactive region/split inspection
    eval_points = [
        {
            "event_id": r["event_id"],
            "dataset_id": r["dataset_id"],
            "split": r["split"],
            "year": int(r["year"]),
            "dt_h": float(r["dt_h"]),
            "a0_ha": float(r["a0_ha"]),
            "a1_ha": float(r["a1_ha"]),
            "b0": float(r["b0_soft_iou"]),
            "t1": float(r["t1_era5_soft_iou"]),
            "t2b": float(r["t2b_soft_iou"]),
            "t3": float(r["t3_soft_iou"]),
            "t4": float(r["t4_soft_iou"]),
            "cov90": int(r["ens24_area_cov90"]),
        }
        for r in eval_rows
    ]

    bundle = {
        "schema": "kairos_phase5_2_dashboard_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "real_validated_overall": False,
        "evidence_badges": [
            {"tag": "SYNTHETIC SIMULATION", "cls": "sim", "scope": "M2 engine, Phase 5/5.1 corpus, Inverse-Crime Audit"},
            {"tag": "REAL RECONSTRUCTED PROGRESSION", "cls": "recon", "scope": "PT-FireSprd v2.0 L1/L2 converging multi-source polygons"},
            {"tag": "REAL SATELLITE-DERIVED OBSERVATION", "cls": "obs", "scope": "NW Europe VIIRS 375 m overpass polygons (KML)"},
            {"tag": "DERIVED FIRE-BEHAVIOUR DESCRIPTOR", "cls": "der", "scope": "PT-FireSprd L2 ROS/spdir/FLI, Soft IoU, Shapley"},
            {"tag": "FORECAST (RETROSPECTIVE ERA5)", "cls": "fcst", "scope": "Open-Meteo ERA5 archive — NOT operational forecast"},
            {"tag": "INSTRUCTIONAL TEXT", "cls": "txt", "scope": "Segregated unverified LLM-style CSV prose (no numeric use)"},
        ],
        "ingestion": {
            "pt_unique_events": ingestion["pt_unique_events"],
            "nwe_unique_events": ingestion["nwe_unique_events"],
            "total_unique_events": ingestion["total_unique_events"],
            "contract_validation_error_count": ingestion["contract_validation_error_count"],
            "contract_validation_sample_errors": ingestion["contract_validation_sample_errors"],
            "event_disjoint_splits_verified": ingestion["event_disjoint_splits_verified"],
            "pt_l2_polygons": pt_audit["l2_total_features"],
            "pt_l3_periods": pt_audit["l3_total_features"],
            "pt_crs": pt_audit["l2_crs"],
            "pt_splits": pt_audit["events_by_split_forward_time"],
            "pt_uncertain_timestamps": pt_audit["features_uncertain_or_missing_timestamp"],
            "pt_missing_ros_p": pt_audit["features_missing_ros_p"],
            "pt_missing_geom": pt_audit["features_missing_geometry"],
            "pt_airborne_geo_events": pt_audit["events_with_airborne_or_geo_sources"],
            "pt_interval_min_p10_p50_p90": pt_audit["interval_duration_min_p10_p50_p90"],
            "pt_bbox": [
                round(min(lons_pt), 4), round(max(lons_pt), 4),
                round(min(lats_pt), 4), round(max(lats_pt), 4),
            ],
            "nwe_polygons": nwe_audit["total_valid_polygons"],
            "nwe_multi_step_events": nwe_audit["multi_step_events_ge2_polys"],
            "nwe_jump_gt15km_flagged": nwe_audit["events_flagged_centroid_jump_gt15km"],
            "nwe_parse_errors": len(nwe_audit["parse_errors"]),
            "nwe_dups_deduped": nwe_audit["duplicates_deduped_across_archives"],
            "nwe_timespan_min_p10_p50_p90": nwe_audit["timespan_duration_min_p10_p50_p90"],
            "nwe_bbox": [
                round(min(lons_nwe), 4), round(max(lons_nwe), 4),
                round(min(lats_nwe), 4), round(max(lats_nwe), 4),
            ],
            "archives": dataset_checksums,
        },
        "map_points_schema": ["lon", "lat", "ds_0pt_1nwe", "area_ha", "jump_gt15km", "split", "event_id"],
        "map_points": map_points,
        "inverse_crime": {
            "evidence_label": inv["evidence_label"],
            "inverse_crime_confirmed": inv["inverse_crime_confirmed"],
            "finding": inv["finding"],
            "in_family_mean": inv["in_family_mean"],
            "out_of_family_mean_all28": inv["out_of_family_mean_all28"],
            "out_of_family_t4_beats_t1_ci95": inv["out_of_family_t4_beats_t1_ci95"],
            "out_of_family_ppc_cov90_mean": inv["out_of_family_ppc_cov90_mean"],
            "by_perturbation": inv["by_perturbation"],
        },
        "real_validation": {
            "weather_provenance": val["weather_provenance"],
            "fuel_assumption": val["fuel_assumption"],
            "zero_retraining_on_real_data": val["zero_retraining_on_real_data"],
            "evaluated_events_total": val["evaluated_events_total"],
            "weather_fetch_failures": val["weather_fetch_failures"],
            "splits": {
                "pt_train_cal_n": val["pt_train_cal_n"],
                "pt_cal_2022": val["pt_cal_2022"],
                "pt_eval_2023_2024": val["pt_eval_2023_2024"],
                "nwe_external_region_test": val["nwe_external_region_test"],
            },
            "area_bias_summary": [
                _summarize_area_bias(pt_eval_rows, "PT eval 2023-2024 (n=24)"),
                _summarize_area_bias(pt_all_rows, "PT all evaluated (n=50)"),
                _summarize_area_bias(nwe_rows, "NW Europe external (n=24)"),
            ],
            "pt_by_qc": val["pt_by_qc"],
            "l2_derived_behaviour_audit": val["l2_derived_behaviour_audit"],
            "cross_region_area_growth_transfer": val["cross_region_area_growth_transfer"],
            "eval_points": eval_points,
        },
        "limitations": [
            "Retrospective ERA5 archive weather is NOT an archived operational weather forecast.",
            "No real fuel-map/DEM/dead-fuel-moisture rasters were fused yet; generic biome priors produced 154.3% median ROS error.",
            "NW Europe VIIRS overpass polygons do NOT beat persistence under frozen zero-shot models (B0=0.5004 vs T1=0.4550, T2b=0.2807).",
            "PT eval 2023-2024 Ens24 areaCov90=0.125 (severely miscalibrated due to +101%..+165% overshoot); ringCov90=0.9566 is an overshoot artifact.",
            "Cross-region Ridge growth transfer fails both ways (PT->NWE R2=-3.4769; NWE->PT R2=-1.8688).",
            "Zero evidence of transferability to Western Ghats or non-European tropical/subtropical biomes.",
            "No real suppression/dispatch logs exist in either archive; dispatch/VOI validation remains simulation-only.",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Wrote {OUT_JSON} ({size_kb:.1f} KiB, {len(map_points)} map pts, {len(eval_points)} eval rows)")


if __name__ == "__main__":
    main()
