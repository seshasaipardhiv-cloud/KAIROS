"""Update canonical public dataset catalog (CSV + 8-sheet XLSX) with Phase 3 results.

Preserves ALL historical P5_pilot_v1 and P6_v1 rows alongside Phase 3 v2/real-imagery runs:
  - P2_sen2fire_v1 (56 real HTTP-Range extracted patches, official scene1/2/3/4 splits)
  - P1_eo4wildfires_v1 (20 real streamed .nc events, official train/val/test splits)
  - P5_fpa_fod_v2 (33,600 unbiased records across 21 years 1992-2024, 52 states)
  - P6_n3_weather_v2 (24 US stations, 41,515 fixed-lead hourly pairs, Open-Meteo CC BY 4.0)
  - GEFS v12 5-member ensemble GRIB2 decode verified via eccodes 2.50.1
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "public" / "manifests"


def dir_stats(p: Path) -> tuple[int, int]:
    if not p.exists():
        return 0, 0
    files = [f for f in p.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def main() -> int:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    raw = ROOT / "data" / "public" / "raw"

    p1 = load_json(ROOT / "experiments/public_multimodal/p1_eo4wildfires_v1/metrics.json")
    p2 = load_json(ROOT / "experiments/public_multimodal/p2_sen2fire_v1/metrics.json")
    p5_v1 = load_json(ROOT / "experiments/public_multimodal/p5_fpa_fod/metrics.json")
    p5_v2 = load_json(ROOT / "experiments/public_multimodal/p5_fpa_fod_v2/metrics.json")
    p6_v1 = load_json(ROOT / "experiments/public_multimodal/p6_n3_weather/metrics.json")
    p6_v2 = load_json(ROOT / "experiments/public_multimodal/p6_n3_weather_v2/metrics.json")
    gefs5 = load_json(raw / "noaa_gefs/ens_20240115_00z_f006/gefs_6mem_decoded_summary.json")

    f_eo, b_eo = dir_stats(raw / "eo4wildfires")
    f_s2, b_s2 = dir_stats(raw / "sen2fire")
    f_fl, b_fl = dir_stats(raw / "floga")
    f_mt, b_mt = dir_stats(raw / "mtbs")
    f_fp1, b_fp1 = dir_stats(raw / "fpa_fod")
    f_fp2, b_fp2 = dir_stats(raw / "fpa_fod_v2")
    f_ge, b_ge = dir_stats(raw / "noaa_gefs")
    f_is1, b_is1 = dir_stats(raw / "noaa_isd")
    f_is2, b_is2 = dir_stats(raw / "noaa_isd_v2")
    f_om2, b_om2 = dir_stats(raw / "open_meteo_prevruns_v2")

    # 1. dataset_inventory
    inv_rows = [
        {"dataset_id": "sen2fire_subset", "name": "Sen2Fire (HTTP-Range Subset)", "status": "trained_evaluated_subset",
         "files": f_s2, "bytes": b_s2, "records_or_patches": 56, "unique_events_or_scenes": 4,
         "target_type": "active_fire_mask (MODIS-derived)", "license": "CC BY 4.0",
         "source_url": "https://zenodo.org/records/10881058", "recorded_utc": now},
        {"dataset_id": "eo4wildfires_prefix", "name": "EO4WildFires (Streamed Prefix)", "status": "trained_evaluated_tiny_prefix",
         "files": f_eo, "bytes": b_eo, "records_or_patches": 20, "unique_events_or_scenes": 20,
         "target_type": "burned_area_mask (EFFIS)", "license": "CC BY-SA 4.0",
         "source_url": "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires", "recorded_utc": now},
        {"dataset_id": "fpa_fod_v1_pilot", "name": "FPA-FOD 7th Ed. (Pilot v1, biased Jan-Feb)", "status": "preserved_historical_pilot",
         "files": f_fp1, "bytes": b_fp1, "records_or_patches": 4500, "unique_events_or_scenes": 4500,
         "target_type": "final_fire_size_retrospective", "license": "US Gov Public Domain (USDA FS)",
         "source_url": "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer", "recorded_utc": now},
        {"dataset_id": "fpa_fod_v2_stratified", "name": "FPA-FOD 7th Ed. (v2 Unbiased 1992-2024)", "status": "trained_evaluated_expanded",
         "files": f_fp2, "bytes": b_fp2, "records_or_patches": p5_v2.get("total_rows", 33600), "unique_events_or_scenes": p5_v2.get("total_rows", 33600),
         "target_type": "final_fire_size_retrospective", "license": "US Gov Public Domain (USDA FS)",
         "source_url": "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer", "recorded_utc": now},
        {"dataset_id": "noaa_isd_v1", "name": "NOAA ISD (Pilot v1, 4 winter stations)", "status": "preserved_historical_pilot",
         "files": f_is1, "bytes": b_is1, "records_or_patches": 2876, "unique_events_or_scenes": 4,
         "target_type": "observed_surface_weather", "license": "US Gov Public Domain (NOAA NCEI)",
         "source_url": "https://noaa-global-hourly-pds.s3.amazonaws.com/", "recorded_utc": now},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "name": "NOAA ISD + Open-Meteo Previous Runs (v2, 24 stations)", "status": "trained_evaluated_multi_station",
         "files": f_is2 + f_om2, "bytes": b_is2 + b_om2, "records_or_patches": p6_v2.get("total_rows", 41515), "unique_events_or_scenes": p6_v2.get("n_stations", 24),
         "target_type": "paired_fixed_lead_fcst_obs_error", "license": "MIXED: NOAA ISD Public Domain + Open-Meteo CC BY 4.0",
         "source_url": "https://previous-runs-api.open-meteo.com/v1/forecast", "recorded_utc": now},
        {"dataset_id": "noaa_gefs_v12_ens", "name": "NOAA GEFS v12 GRIB2 (5-member decoded)", "status": "decoded_verified_subset",
         "files": f_ge, "bytes": b_ge, "records_or_patches": len(gefs5.get("members_decoded", [])), "unique_events_or_scenes": 1,
         "target_type": "ensemble_weather_grib2", "license": "US Gov Public Domain (NOAA NCEP)",
         "source_url": "https://noaa-gefs-pds.s3.amazonaws.com/", "recorded_utc": now},
        {"dataset_id": "floga_v2", "name": "FLOGA v2 (GeoTIFFs)", "status": "metadata_only_exceeds_disk_1.23TB",
         "files": f_fl, "bytes": b_fl, "records_or_patches": 326, "unique_events_or_scenes": 326,
         "target_type": "burned_area_mask", "license": "CC BY 4.0 (HF v2); MIT (code)",
         "source_url": "https://huggingface.co/datasets/orion-ai-lab/FLOGA-GeoTIFFs", "recorded_utc": now},
        {"dataset_id": "mtbs", "name": "MTBS", "status": "metadata_only_rest_migrated_403",
         "files": f_mt, "bytes": b_mt, "records_or_patches": 0, "unique_events_or_scenes": 0,
         "target_type": "burn_severity_class", "license": "US Gov Public Domain [VERIFY]",
         "source_url": "https://burnseverity.cr.usgs.gov/direct-download?product=MTBS", "recorded_utc": now},
    ]

    # 2. license_provenance
    lic_rows = [
        {"dataset_id": "sen2fire_subset", "provenance": "observed (S2/S5P) + derived_label (MODIS)", "license": "CC BY 4.0", "attribution_required": "Yes (Sen2Fire Zenodo 10881058)", "commercial_ok": "Yes with attribution", "note": "CRC32-verified HTTP 206 Range extraction"},
        {"dataset_id": "eo4wildfires_prefix", "provenance": "observed (S1/S2) + reanalysis/wx (NASA POWER) + derived_label (EFFIS)", "license": "CC BY-SA 4.0", "attribution_required": "Yes + ShareAlike", "commercial_ok": "Yes with SA", "note": "Streamed prefix; burned_mask NaN=0"},
        {"dataset_id": "fpa_fod_v2_stratified", "provenance": "observed_record", "license": "US Gov Public Domain (USDA FS)", "attribution_required": "Recommended", "commercial_ok": "Yes", "note": "Evenly-spaced resultOffset strata fix v1 DOY bias"},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "provenance": "observed (ISD) paired with forecast (Open-Meteo Previous Runs)", "license": "MIXED: Public Domain + CC BY 4.0", "attribution_required": "YES for Open-Meteo CC BY 4.0", "commercial_ok": "Yes with CC BY 4.0 attribution", "note": "NOT wholly public domain; fixed leads day1/2/3"},
        {"dataset_id": "noaa_gefs_v12_ens", "provenance": "forecast (ensemble)", "license": "US Gov Public Domain (NOAA)", "attribution_required": "Recommended", "commercial_ok": "Yes", "note": "Decoded via eccodes 2.50.1 in .venv-kairos-train"},
    ]

    # 3. data_quality
    qual_rows = [
        {"dataset_id": "sen2fire_subset", "nodata_frac": 0.0, "positive_frac": 0.02413, "duplicates": 0, "issues_found": "aerosol stored in separate .npz key (fixed); 56/2466 archive subset"},
        {"dataset_id": "eo4wildfires_prefix", "nodata_frac": 0.0, "positive_frac": "varies per event", "duplicates": 0, "issues_found": "burned_mask NaN=unburned background (fixed); 2/20 cubes missing S1 pass"},
        {"dataset_id": "fpa_fod_v1_pilot", "nodata_frac": 0.0, "positive_frac": 0.04467, "duplicates": 0, "issues_found": "SEVERE ordering bias: 90% Jan-Feb DOY<=61"},
        {"dataset_id": "fpa_fod_v2_stratified", "nodata_frac": 0.0, "positive_frac": p5_v2.get("temporal_holdout", {}).get("large_rate_test", 0.01391), "duplicates": 0, "issues_found": "Unbiased DOY q10=52 q50=160 q90=300; no weather/fuel covariates"},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "nodata_frac": "low", "positive_frac": None, "duplicates": 0, "issues_found": "medford_or missing month 9 slice; deterministic Previous Runs (not GEFS ensemble)"},
        {"dataset_id": "noaa_gefs_v12_ens", "nodata_frac": 0.0, "positive_frac": None, "duplicates": 0, "issues_found": "5/6 members decoded (gep05 empty .idx); single valid time 2024-01-15T06Z"},
    ]

    # 4. event_counts
    ec_rows = [
        {"dataset_id": "sen2fire_subset", "unit": "512x512 patches (NOT unique events)", "train": 34, "val": 11, "test": 11, "total": 56, "full_archive_total": 2466},
        {"dataset_id": "eo4wildfires_prefix", "unit": "unique wildfire event .nc cubes", "train": 15, "val": 3, "test": 2, "total": 20, "full_archive_total": 31730},
        {"dataset_id": "fpa_fod_v1_pilot", "unit": "unique ignition records", "train": 1500, "val": 1500, "test": 1500, "total": 4500, "full_archive_total": "~2.66M"},
        {"dataset_id": "fpa_fod_v2_stratified", "unit": "unique ignition records", "train": 22400, "val": 4800, "test": 6400, "total": 33600, "full_archive_total": "~2.66M"},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "unit": "paired station-hours (24 stations)", "train": "Jan+Jul", "val": "LOSO", "test": "Sep+Oct", "total": p6_v2.get("total_rows", 41515), "full_archive_total": "ongoing"},
    ]

    # 5. split_statistics
    ss_rows = [
        {"experiment_id": "P2_sen2fire_v1", "split_scheme": "official study-area scenes (scene1+2 / scene3 / scene4)", "overlap_verified": 0, "pos_train": 225124, "pos_val": 33597, "pos_test": 95482},
        {"experiment_id": "P1_eo4wildfires_v1", "split_scheme": "official event-disjoint files_{train,val,test}.csv.gz", "overlap_verified": 0, "pos_train": "15/15 events", "pos_val": "3/3 events", "pos_test": "2/2 events"},
        {"experiment_id": "P5_fpa_fod_v2", "split_scheme": "temporal 1992-2017 / 2018-2020 / 2021-2024 + geo holdout MW+SW", "overlap_verified": 0, "pos_train": "22400 rows", "pos_val": "4800 rows", "pos_test": "6400 rows (89 large)"},
        {"experiment_id": "P6_n3_weather_v2", "split_scheme": "24-station LOSO + temporal Jan+Jul -> Sep+Oct", "overlap_verified": 0, "pos_train": "23 stations / Jan+Jul", "pos_val": "N/A", "pos_test": "1 held-out station / Sep+Oct"},
    ]

    # 6. training_runs
    tr_rows = [
        {"experiment_id": "P2_sen2fire_v1", "model": "CompactUNet (rgb/12ch/13ch)", "hardware": "CPU", "resolution_or_rows": "256x256 x 56 patches", "epochs_or_iters": 18, "status": "completed", "dir": "experiments/public_multimodal/p2_sen2fire_v1"},
        {"experiment_id": "P1_eo4wildfires_v1", "model": "SmallUNet (s2/s1/s1+s2/s1+s2+wx)", "hardware": "CPU", "resolution_or_rows": "64x64 x 20 events", "epochs_or_iters": 25, "status": "completed", "dir": "experiments/public_multimodal/p1_eo4wildfires_v1"},
        {"experiment_id": "P5_pilot_v1", "model": "LightGBM + XGBoost (preserved biased pilot)", "hardware": "CPU", "resolution_or_rows": "4,500 rows", "epochs_or_iters": "early_stop", "status": "preserved_historical", "dir": "experiments/public_multimodal/p5_fpa_fod"},
        {"experiment_id": "P5_fpa_fod_v2", "model": "LightGBM + XGBoost (3-seed ens)", "hardware": "CPU", "resolution_or_rows": "33,600 rows (21 yrs)", "epochs_or_iters": "early_stop", "status": "completed", "dir": "experiments/public_multimodal/p5_fpa_fod_v2"},
        {"experiment_id": "P6_v1", "model": "BC + LGB residual (4 winter stations, preserved)", "hardware": "CPU", "resolution_or_rows": "2,876 pairs", "epochs_or_iters": "early_stop", "status": "preserved_historical", "dir": "experiments/public_multimodal/p6_n3_weather"},
        {"experiment_id": "P6_n3_weather_v2", "model": "Raw + BC + GP + LGB (LOSO + temporal)", "hardware": "CPU", "resolution_or_rows": f"{p6_v2.get('total_rows', 0)} pairs x 24 stations", "epochs_or_iters": "24-fold LOSO", "status": "completed" if p6_v2 else "running", "dir": "experiments/public_multimodal/p6_n3_weather_v2"},
    ]

    # 7. model_metrics
    mm_rows = []
    for r in p2.get("runs", []):
        tm = r["test_metrics"]
        mm_rows.append({"experiment_id": "P2_sen2fire_v1", "model": r["mode"], "split": "scene4 test",
                        "primary_metric": "PR-AUC", "value": tm["pr_auc"], "secondary": f"ROC={tm['roc_auc']} F1={tm['f1']} IoU={tm['iou']} FPR={tm['fpr']}"})
    for r in p1.get("runs", []):
        tm = r["test"]
        mm_rows.append({"experiment_id": "P1_eo4wildfires_v1", "model": r["modality"], "split": "official test (n=2)",
                        "primary_metric": "PR-AUC", "value": tm["pr_auc"], "secondary": f"ROC={tm['roc_auc']} F1={tm['f1']} IoU={tm['iou']}"})
    if p5_v2:
        t = p5_v2["temporal_holdout"]
        mm_rows.append({"experiment_id": "P5_fpa_fod_v2", "model": "LGB_ens", "split": "2021-2024 temporal",
                        "primary_metric": "log1p_R2", "value": t["lightgbm"]["ensemble_reg"]["log1p_r2"],
                        "secondary": f"MAE={t['lightgbm']['ensemble_reg']['log1p_mae']} PR-AUC={t['lightgbm']['ensemble_cls']['pr_auc']} ROC={t['lightgbm']['ensemble_cls']['roc_auc']}"})
        mm_rows.append({"experiment_id": "P5_fpa_fod_v2", "model": "XGB_ens", "split": "2021-2024 temporal",
                        "primary_metric": "log1p_R2", "value": t["xgboost"]["ensemble_reg"]["log1p_r2"],
                        "secondary": f"MAE={t['xgboost']['ensemble_reg']['log1p_mae']} PR-AUC={t['xgboost']['ensemble_cls']['pr_auc']} ROC={t['xgboost']['ensemble_cls']['roc_auc']}"})
    if p6_v2:
        for var in ("temp_c", "rh_pct", "wind_speed_ms"):
            lr = p6_v2["loso_day1"][var]
            mm_rows.append({"experiment_id": "P6_n3_weather_v2", "model": f"GP_{var}", "split": "24-st LOSO day1",
                            "primary_metric": "RMSE", "value": lr["gp_residual"]["rmse"],
                            "secondary": f"raw={lr['raw']['rmse']} lgb={lr['lgb_residual']['rmse']} cov90={lr['gp_residual']['cov90']}"})

    # 8. deployment_status
    dep_rows = [
        {"component": "P2_sen2fire_v1", "verdict": "PARTIAL_PILOT_PROMISING", "real_data_validated": "Yes (56/2466 patches, scene4)", "production_ready": "No (needs full archive + calibration)"},
        {"component": "P1_eo4wildfires_v1", "verdict": "PARTIAL_TINY_PREFIX", "real_data_validated": "Yes (20/31730 events)", "production_ready": "No (bandwidth-limited prefix)"},
        {"component": "P5_fpa_fod_v2", "verdict": "DIAGNOSTIC_BASELINE", "real_data_validated": "Yes (33,600 unbiased records)", "production_ready": "No (no weather/fuel inputs; NOT spread forecast)"},
        {"component": "P6_n3_weather_v2", "verdict": "VALIDATED_DETERMINISTIC_PILOT" if p6_v2 else "IN_PROGRESS", "real_data_validated": "Yes (24 stations, fixed lead)", "production_ready": "Partial (deterministic Open-Meteo; GEFS multi-date pending)"},
        {"component": "GEFS_v12_decoder", "verdict": "DECODE_VERIFIED_5MEM", "real_data_validated": "Yes (eccodes 2.50.1, 2024-01-15)", "production_ready": "Infrastructure ready (.venv-kairos-train)"},
        {"component": "external_user_dataset", "verdict": "RESERVED_UNTOUCHED", "real_data_validated": "Pending user supply", "production_ready": "Holdout preserved"},
    ]

    df_inv = pd.DataFrame(inv_rows)
    df_inv.to_csv(MANIFEST_DIR / "public_dataset_catalog.csv", index=False)
    xlsx_path = MANIFEST_DIR / "public_dataset_catalog.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        df_inv.to_excel(xw, sheet_name="dataset_inventory", index=False)
        pd.DataFrame(lic_rows).to_excel(xw, sheet_name="license_provenance", index=False)
        pd.DataFrame(qual_rows).to_excel(xw, sheet_name="data_quality", index=False)
        pd.DataFrame(ec_rows).to_excel(xw, sheet_name="event_counts", index=False)
        pd.DataFrame(ss_rows).to_excel(xw, sheet_name="split_statistics", index=False)
        pd.DataFrame(tr_rows).to_excel(xw, sheet_name="training_runs", index=False)
        pd.DataFrame(mm_rows).to_excel(xw, sheet_name="model_metrics", index=False)
        pd.DataFrame(dep_rows).to_excel(xw, sheet_name="deployment_status", index=False)

    print(f"Updated {MANIFEST_DIR / 'public_dataset_catalog.csv'} and {xlsx_path} (8 sheets)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
