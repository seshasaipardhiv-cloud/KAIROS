"""Build canonical public dataset catalog (CSV + Excel 8-sheet workbook).

Outputs:
  - data/public/manifests/public_dataset_catalog.csv
  - data/public/manifests/public_dataset_catalog.xlsx
    Sheets: dataset_inventory, license_provenance, data_quality, event_counts,
            split_statistics, training_runs, model_metrics, deployment_status
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "data" / "public" / "manifests"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_stats(p: Path) -> tuple[int, int]:
    if not p.exists():
        return 0, 0
    files = [f for f in p.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def main() -> int:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    p5_metrics_p = ROOT / "experiments" / "public_multimodal" / "p5_fpa_fod" / "metrics.json"
    p5_metrics = json.loads(p5_metrics_p.read_text(encoding="utf-8")) if p5_metrics_p.is_file() else None

    raw_base = ROOT / "data" / "public" / "raw"
    f_eo, b_eo = dir_stats(raw_base / "eo4wildfires")
    f_s2, b_s2 = dir_stats(raw_base / "sen2fire")
    f_fl, b_fl = dir_stats(raw_base / "floga")
    f_mt, b_mt = dir_stats(raw_base / "mtbs")
    f_fp, b_fp = dir_stats(raw_base / "fpa_fod")
    f_ge, b_ge = dir_stats(raw_base / "noaa_gefs")
    f_is, b_is = dir_stats(raw_base / "noaa_isd")
    f_lf, b_lf = dir_stats(raw_base / "landfire")

    fpa_pq = ROOT / "data" / "public" / "processed" / "tabular" / "fpa_fod.parquet"
    fpa_n = len(pd.read_parquet(fpa_pq)) if fpa_pq.is_file() else 0
    isd_pq = ROOT / "data" / "public" / "processed" / "weather_pairs" / "noaa_isd_72592024257_2024_partial.parquet"
    isd_n = len(pd.read_parquet(isd_pq)) if isd_pq.is_file() else 0

    inv_rows = [
        {
            "dataset_id": "eo4wildfires",
            "name": "EO4WildFires",
            "source_url": "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires",
            "status": "metadata_downloaded_archive_deferred_bandwidth",
            "downloaded_files": f_eo,
            "downloaded_bytes": b_eo,
            "full_archive_gb": 25.47,
            "measured_speed_kbps": 71.1,
            "native_format": "NetCDF (.nc) inside tar.gz",
            "spatial_resolution": "Sentinel-1/2 aligned patches (224x224) + NASA POWER",
            "geographic_coverage": "45 countries",
            "temporal_coverage": "2018-2022",
            "target_type": "burned_area_mask",
            "license": "CC BY-SA 4.0",
            "events_or_records": 31730,
            "recorded_utc": now,
        },
        {
            "dataset_id": "sen2fire",
            "name": "Sen2Fire",
            "source_url": "https://zenodo.org/records/10881058",
            "status": "metadata_and_code_downloaded_archive_deferred_bandwidth",
            "downloaded_files": f_s2,
            "downloaded_bytes": b_s2,
            "full_archive_gb": 6.35,
            "measured_speed_kbps": 32.9,
            "native_format": "NPZ inside zip (512x512x13)",
            "spatial_resolution": "Sentinel-2 10-20m / S5P aerosol",
            "geographic_coverage": "New South Wales, Australia (4 scenes)",
            "temporal_coverage": "2019-2020 [VERIFY]",
            "target_type": "active_fire_mask",
            "license": "CC BY 4.0",
            "events_or_records": 2466,
            "recorded_utc": now,
        },
        {
            "dataset_id": "floga",
            "name": "FLOGA v2 (GeoTIFFs)",
            "source_url": "https://huggingface.co/datasets/orion-ai-lab/FLOGA-GeoTIFFs",
            "status": "metadata_downloaded_archive_exceeds_disk_1.23TB",
            "downloaded_files": f_fl,
            "downloaded_bytes": b_fl,
            "full_archive_gb": 1226.08,
            "measured_speed_kbps": None,
            "native_format": "GeoTIFF tar shards (v2) / HDF5 (v1)",
            "spatial_resolution": "Sentinel-2 10-20m + MODIS 500m",
            "geographic_coverage": "Greece (326 events)",
            "temporal_coverage": "2017-2021",
            "target_type": "burned_area_mask",
            "license": "CC BY 4.0 (HF v2); MIT (code repo); [VERIFY v1 Dropbox data]",
            "events_or_records": 326,
            "recorded_utc": now,
        },
        {
            "dataset_id": "mtbs",
            "name": "MTBS",
            "source_url": "https://burnseverity.cr.usgs.gov/direct-download?product=MTBS",
            "status": "direct_portal_ok_rest_migrated_403_to_iipp",
            "downloaded_files": f_mt,
            "downloaded_bytes": b_mt,
            "full_archive_gb": None,
            "measured_speed_kbps": None,
            "native_format": "GeoTIFF / Shapefile",
            "spatial_resolution": "30m Landsat",
            "geographic_coverage": "United States",
            "temporal_coverage": "1984-present",
            "target_type": "burn_severity_class",
            "license": "Public Domain (US Government) [VERIFY]",
            "events_or_records": 0,
            "recorded_utc": now,
        },
        {
            "dataset_id": "fpa_fod",
            "name": "FPA-FOD 7th Ed. (Bounded Subset)",
            "source_url": "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer",
            "status": "downloaded_preprocessed_trained" if p5_metrics else ("downloaded" if fpa_n > 0 else "download_in_progress"),
            "downloaded_files": f_fp,
            "downloaded_bytes": b_fp,
            "full_archive_gb": None,
            "measured_speed_kbps": None,
            "native_format": "ArcGIS REST JSONL -> Parquet + XLSX summary",
            "spatial_resolution": "Point occurrence (lat/lon)",
            "geographic_coverage": "United States",
            "temporal_coverage": "2022-2024 bounded subset (full service 1992-2024)",
            "target_type": "fire_occurrence_record / final_fire_size",
            "license": "Public Domain (US Government / USFS) [VERIFY]",
            "events_or_records": fpa_n,
            "recorded_utc": now,
        },
        {
            "dataset_id": "noaa_gefs",
            "name": "NOAA GEFS v12 (AWS PDS)",
            "source_url": "https://noaa-gefs-pds.s3.amazonaws.com/",
            "status": "partially_downloaded_grib2_decoder_missing",
            "downloaded_files": f_ge,
            "downloaded_bytes": b_ge,
            "full_archive_gb": None,
            "measured_speed_kbps": None,
            "native_format": "GRIB2 + .idx byte-range slices",
            "spatial_resolution": "0.5 degree global grid",
            "geographic_coverage": "Global (2024-01-15 00z f006 TMP/RH/U/V)",
            "temporal_coverage": "2024-01-15 00z f006 (subset)",
            "target_type": "weather_forecast_error (needs cfgrib/eccodes)",
            "license": "Public Domain (NOAA / US Government)",
            "events_or_records": 1,
            "recorded_utc": now,
        },
        {
            "dataset_id": "noaa_isd",
            "name": "NOAA ISD Global Hourly (AWS S3)",
            "source_url": "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/",
            "status": "partially_downloaded_parquet_ready",
            "downloaded_files": f_is,
            "downloaded_bytes": b_is,
            "full_archive_gb": None,
            "measured_speed_kbps": 38.2,
            "native_format": "CSV -> Parquet",
            "spatial_resolution": "Station point (Redding Municipal, CA 72592024257)",
            "geographic_coverage": "Redding, CA (USA)",
            "temporal_coverage": "2024-01-01 to 2024-02-15",
            "target_type": "weather_observation",
            "license": "Public Domain (NOAA / US Government)",
            "events_or_records": isd_n,
            "recorded_utc": now,
        },
        {
            "dataset_id": "landfire",
            "name": "LANDFIRE",
            "source_url": "https://www.landfire.gov/data",
            "status": "endpoint_reachable_not_downloaded_bandwidth",
            "downloaded_files": f_lf,
            "downloaded_bytes": b_lf,
            "full_archive_gb": None,
            "measured_speed_kbps": None,
            "native_format": "GeoTIFF",
            "spatial_resolution": "30m",
            "geographic_coverage": "United States only",
            "temporal_coverage": "Periodic releases",
            "target_type": "fuel_terrain_covariate",
            "license": "Public Domain (US Government) [VERIFY]",
            "events_or_records": 0,
            "recorded_utc": now,
        },
        {
            "dataset_id": "flame_dfire",
            "name": "FLAME / D-Fire (Auxiliary Visual)",
            "source_url": "https://gaia-solutions-on-demand.github.io/DFireDataset/",
            "status": "cataloged_not_downloaded_auxiliary",
            "downloaded_files": 0,
            "downloaded_bytes": 0,
            "full_archive_gb": None,
            "measured_speed_kbps": None,
            "native_format": "Images / YOLO bboxes / UAV video",
            "spatial_resolution": "Camera/UAV native",
            "geographic_coverage": "Prescribed pile burns (FLAME) / web & camera (D-Fire)",
            "temporal_coverage": "Various",
            "target_type": "fire_smoke_bbox (auxiliary, do NOT mix with satellite)",
            "license": "Check per-subset licenses [VERIFY]",
            "events_or_records": 0,
            "recorded_utc": now,
        },
    ]

    inv_df = pd.DataFrame(inv_rows)
    csv_path = MANIFEST_DIR / "public_dataset_catalog.csv"
    inv_df.to_csv(csv_path, index=False)

    lic_df = inv_df[["dataset_id", "name", "source_url", "license", "target_type", "geographic_coverage"]].copy()
    lic_df["citation_note"] = [
        "Sykas et al., Fire 2024, 7(11), 374, doi:10.3390/fire7110374",
        "Zenodo record 10881058 [VERIFY exact author citation]",
        "Sdraka et al., IEEE JSTARS 2024, doi:10.1109/JSTARS.2024.3381737",
        "USGS/USFS MTBS [VERIFY]",
        "USFS FPA-FOD 7th Edition [VERIFY Short et al.]",
        "NOAA GEFS v12 AWS Public Dataset",
        "NOAA NCEI ISD Global Hourly AWS Public Dataset",
        "USGS/USFS LANDFIRE [VERIFY]",
        "FLAME doi:10.21227/j0b6-en70; D-Fire Gaia Solutions [VERIFY subset licenses]",
    ]

    qual_df = pd.DataFrame([
        {"dataset_id": "eo4wildfires", "split_disjoint_verified": True, "duplicates": 0, "notes": "20,307 train / 5,077 val / 6,346 test = 31,730 unique .nc files; 0 overlap."},
        {"dataset_id": "sen2fire", "split_disjoint_verified": "scene-based (pending zip)", "duplicates": "pending zip", "notes": "Official 4-scene study-area split; 6.35 GB zip deferred due to 33 KB/s link."},
        {"dataset_id": "floga", "split_disjoint_verified": "requires event-level rebuild", "duplicates": "N/A", "notes": "v2 HF archive is 1.23 TB (exceeds 109.9 GB free laptop disk); label=2 must be masked out."},
        {"dataset_id": "fpa_fod", "split_disjoint_verified": True, "duplicates": "deduped by fod_id", "notes": f"{fpa_n:,} records in Parquet; strict forward-in-time split (2022/2023/2024)."},
        {"dataset_id": "noaa_isd", "split_disjoint_verified": "single station partial", "duplicates": "truncated EOF row dropped", "notes": f"{isd_n:,} hourly rows (Redding CA, 2024-01-01..2024-02-15)."},
        {"dataset_id": "noaa_gefs", "split_disjoint_verified": "single cycle slice", "duplicates": 0, "notes": "2 byte-range GRIB2 slices (968 KB total); cfgrib/eccodes missing for decoding."},
    ])

    event_df = pd.DataFrame([
        {"dataset_id": "eo4wildfires", "train": 20307, "val": 5077, "test": 6346, "total": 31730, "scope": "manifest verified (tar deferred)"},
        {"dataset_id": "sen2fire", "train": 1458, "val": 504, "test": 504, "total": 2466, "scope": "published count (zip deferred)"},
        {"dataset_id": "floga", "train": None, "val": None, "test": None, "total": 326, "scope": "published event count (1.23 TB)"},
        {"dataset_id": "fpa_fod", "train": p5_metrics["n_train"] if p5_metrics else None, "val": p5_metrics["n_tune"] if p5_metrics else None, "test": p5_metrics["n_test"] if p5_metrics else None, "total": fpa_n, "scope": "downloaded & preprocessed"},
        {"dataset_id": "noaa_isd", "train": None, "val": None, "test": None, "total": isd_n, "scope": "hourly rows downloaded (partial 2024)"},
    ])

    run_rows = []
    metric_rows = []
    if p5_metrics:
        run_rows.append({
            "experiment_id": p5_metrics["experiment_id"],
            "dataset_id": "fpa_fod",
            "status": "completed",
            "device": "cpu",
            "n_train": p5_metrics["n_train"],
            "n_val": p5_metrics["n_tune"],
            "n_test": p5_metrics["n_test"],
            "seed": p5_metrics["seed"],
        })
        for model_key, task_name in (
            ("lightgbm_reg", "log1p_fire_size_acres"),
            ("xgboost_reg", "log1p_fire_size_acres"),
            ("lightgbm_cls", "is_large_fire_300ac"),
            ("xgboost_cls", "is_large_fire_300ac"),
        ):
            m = p5_metrics[model_key]
            metric_rows.append({"experiment_id": "P5_fpa_fod", "model": model_key, "task": task_name, **m})
    else:
        run_rows.append({"experiment_id": "P5_fpa_fod", "dataset_id": "fpa_fod", "status": "pending", "device": "cpu"})

    for exp_id, ds_id, reason in (
        ("P1_eo4wildfires", "eo4wildfires", "25.47 GB tar deferred (71 KB/s link)"),
        ("P2_sen2fire", "sen2fire", "6.35 GB zip deferred (33 KB/s link)"),
        ("P3_floga", "floga", "1.23 TB HF v2 exceeds 109.9 GB free disk"),
        ("P4_mtbs", "mtbs", "ArcGIS REST returned 403 migrated to IIPP"),
        ("P6_n3_gefs_isd", "noaa_gefs+noaa_isd", "cfgrib/eccodes GRIB2 decoder unavailable offline"),
    ):
        run_rows.append({"experiment_id": exp_id, "dataset_id": ds_id, "status": f"blocked: {reason}", "device": "pending"})

    deploy_df = pd.DataFrame([
        {"component": "P5_lightgbm_reg", "checkpoint": "experiments/public_multimodal/p5_fpa_fod/lgb_reg_log1p_acres.txt", "format": "LightGBM text", "status": "ready" if p5_metrics else "pending"},
        {"component": "P5_xgboost_reg", "checkpoint": "experiments/public_multimodal/p5_fpa_fod/xgb_reg_log1p_acres.json", "format": "XGBoost JSON", "status": "ready" if p5_metrics else "pending"},
        {"component": "P5_lightgbm_cls", "checkpoint": "experiments/public_multimodal/p5_fpa_fod/lgb_cls_large300.txt", "format": "LightGBM text", "status": "ready" if p5_metrics else "pending"},
        {"component": "P5_xgboost_cls", "checkpoint": "experiments/public_multimodal/p5_fpa_fod/xgb_cls_large300.json", "format": "XGBoost JSON", "status": "ready" if p5_metrics else "pending"},
        {"component": "P1_eo4wildfires_unet", "checkpoint": "scripts/public_data/train_eo4wildfires_unet.py", "format": "PyTorch CUDA AMP script", "status": "script_ready_awaiting_archive"},
        {"component": "P2_sen2fire_unet", "checkpoint": "scripts/public_data/train_sen2fire_unet.py", "format": "PyTorch CUDA AMP script", "status": "script_ready_awaiting_archive"},
    ])

    xlsx_path = MANIFEST_DIR / "public_dataset_catalog.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        inv_df.to_excel(w, sheet_name="dataset_inventory", index=False)
        lic_df.to_excel(w, sheet_name="license_provenance", index=False)
        qual_df.to_excel(w, sheet_name="data_quality", index=False)
        event_df.to_excel(w, sheet_name="event_counts", index=False)
        event_df.to_excel(w, sheet_name="split_statistics", index=False)
        pd.DataFrame(run_rows).to_excel(w, sheet_name="training_runs", index=False)
        pd.DataFrame(metric_rows).to_excel(w, sheet_name="model_metrics", index=False)
        deploy_df.to_excel(w, sheet_name="deployment_status", index=False)

    print(f"Wrote {csv_path} and {xlsx_path} ({xlsx_path.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
