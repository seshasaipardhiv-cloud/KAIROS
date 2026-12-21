# Public Dataset Acquisition Report (`docs/public_data/PUBLIC_DATASET_ACQUISITION_REPORT.md`)

> **Date:** 2026-12-20
> **Branch:** `kairos/rigor-gap-gates` (no commit, push, or merge performed)
> **Free disk:** `109.87 GiB` (`C:\`)
> **Measured live bandwidth constraint:** HuggingFace `42–71 KB/s`, Zenodo `33 KB/s`, AWS S3 ISD `38 KB/s`, PyTorch `cu128` index `98–141 KB/s`.

## Acquisition Status Summary

| Dataset ID | Official Source | Status | Downloaded Assets (Local) | Full Archive Size | Blocker / Next Action |
| --- | --- | --- | --- | --- | --- |
| **`fpa_fod`** | USFS ArcGIS REST `EDW_FireOccurrenceCurrentEdition_01` | **Downloaded, preprocessed & trained (P5)** | `4,500` unique records (`2022–2024`, `1,500`/yr): raw JSONL `3.14 MB`, Parquet `337 KB`, XLSX `9.5 KB` | ~2.66M total US records | Use larger `--max-per-year` on broadband. |
| **`noaa_isd`** | AWS PDS `noaa-global-hourly-pds.s3.amazonaws.com` | **Partially downloaded, preprocessed & paired (P6)** | `4` real US wildfire-region stations (`Redding CA` `1.17 MB`, `Boise ID`/`Flagstaff AZ`/`Missoula MT` `700 KB` each) → `2,876` hourly paired rows (`gfs_isd_paired_2024.parquet`, `83 KB`) | Full-year CSVs ~5–8 MB/station | Extend byte ranges past Jan 24–28 for Boise/Flagstaff/Missoula + add peak wildfire season (Jun–Oct). |
| **`noaa_gefs` + Open-Meteo `gfs_seamless`** | AWS PDS `noaa-gefs-pds.s3.amazonaws.com` + `historical-forecast-api.open-meteo.com` | **Partially downloaded & paired (P6)** | `2` raw GEFS GRIB2 byte-range slices (`968 KB`: `TMP/RH 2m`, `U/V 10m` for `2024-01-15 00z f006`) + `3` `.idx` files + `4` archived GFS forecast JSONs (`1,080` hourly rows each, `~154 KB`) | Full 21-member multi-day GRIB2 archive | Install `cfgrib`/`eccodes` to decode raw GEFS GRIB2 ensemble spread and lead times. |
| **`eo4wildfires`** | HuggingFace `AUA-Informatics-Lab/eo4wildfires` (`CC BY-SA 4.0`) | **Metadata downloaded; archive deferred (bandwidth)** | `README.md`, `eo4wildfires.py`, `files_{train,val,test}.csv.gz` (`107 KB`) | `25.47 GB` (`eo4wildfires.tar.gz`) | ~`97+ hours` at measured `42–71 KB/s`; download on broadband then run `scripts/public_data/train_eo4wildfires_unet.py`. |
| **`sen2fire`** | Zenodo `10881058` (`CC BY 4.0`) | **Metadata & official split lists downloaded; zip deferred (bandwidth)** | `zenodo_record_10881058.json`, `Baseline_code.zip` (`16.4 KB`, extracted `train/val/test.txt`: `1,458 / 504 / 504`) | `6.35 GB` (`Sen2Fire.zip`) | ~`53+ hours` at measured `33 KB/s`; run `scripts/public_data/download_sen2fire.py` then `train_sen2fire_unet.py`. |
| **`floga`** | GitHub `Orion-AI-Lab/FLOGA` + HF `orion-ai-lab/FLOGA-GeoTIFFs` (`CC BY 4.0`) | **Metadata downloaded; archive exceeds local disk** | `README.md`, `LICENSE` (`6.8 KB`) | **`1,226.08 GB`** (`71` files) | Exceeds `109.87 GiB` free laptop disk; requires selective event subsetting or cloud storage. |
| **`mtbs`** | `burnseverity.cr.usgs.gov` / USFS | **Access blocked on legacy REST endpoint** | `mtbs_mapserver.json` (`403`: migrated to `imagery.geoplatform.gov/iipp/rest/services`) | N/A | Use IIPP or direct portal download (`burnseverity.cr.usgs.gov/direct-download?product=MTBS`). |
| **`landfire`** | `landfire.gov/data` | **Endpoint reachable (`HTTP 200`); not downloaded** | None | Region-dependent GeoTIFFs | Download regional US tiles for MTBS/FPA-FOD overlap on broadband. |
| **`flame` / `dfire`** | `doi:10.21227/j0b6-en70` / `DFireDataset` | **Cataloged; not downloaded (auxiliary)** | None | Multi-GB | Auxiliary UAV/camera detection only; never merge with satellite masks. |

## Catalog Artifacts Generated

- CSV: [public_dataset_catalog.csv](../../data/public/manifests/public_dataset_catalog.csv)
- 8-sheet Excel workbook: [public_dataset_catalog.xlsx](../../data/public/manifests/public_dataset_catalog.xlsx) (`dataset_inventory`, `license_provenance`, `data_quality`, `event_counts`, `split_statistics`, `training_runs`, `model_metrics`, `deployment_status`)
- FPA-FOD Excel summary: [fpa_fod_summary.xlsx](../../data/public/reports/fpa_fod_summary.xlsx)
