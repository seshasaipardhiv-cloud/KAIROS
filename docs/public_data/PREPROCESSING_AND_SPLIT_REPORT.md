# Preprocessing & Split Verification Report (`docs/public_data/PREPROCESSING_AND_SPLIT_REPORT.md`)

> **Date:** 2026-12-20
> **Principle:** Zero random patch/pixel splitting across events; strict temporal/event/study-area separation; zero outcome leakage.

| Dataset | Split Strategy Verified | Partition Counts | Duplicates | Leakage Controls Applied |
| --- | --- | --- | :---: | --- |
| **`eo4wildfires`** *(manifest verified)* | Official `files_{train,val,test}.csv.gz` event-disjoint NetCDF lists | `20,307` train / `5,077` val / `6,346` test (`31,730` unique) | **`0`** (`0` overlaps `train∩val`, `train∩test`, `val∩test`) | Verified directly from downloaded gzipped manifests. |
| **`sen2fire`** *(official split lists verified)* | Official scene-based study-area separation (`Baseline_code.zip`) | `1,458` train (`scene1/2`) / `504` val (`scene3`) / `504` test (`scene4`) = `2,466` | Pending zip download | `train_sen2fire_unet.py` masks invalid/nodata pixels separately from background; never mixes active-fire and burned-area labels. |
| **`fpa_fod`** *(downloaded & preprocessed)* | **Strict forward-in-time by `fire_year`** | `1,500` train (`2022`) / `1,500` tune (`2023`) / `1,500` test (`2024`) = `4,500` | **`0`** (deduped on `fod_id`) | Excluded `fire_size`, `fire_size_class`, `cont_*`, `mtbs_id`, and `nwcg_general_cause` (finalized post-investigation). Categorical vocabularies fit on `train` only. |
| **`noaa_isd` + GFS archived** *(downloaded & paired)* | **Strict temporal split** (`±30 min` nearest-neighbor pairing, `1.1–2.4 km` distance) | `2,196` train (`<2024-01-25`) / `288` val (`01-25..02-02`) / `276` test (`>=2024-02-03`) (`2,876` total paired rows) | Truncated final byte-range line cleanly dropped in-memory (raw file unmodified) | Bias correction, residual std, temporal autocorr, and LightGBM residual model all fit on `train` only. Note: test slice covers `1` station (`redding`). |
| **`floga`** *(metadata only)* | Must rebuild splits at wildfire-event level (`326` events) | Not yet downloaded (`1.23 TB` HF v2) | N/A | Documented label `2` (other fires in same year) must be masked out. |

## Wind Convention Alignment

Both `noaa_isd` observations and Open-Meteo `gfs_seamless` forecasts convert meteorological wind-from direction to `CONTRACT_v0.1` `wind_to_deg = (wind_from_deg + 180) mod 360`.

## External User Dataset Isolation

`data/external_user_dataset/` remains completely empty and untouched (`README_RESERVED.md`).
