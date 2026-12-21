# KAIROS — Phase 3 Public Multimodal Training Master Report

**Branch:** `kairos/rigor-gap-gates` (off `origin/kairos/integration` @ `4ef4128`) — **no commits, pushes, merges, or PR changes performed.**
**Reserved external holdout:** `data/external_user_dataset/` remains untouched.
**Hardware used:** CPU (`Intel Core 7 240H`, `torch 2.14.1+cpu`). Physical `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,151 MiB`) remains available; CUDA wheel download (`2.86 GB`) was deferred because of host bandwidth (`~30–140 KB/s`).

## 1. Executive Summary Across All Phase 3 Tracks

| Track | Experiment ID | Data Acquired (Real Public) | Split / Protocol | Best Result vs Baseline | Verdict |
|---|---|---|---|---|---|
| **P2 — Sen2Fire** | `P2_sen2fire_v1` | **56 genuine `512×512×13` patches** via HTTP 206 Range + ZIP64 CD (CRC32-verified, `0.0%` nodata) | Official study areas (`scene1+2` / `scene3` / `scene4`) | **`s2_plus_aerosol` (13ch) PR-AUC=`0.1826` (5.48× prev), ROC=`0.562`, Prec=`0.877`, FPR=`0.00046`** vs `rgb` `0.0236` & prev `0.0333` | **`PARTIAL PILOT — PROMISING`** |
| **P1 — EO4Wildfires** | `P1_eo4wildfires_v1` | **20 complete `.nc` event cubes** streamed from `12.58 MB` prefix (`h5py`, zero extra deps) | Official event-disjoint (`15` / `3` / `2`) | **`s1_only` F1=`0.708`, IoU=`0.548`, PR-AUC=`0.679`, ROC=`0.703`** (fusion overfits at `n=15`) | **`PARTIAL — TINY PREFIX PILOT`** |
| **P5 — FPA-FOD v2** | `P5_fpa_fod_v2` | **33,600 unbiased records**, 21 yrs (`1992–2024`), 52 states (`DOY q50=160`; fixed v1's Jan–Feb bias!) | Temporal `1992–2017` → `2021–2024` + Geo holdout MW+SW | **XGB `log1p_R²=+0.114`, PR-AUC=`0.0558` (4.0× prev), ROC=`0.752`**; LGB `ROC=0.775`; Geo shift collapses XGB (`R²=-0.188`) | **`DIAGNOSTIC BASELINE`** |
| **P6 — Weather v2 (N3)** | `P6_n3_weather_v2` | **24 US stations**, **41,515 fixed-lead pairs** (`day1/2/3`, months `[1,7,9,10]`, Open-Meteo `CC BY 4.0` + NOAA ISD PD) | 24-fold **LOSO** + temporal (`Jan+Jul` → `Sep+Oct`) | **`rh_pct` LOSO GP RMSE `10.27%` vs raw `12.77%` (-19.5%, non-overlapping CI)**; `wind` GP `cov90=0.899, KS=0.016`; lag-1 `0.43–0.83` | **`VALIDATED DETERMINISTIC PILOT`** |
| **P6 — GEFS v12 GRIB2** | `gefs_ens_verify` | **5 real ensemble members** (`gec00`, `gep01–04`, `2024-01-15T00Z f006`) | Decoded w/ **`eccodes 2.50.1`** in `.venv-kairos-train/` | Real spread verified (e.g. Redding `2t=5.18±0.72°C`, `wind=2.03±0.20 m/s`) | **`DECODE VERIFIED (1 DATE)`** |
| **P7 — Optional (D-Fire/FLAME)** | — | Metadata checked only (D-Fire on OneDrive/Kaggle, unclear archive license) | Not downloaded | Preserved bandwidth for P2/P5/P6 | **`DEFERRED / OPTIONAL`** |

## 2. Key Scientific Bugs Caught & Fixed (Honesty Audit)

1. **`P5_pilot_v1` severe seasonal ordering bias:** First 1,500 rows/year from ArcGIS had `DOY q50=45, q90=61` (90% Jan–Feb!). Fixed with 16 evenly-spaced `resultOffset` strata × 21 years (`DOY q10=52, q50=160, q90=300`).
2. **`Sen2Fire` separate `aerosol` key:** Official `Sen2Fire_Dataset.py` stores Sentinel-5P aerosol as a separate `(512, 512)` key in `.npz` rather than inside `image (12, 512, 512)`. Fixed in `train_sen2fire_v1.py`.
3. **`EO4Wildfires` `burned_mask` NaN semantics:** Official `eo4wildfires.py` treats `NaN` in `burned_mask` as `0.0` (unburned background). An initial run masking out non-finite `burned_mask` pixels dropped all negatives and gave a bogus `F1=1.0000`. Caught immediately, fixed, and re-trained.
4. **Open-Meteo licensing & fixed lead:** Corrected `P6_v1` note — Open-Meteo requires **`CC BY 4.0`** attribution (not wholly public domain), and `P6_v2` switched to **Previous Runs API** for true fixed lead times (`day1/2/3`).
5. **No conflation of label types:** MODIS active-fire (`Sen2Fire`), EFFIS static burn scar (`EO4Wildfires`), retrospective final fire size (`FPA-FOD`), and weather forecast error (`P6`) are kept strictly separate — **none** claims to validate dynamic fine-grid fire-spread forecasting.

## 3. Preserved Historical Artifacts

- `experiments/public_multimodal/p5_fpa_fod/` (`P5_pilot_v1` untouched)
- `experiments/public_multimodal/p6_n3_weather/` (`P6_v1` untouched)
- `rigor/`, `docs/rigor/`, and all historical M1/M2/M3/M4 checkpoints & reports untouched.
- `data/public/manifests/public_dataset_catalog.{csv,xlsx}` updated (all 8 sheets).

## 4. Detailed Reports

- [P2_SEN2FIRE_TRAINING_REPORT.md](P2_SEN2FIRE_TRAINING_REPORT.md)
- [P1_EO4WILDFIRES_MULTIMODAL_REPORT.md](P1_EO4WILDFIRES_MULTIMODAL_REPORT.md)
- [P5_EXPANDED_EVALUATION.md](P5_EXPANDED_EVALUATION.md)
- [P6_WEATHER_V2_REPORT.md](P6_WEATHER_V2_REPORT.md)
