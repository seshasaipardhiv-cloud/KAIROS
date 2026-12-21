# Multimodal Benchmark Report (`docs/public_data/MULTIMODAL_BENCHMARK_REPORT.md`)

> **Date:** 2026-12-20
> **Note:** Only experiments that actually downloaded real data, ran training, and evaluated on held-out splits report metrics below. Blocked experiments are honestly listed as blocked — **zero fabricated metrics**.

## Completed Real-Data Experiments

### 1. Experiment P5 — FPA-FOD Tabular Discovery-Time Fire Outcomes (`CPU`, `4,500` real US records)
- **Split:** Strict forward-in-time (`2022` train `n=1,500`, `2023` tune `n=1,500`, `2024` test `n=1,500`).
- **Artifacts:** `experiments/public_multimodal/p5_fpa_fod/` (`lgb_reg_log1p_acres.txt`, `xgb_reg_log1p_acres.json`, `lgb_cls_large300.txt`, `xgb_cls_large300.json`, `metrics.json`, `stability_3seeds.json`, `test_predictions.parquet`, `feature_importance.png`, `model_card.md`).
- **Data SHA-256:** `117f47fc0511144eedc3970fabce8e4ec23accd6e2338d90c2c8b98697685ba8`.

| Task | Model | Test MAE | Test RMSE | Test R² | Test PR-AUC | Test ROC-AUC | Test Brier | Train Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `log1p_fire_size_acres` | Train-mean baseline | `1.66296` | `1.97215` | `-0.06121` | — | — | — | — |
| `log1p_fire_size_acres` | **LightGBM** (`seed=42`) | **`1.34508`** | **`1.69267`** | **`+0.21826`** | — | — | — | `0.033s` |
| `log1p_fire_size_acres` | XGBoost (`seed=42`) | `1.40447` | `1.74638` | `+0.16785` | — | — | — | `1.468s` |
| `is_large_fire_300ac` (`4.47%` pos) | Train-prevalence baseline | — | — | — | `0.04467` | — | `0.04331` | — |
| `is_large_fire_300ac` (`4.47%` pos) | **LightGBM** (`seed=42`, `th=0.20`) | — | — | — | `0.29074` | **`0.83239`** | `0.03763` | `0.062s` |
| `is_large_fire_300ac` (`4.47%` pos) | **XGBoost** (`seed=42`) | — | — | — | **`0.30639`** | `0.81577` | **`0.03698`** | `0.068s` |

- **3-seed stability check (`LightGBM`, seeds `42, 101, 202`):** `reg_mae = 1.34905 ± 0.00535`, `reg_r2 = 0.21678`, `cls_pr_auc = 0.29063`.

### 2. Experiment P6 / N3 — Paired Real Weather Forecast-Error Pilot (`CPU`, `2,876` hourly pairs)
- **Data:** `4` real US NOAA ISD stations vs Open-Meteo archived operational GFS (`gfs_seamless`). Held-out test (`>= 2024-02-03`): `n_test = 276` (`redding`, CA).
- **Artifacts:** `experiments/public_multimodal/p6_n3_weather/` (`metrics.json`, `rmse_comparison.png`, `model_card.md`).
- **Data SHA-256:** `6d17b6b9e6157c2cad6964c9ac74d93080952f7deece2ec745886c42503e22b2`.

| Variable | Raw GFS RMSE (bias) | Bias-Corrected RMSE | LightGBM Residual RMSE | Train Lag-1 Autocorr | Narrow Unif PPC `cov90` | Train-Sigma Gauss PPC `cov90` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `temp_c` | `1.4398` (`+1.0072`) | `1.0299` (`+0.0470`) | **`0.9138`** (`+0.0213`) | **`0.6977`** | `0.5543` | `0.9167` |
| `rh_pct` | `9.2093` (`-6.7690`) | `6.5067` (`-1.8287`) | **`6.2740`** (`-2.4115`) | **`0.7846`** | `0.6775` | `0.9819` |
| `wind_speed_ms` | `1.3553` (`+0.0734`) | `1.3554` (`+0.0759`) | `1.3427` (`+0.1294`) | **`0.4707`** | `0.6558` | `0.9094` |

## Blocked / Deferred Satellite & Vision Experiments (Scripts Ready, NOT Trained)

| Experiment | Dataset | Status | Reason | Ready Script |
| --- | --- | --- | --- | --- |
| **P1** | `eo4wildfires` | Deferred (bandwidth) | `25.47 GB` archive at `42–71 KB/s` (~`97+ hrs`). Manifest verified (`31,730` disjoint events). | `scripts/public_data/train_eo4wildfires_unet.py` |
| **P2** | `sen2fire` | Deferred (bandwidth) | `6.35 GB` zip at `33 KB/s` (~`53+ hrs`). Official `1,458 / 504 / 504` split lists downloaded. | `scripts/public_data/train_sen2fire_unet.py` |
| **P3** | `floga` | Blocked (disk) | HF v2 archive is `1.23 TB`, exceeding `109.87 GiB` free laptop disk. | Not created yet |
| **P4** | `mtbs` | Blocked (endpoint) | Legacy ArcGIS REST returned `403` migrated to IIPP. | Not created yet |

## Exact Reproduction Commands

```powershell
# P5: FPA-FOD tabular download + training + 3-seed stability
python scripts/public_data/download_fpa_fod.py --years 2022 2023 2024 --max-per-year 1500
python scripts/public_data/train_fpa_fod.py --parquet data/public/processed/tabular/fpa_fod.parquet --out-dir experiments/public_multimodal/p5_fpa_fod

# P6: N3 real paired weather pilot (using downloaded ISD + GFS files)
python scripts/public_data/train_weather_n3_pilot.py

# Catalog rebuild (CSV + 8-sheet XLSX)
python scripts/public_data/build_dataset_catalog.py
```

---

## Phase 3 Benchmark Additions (Preserving Phase 2 Pilot Results Above)

- **P2 Sen2Fire (`P2_sen2fire_v1`, real active-fire segmentation, `scene4` test, `256×256` CPU, 56 patches):**
  - Constant prevalence: `PR-AUC=0.03329`, `ROC=0.500`, `Brier=0.03219`
  - `rgb` (3ch): `PR-AUC=0.02363`, `ROC=0.369`, `F1=0.000`, `FPR=0.0014`
  - `s2_12ch` (12ch): `PR-AUC=0.15216`, `ROC=0.517`, `F1=0.201`, `IoU=0.112`, `FPR=0.0269`
  - `s2_plus_aerosol` (13ch): `PR-AUC=0.18255`, `ROC=0.562`, `Precision=0.877`, `F1=0.171`, `FPR=0.00046`
- **P1 EO4Wildfires (`P1_eo4wildfires_v1`, real burned-area mask, `n=2` test events, `64×64` CPU, 20 streamed `.nc` cubes):**
  - `s2_only`: `F1=0.697, IoU=0.534, PR-AUC=0.548, ROC=0.477`
  - `s1_only`: `F1=0.708, IoU=0.548, PR-AUC=0.679, ROC=0.703`
  - `s1_s2`: `F1=0.504, IoU=0.337, PR-AUC=0.537, ROC=0.570`
  - `s1_s2_weather`: `F1=0.312, IoU=0.185, PR-AUC=0.434, ROC=0.287`
- **P5 FPA-FOD v2 (`P5_fpa_fod_v2`, unbiased 33,600 records 1992–2024, temporal `2021–2024` test):**
  - Train median `log1p_MAE=0.750`, geo/seasonal median `log1p_MAE=0.725`, LGB `log1p_MAE=0.786, R²=0.112, PR-AUC=0.0522, ROC=0.775`, XGB `log1p_MAE=0.784, R²=0.114, PR-AUC=0.0558, ROC=0.752`
- **P6 Weather v2 (`P6_n3_weather_v2`, 24 stations, 41,515 fixed-lead pairs, Open-Meteo **`CC BY 4.0`** + NOAA ISD PD):**
  - LOSO `day1`: `temp_c` raw `2.253` → GP **`2.236`**; `rh_pct` raw `12.766` → GP **`10.271`** (`-19.5%`); `wind_speed_ms` raw `1.860` → GP `1.824` (`cov90=0.899, KS=0.016`) / LGB **`1.795`**.
- **Catalog rebuild (Phase 3):** `python scripts/public_data/update_catalog_v2.py`

See [PUBLIC_MULTIMODAL_TRAINING_REPORT.md](PUBLIC_MULTIMODAL_TRAINING_REPORT.md) for the consolidated summary.
