# P5 — Expanded FPA-FOD Retrospective Final-Fire-Size Evaluation (`P5_fpa_fod_v2`)

> **Task Definition (Strictly Scoped):** *Retrospective final-fire-size prediction using discovery-time metadata ONLY.* This is **NOT** a fine-grid wildfire spread forecast, and must not be represented as operational fire-behavior prediction.

## 1. Bias Audit of `P5_pilot_v1` (Preserved Untouched)

The earlier 4,500-record pilot (`experiments/public_multimodal/p5_fpa_fod/`) queried the first 1,500 rows per year (2022–2024) from the USFS ArcGIS REST MapServer without `orderByFields` or offset stratification. Auditing `data/public/processed/tabular/fpa_fod.parquet` revealed a **severe seasonal/agency ordering bias**:

- **`discovery_doy` quantiles in `P5_pilot_v1`:** `min=1, q10=12, q25=28, q50=45, q75=55, q90=61, max=360`
- **90% of records fell in January–February (`DOY ≤ 61`)**, heavily concentrated in winter/early-spring grass and prescribed-burn regimes (OK=975, CA=710, TX=637).
- Consequently, `P5_pilot_v1`'s `large_rate_test = 4.47%` and `LGB R² = 0.218 / PR-AUC = 0.291` **overstated** national year-round predictability.

`P5_pilot_v1` is preserved unchanged at `experiments/public_multimodal/p5_fpa_fod/`.

## 2. Unbiased Expanded Dataset (`P5_fpa_fod_v2`)

- **Source:** Official USDA Forest Service FPA-FOD Seventh Edition ArcGIS REST MapServer (`https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer`, layers `1992`–`2024`).
- **License:** US Government Public Domain (USDA Forest Service).
- **Sampling fix (`scripts/public_data/download_fpa_fod_v2.py`):** 21 years spanning **1992–2024** (`1992, 1994, 1996, 1998, 2000, 2002, 2004, 2006, 2008, 2010, 2012, 2014, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024`), **16 evenly-spaced `resultOffset` strata × 100 rows** per year (`1,600` rows/year, zero failed blocks).
- **Final counts:** **`33,600` unique valid records**, **`52` states/territories**, **`0` duplicates**.
- **Verified unbiased `discovery_doy` quantiles:** `min=1, q10=52, q25=88, q50=160, q75=232, q90=300, max=366`.
- **Splits:** Strict temporal holdout:
  - Train (`1992–2017`): `22,400`
  - Validation/Tune (`2018–2020`): `4,800`
  - Test (`2021–2024`): `6,400` (`large_rate = 1.391%`, `n_pos = 89`)
  - Latest-year `2024` subset: `1,600` (`large_rate = 1.938%`, `n_pos = 31`)
- **Processed Parquet:** `data/public/processed/tabular/fpa_fod_v2.parquet` (raw JSONL under `data/public/raw/fpa_fod_v2/`).

## 3. Feature-Availability Audit

| Status | Features | Rationale |
|---|---|---|
| **Included (discovery-time only)** | `discovery_doy`, `doy_sin`, `doy_cos`, `discovery_hour`, `discovery_hour_missing`, `latitude`, `longitude`, `state`, `region`, `owner_descr`, `nwcg_reporting_agency`, `source_system_type` | Available at initial ignition report / dispatch. |
| **Excluded (leakage / post-event / IDs)** | `fire_size`, `fire_size_class`, `cont_date`, `cont_doy`, `cont_time`, `mtbs_id` | Final outcome or post-containment attributes (`mtbs_id` assigned only to large fires ≥1,000 ac). |
| **Excluded (post-investigation)** | `nwcg_cause_classification`, `nwcg_general_cause`, `nwcg_cause_age_category` | Often finalized post-investigation; excluded for strict discovery-time purity. |
| **Excluded (memorization / extrapolation)** | `objectid`, `fod_id`, `fpa_id`, `source_event_id`, `county`, `fips_code`, `fire_year` | Unique/high-cardinality IDs or temporal index. |

## 4. Temporal Holdout Results (`1992–2017` → `2021–2024`, `n_test = 6,400`)

### 4.1 Regression (`log1p_fire_size_acres` and original acres scale)

| Model | `log1p MAE` (95% block CI) | `log1p RMSE` | `log1p R²` | `log1p MedAE` | Spearman | `acres MAE` | `acres RMSE` | `acres R²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train mean | `0.93994` | `1.30710` | `-0.02845` | `0.86487` | `0.000` | `105.67` | `3842.89` | `-0.00072` |
| Train median | `0.74954` | `1.29611` | `-0.01124` | `0.59784` | `0.000` | `105.21` | `3842.91` | `-0.00074` |
| Geo/seasonal mean | `0.87185` | `1.30985` | `-0.03278` | `0.65970` | `0.0615` | `105.56` | `3842.90` | `-0.00073` |
| Geo/seasonal median | **`0.72547`** | `1.35567` | `-0.10630` | **`0.31015`** | `0.2210` | **`105.20`** | `3842.93` | `-0.00075` |
| LightGBM (3-seed ens) | `0.78573` `[0.682, 0.896]` | `1.21454` | `0.11205` | `0.55807` | **`0.4479`** | `105.39` | `3842.84` | `-0.00070` |
| XGBoost (3-seed ens) | `0.78400` `[0.674, 0.905]` | **`1.21338`** | **`0.11374`** | `0.53374` | `0.4293` | `105.30` | **`3842.77`** | **`-0.00066`** |

**Key finding:** Because fire sizes are heavily right-skewed, L2-trained GBDTs beat all baselines on `log1p RMSE`, `log1p R²`, and Spearman (`0.43–0.45`), while **train/geo-seasonal medians beat L2 GBDTs on L1 `log1p MAE`**. On the **original acres scale**, `RMSE ≈ 3,843 ac` and `R² ≈ -0.0007` across every model — confirming that discovery-time metadata alone cannot predict megafire size without weather, fuel, terrain, and suppression inputs.

### 4.2 Large-Fire Classification (`is_large_fire_300ac`, prevalence `1.391%`, `n_pos = 89`, val-only threshold)

| Model | PR-AUC (95% block CI) | ROC-AUC | Brier | ECE-10 | Val th | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train prevalence | `0.01391` | `0.50000` | `0.01371` | `0.00127` | `0.50` | `0.000` | `0.000` | `0.000` |
| Geo/seasonal rate | `0.02722` | `0.67519` | `0.01381` | `0.00002` | `0.06` | `0.167` | `0.034` | `0.056` |
| LightGBM (3-seed ens) | `0.05218` `[0.030, 0.108]` | **`0.77508`** | `0.01351` | `0.00401` | `0.11` | `0.111` | `0.045` | **`0.064`** |
| XGBoost (3-seed ens) | **`0.05580`** `[0.027, 0.129]` | `0.75215` | **`0.01350`** | `0.00408` | `0.12` | `0.100` | `0.011` | `0.020` |

Both GBDTs achieve **3.75–4.01× prevalence lift** in PR-AUC and `ROC-AUC = 0.752–0.775` on strict forward-in-time evaluation.

### 4.3 Latest-Year `2024` Diagnostic (`n = 1,600`, `n_pos = 31`, `prev = 1.938%`)

- LightGBM: `log1p_MAE=0.799, log1p_R²=0.066, Spearman=0.437, acres_RMSE=7403.65, PR-AUC=0.0620, ROC-AUC=0.815`
- XGBoost: `log1p_MAE=0.760, log1p_R²=0.080, Spearman=0.361, acres_RMSE=7403.64, PR-AUC=0.0698, ROC-AUC=0.780`
- Geo/seasonal mean: `log1p_MAE=0.839, log1p_R²=-0.024, Spearman=-0.149`

## 5. Geographic Holdout (`Mountain_West + Southwest` Completely Unseen, `n_test = 5,705`)

| Model | `log1p MAE` | `log1p RMSE` | `log1p R²` | Spearman | `PR-AUC` (`prev=0.0263`) | `ROC-AUC` |
|---|---:|---:|---:|---:|---:|---:|
| Geo/seasonal mean | `1.11507` | `1.53186` | `-0.04843` | `0.000` | — | — |
| LightGBM (3-seed ens) | **`0.84340`** | **`1.47190`** | **`0.03203`** | **`0.2699`** | **`0.03189`** | **`0.5842`** |
| XGBoost (3-seed ens) | `1.17677` | `1.63087` | `-0.18835` | `-0.0465` | `0.03166` | `0.5804` |

Strong **regional distribution shift**: without regional fire-weather/fuel descriptors, out-of-region transfer degrades sharply (XGBoost collapses to negative `R²`).

## 6. Artifacts & Reproduction

- Artifacts: `experiments/public_multimodal/p5_fpa_fod_v2/{metrics.json,MODEL_CARD.md,p5_v2_diagnostics.png,test_predictions.parquet,lgb_*.txt,xgb_*.json}`
- Reproduction:
  ```powershell
  python scripts/public_data/download_fpa_fod_v2.py --n-blocks 16 --block-size 100 --workers 4
  python scripts/public_data/train_fpa_fod_v2.py --seeds 42,101,202
  ```
