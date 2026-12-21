# Model Card — P5 FPA-FOD v2 (`P5_fpa_fod_v2`)

- **Task**: Retrospective final-fire-size prediction using discovery-time information ONLY (`log1p_fire_size_acres` and `is_large_fire_300ac`). **NOT** a fine-grid wildfire spread forecast.
- **Data**: USDA Forest Service FPA-FOD 7th Edition (`US Government Public Domain`), unbiased stratified offset sampling across 21 years (1992–2024), `33,600` records across `52` states/territories.
- **Fixes vs P5_pilot_v1**: Pilot v1 sampled the first 1,500 rows/year without shuffling (90% Jan–Feb DOY<=61!). v2 spans 1992–2024 with evenly-spaced offset strata (DOY median=160.0, q10=52.0, q90=300.0).
- **Temporal holdout (`1992–2017` train / `2018–2020` val / `2021–2024` test)**:
  - Train median baseline: log1p MAE=`0.74954`, R²=`-0.01124`
  - Geo/seasonal baseline: log1p MAE=`0.87185`, R²=`-0.03278`
  - LightGBM (ens): log1p MAE=`0.78573` (95% block CI `[0.68195, 0.89628]`), R²=`0.11205`, Spearman=`0.44792`, Large-fire PR-AUC=`0.05218` (prev=`0.01391`)
  - XGBoost (ens): log1p MAE=`0.784` (95% block CI `[0.6739, 0.90495]`), R²=`0.11374`, Spearman=`0.42931`, Large-fire PR-AUC=`0.0558`
- **Geographic holdout (Mountain_West + Southwest unseen)**:
  - Geo/seasonal mean baseline: log1p MAE=`1.11507`, R²=`-0.04843`
  - LightGBM (ens): log1p MAE=`0.8434`, R²=`0.03203`, PR-AUC=`0.03189`
- **Limitations**: No discovery-time weather, fuels, terrain, or suppression resource inputs are included yet. Back-transformed original-acres RMSE is dominated by rare megafires (heavy tail). Cause fields are excluded because they are often determined post-investigation.
