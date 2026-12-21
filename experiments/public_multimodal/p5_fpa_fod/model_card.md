# Model Card: P5 — FPA-FOD Discovery-Time Fire Outcome Models

- **Dataset:** USDA Forest Service FPA-FOD 7th Edition (`EDW_FireOccurrenceCurrentEdition_01`), bounded subset `4,500` unique records (`1,500`/year across `2022`, `2023`, `2024`; `0` duplicates).
- **Provenance:** `observed` (Public Domain US Government `[VERIFY]`).
- **Task semantics:** `final_fire_size` (`log1p_fire_size_acres` regression) and `is_large_fire_300ac` (`>= 300 acres`, NWCG Class E+ binary classification). **NOT** a fine-grid fire-spread forecast model.
- **Split strategy:** Strict forward-in-time by `fire_year` (`2022` train = `1,500`, `2023` tune = `1,500`, `2024` held-out test = `1,500`; test prevalence = `4.47%`).
- **Permitted inputs (discovery-time only):** `discovery_doy`, `doy_sin`, `doy_cos`, `discovery_hour`, `discovery_hour_missing`, `latitude`, `longitude`, `state`, `owner_descr`, `nwcg_reporting_agency`, `source_system_type`.
- **Forbidden leakage columns excluded:** `fire_size`, `fire_size_class`, `cont_date`, `cont_doy`, `cont_time`, `mtbs_id`, `nwcg_general_cause` (finalized post-investigation).
- **Held-out test results (seed `42`):**
  - Constant train-mean baseline: `MAE=1.66296`, `RMSE=1.97215`, `R²=-0.06121`.
  - LightGBM Regressor (`lgb_reg_log1p_acres.txt`): `MAE=1.34508`, `RMSE=1.69267`, `R²=+0.21826` (`-19.1%` MAE vs baseline).
  - XGBoost Regressor (`xgb_reg_log1p_acres.json`): `MAE=1.40447`, `RMSE=1.74638`, `R²=+0.16785`.
  - Constant prevalence baseline: `PR-AUC=0.04467`, `Brier=0.04331`.
  - LightGBM Classifier (`lgb_cls_large300.txt`): `PR-AUC=0.29074` (`6.5×` baseline), `ROC-AUC=0.83239`, `F1@val_th(0.20)=0.27338`, `Brier=0.03763`.
  - XGBoost Classifier (`xgb_cls_large300.json`): `PR-AUC=0.30639` (`6.9×` baseline), `ROC-AUC=0.81577`, `Brier=0.03698`.
- **Limitations:**
  - Bounded first `1,500` records per year returned by ArcGIS REST (not random stratified sample of all `87k–97k` fires/year).
  - Lacks matched LANDFIRE fuel and pre-ignition weather covariates; adding those on a larger sample is recommended when bandwidth allows.
  - Must not be used to claim operational containment-decision safety or fine-grid spread accuracy.
