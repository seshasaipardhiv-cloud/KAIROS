# BLACKOUT Training Report

Generated UTC: `2026-12-21T09:21:17.014394+00:00` | Device: **`cpu`** (`torch 2.14.1+cpu`, `lightgbm 4.7.0`, `xgboost 3.2.0`) | Seed: `42` | Elapsed: `301.79s`.
Note: Physical RTX 5050 Laptop GPU exists in hardware, but training stayed strictly on CPU per instruction (no CUDA toolchain download). All neural models are compact CPU-trained multi-head CNNs.

## Trained Models
- **Burnability Model (LightGBM, 4,096 unique terrain cells, 5-fold spatial-block CV):** OOF ROC-AUC `1.0`, Brier `0.0`, No-landcover ablation ROC-AUC `0.48085` (`burnable == (land_cover != 'rock')` alignment = `1.0`).
- **Model 1 — Fire Transition Hazard (`historical_transitions.csv`, 12,000 rows, 5-fold GroupKFold by `scenario_id`):** Selected `logistic_baseline` | OOF PR-AUC `0.57607`, ROC-AUC `0.83219`, Brier `0.11645`, Log-Loss `0.37092`, ECE-10 `0.00713`.
  - Per-scenario (120 groups) ROC-AUC: mean `0.8335` ± `0.04887` (min `0.7125`, max `0.92776`); Brier mean `0.11655` (max `0.17537`).
- **Physics-SMC Calibration (strictly CAL01 `[18, 30, 42]`):** `burnout_steps=5`, `hazard_scale=1.0`, `obs_nudge_gain=0.0`, thermal likelihood `mu_unb=0.2025`, `mu_burn=0.7642`, `mu_burned=0.2949`, `sigma=0.223`.
- **Model 2 — State Estimator CNN (`burning_now`, `affected_now`):** `58,178` parameters, GroupNorm + dilated residual blocks + AdamW + CosineAnnealingLR.
- **Model 3 — 30/60m Spread Forecaster CNN (`new_affected_3`, `new_affected_6`):** `59,474` parameters.
- **Hybrid Blend Weights (selected STRICTLY on CAL01 Val Cutoff 54):** `{"burning_now_smc_lgb_cnn": [0.8, 0.2, 0.0], "affected_now_smc_lgb_cnn": [0.4, 0.6, 0.0], "new_30m_smc_lgb_cnn": [0.7, 0.3, 0.0], "new_60m_smc_lgb_cnn": [0.7, 0.2, 0.1]}`.

## Rolling-Origin Temporal CV (CAL01)

| Split | Burn LGB PR-AUC | Burn SMC PR-AUC | Aff LGB PR-AUC | Aff SMC PR-AUC | +30m LGB PR-AUC | +60m LGB PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `train_18_eval_30` | 0.55073 | 0.54118 | 0.90095 | 0.95213 | 0.28471 | 0.584 |
| `train_18-30_eval_42` | 0.52761 | 0.53165 | 0.96845 | 0.95798 | 0.34356 | 0.4739 |
| `train_18-30-42_eval_54` | 0.37396 | 0.41883 | 0.98327 | 0.97273 | 0.19721 | 0.35209 |
| `train_18-30-42-54_eval_66` | 0.4202 | 0.33741 | 0.98948 | 0.9747 | 0.24043 | 0.47525 |

## Saved Artifact Checksums & Chronological Run Disclosure
- **Run 1 (`task-1628`, superseded):** Excluded `logistic_baseline` from Model 1 candidate selection and used `obs_nudge_gain=0.45`, which ignited false-alarm thermal spikes (`t=18` SMC `affected=0.325` vs truth `0.042`, train composite Brier `0.59246`). Inspecting Run 1 `t=66` and `t=18..66` diagnostics motivated the Run 2 bug fix.
- **Run 2 (`task-1645`, current locked artifacts):** Made `logistic_baseline` eligible (selected, `ROC-AUC=0.83219`), set `obs_nudge_gain=0.0` (Bayesian particle likelihood reweighting only), expanded `burnout_steps in (5,7,9)` and `hazard_scale in (1.0,1.25,1.5,1.8)` strictly on `[18,30,42]` (train composite Brier dropped to `0.11647`, selecting `burnout_steps=5, hazard_scale=1.0`). Because Run 1's `t=66` metrics informed this revision, `CAL01` `t=66` is reclassified as a **development diagnostic checkpoint**, not an untouched blind test.
- See `experiments/blackout/models/SHA256SUMS.txt` and `artifact_manifest.json` (6 verified model checkpoints).
- Zero `BLIND01`/`BLIND02` rows were used in training, hyperparameter selection, calibration, or threshold selection.
- Note: JSON key name `locked_test_66` inside `metrics/blackout_training_metrics.json` is retained as a historical schema identifier; its scientific role is **development diagnostic / temporal-holdout validation** as documented above.
