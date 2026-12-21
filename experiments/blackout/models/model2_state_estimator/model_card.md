# Model Card — Model 2 Blackout State Estimator

- Artifacts: `lgb_models.pkl` + `cnn_multihead.pt` (combined with Model-1 SMC posterior via val-54 blend weights).
- CNN Params: `58,178` (CPU trained).
- Targets: `burning_now`, `affected_now` (CAL01 ONLY).
- Temporal-holdout Dev-Diagnostic `t=66` Hybrid (consistent; note: `t=66` inspected across Run 1→Run 2 bug fix, NOT an untouched blind test): burning PR-AUC `0.37291`, ROC-AUC `0.87951`, Brier `0.07225`; affected PR-AUC `0.98614`, ROC-AUC `0.96761`, Brier `0.06186`.
- 4-fold Spatial-Block CV Hybrid (all 5 CAL01 cutoffs grouped per 16×16 block): burning Brier `0.04548`, affected Brier `0.0336`.
