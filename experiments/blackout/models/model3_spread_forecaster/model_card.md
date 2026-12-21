# Model Card — Model 3 30/60-min Spread Forecaster

- Artifacts: `lgb_models.pkl` + `cnn_multihead.pt` (combined with Model-1 SMC forward rollout + KAIROS M2 Rothermel reference features).
- CNN Params: `59,474` (CPU trained).
- Targets: `new_affected_3` (+30m), `new_affected_6` (+60m) (CAL01 ONLY).
- Temporal-holdout Dev-Diagnostic `t=66` Hybrid (consistent; note: `t=66` inspected across Run 1→Run 2 bug fix, NOT an untouched blind test): +30m PR-AUC `0.26673`, ROC-AUC `0.88185`, Brier `0.0488`; +60m PR-AUC `0.49014`, ROC-AUC `0.91048`, Brier `0.06579`.
- 4-fold Spatial-Block CV Hybrid (all 5 CAL01 cutoffs grouped per 16×16 block): +30m Brier `0.03436`, +60m Brier `0.05249`.
