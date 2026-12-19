# SURVIVAL TABLE — `m1-data/ml` (Finalized with Promoted `FireMAE v2`)

> **Honest Kill-Rule Report:** Every model is graded strictly against `KILL_CRITERIA.md` on disjoint synthetic splits (`simulated-trained`). Tag `m1-ml2-v1.0` preserved at `714771e`.

| Model | Version | Verdict | Evidence |
| --- | :---: | :---: | --- |
| `FireMAE` | `1.0.0` | **DROPPED** | Historical v1 preserved untouched: recon MSE `0.2093` vs train-mean `0.1991`; downstream wins `0/3` at `n_labeled=32`. |
| `FireMAE v2` | `2.0.0` | **KEPT** | True asymmetric visible-only MAE + train-only norm: 6-phys MSE `0.02312 ± 0.00038` (training-seed std, 48 shared test scenarios) vs TrainMean `0.23177` vs VisibleMean `0.03105` vs Orig `0.20832`; downstream wins `2/3` @ `n=32`, `3/3` @ `n=128`. |
| `DataDefectModel` | `1.0.0` | **PARTIAL** | Raster-only clf macro-F1 `0.681` vs raster rule `0.643` (`clean` F1=`0.000`; oracle diag=`0.810`); inpaint `0.1261` vs bilinear `0.1390`; `res_mismatch` `1.000`; unseen@3.0 `1.000`. |
| `RegimeEncoder` | `1.0.0` | **PARTIAL** | Seed ARI `0.227` vs km `0.737`; true ARI `0.272` vs km `0.610`; aug ARI `0.934` vs km `0.470`; probe `0.975` vs raw-LR `0.975`; shift `0.650` vs raw-LR `0.825`. |
| `FireNP` | `1.0.0` | **KEPT** | K=16 (200 tasks, 5 seeds): MAE `0.164` vs const `0.293` vs Ridge `0.215` vs GBM `0.169`; group-conformal task-simultaneous cov90=`0.895 [0.8448, 0.9303]` (width `1.004`); GBM/Ridge win at K=32 & `x0.6` shift. |
