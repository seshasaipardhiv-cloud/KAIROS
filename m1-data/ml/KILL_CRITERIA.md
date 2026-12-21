# KILL_CRITERIA — `m1-data/ml` (Written BEFORE Training)

> **Rule:** Every ML model is evaluated strictly against a committed non-ML or smaller baseline on **scenario-disjoint** validation/test splits with seeds disjoint from training. Negative results are reported honestly and dropped models are marked `DROPPED` in `SURVIVAL_TABLE.md`.

## Model 1 — `FireMAE` (Spatiotemporal Masked Autoencoder)

- **Baseline:** Train-from-scratch lightweight CNN/MLP heads on identical labeled budget (`n_labeled`).
- **Metrics:**
  1. Masked reconstruction MSE (continuous channels) & BCE (fire state) vs zero/mean-patch baseline.
  2. Downstream probes (frozen & fine-tuned):
     - Burned-area forecast MAE (lower is better)
     - Arrival-time regression MAE (lower is better)
     - Regime classification accuracy (higher is better)
- **Minimum margin to KEEP:** Frozen **or** fine-tuned FireMAE probe beats train-from-scratch baseline by **>= 2% relative** on at least 2 of 3 downstream tasks at low labeled budget (`n_labeled <= 50%` of train split), AND beats mean-patch baseline on masked reconstruction MSE.
- **Compute budget:** CPU-only `T0` execution (`torch 2.14.1+cpu`, 16 cores); <= 5 min total per full benchmark run.
- **Stop rule:** Stop training early if validation loss stops improving for 5 consecutive eval epochs or exceeds wall-time cap; mark `DROPPED` if downstream margin fails across all low-label budgets.

## Model 2 — `DataDefectModel` (Corruption-Aware Detector & Inpainter)

- **Baseline:** Rule-based data audit (range/NaN/duplicate-row/flat-gradient checks) + bilinear/linear interpolation inpainter.
- **Metrics:**
  1. Per-defect precision, recall, F1 (in-distribution defect kinds + unseen defect kind).
  2. Inpainting MAE on masked raster/time-series gaps vs interpolation baseline.
- **Minimum margin to KEEP:** Detection macro-F1 **>= +0.05** over rule-based audit **OR** inpainting MAE **>= 5% lower** than bilinear interpolation on held-out corrupted scenarios.
- **Safety invariant (K3):** Never auto-deletes data — only flags defect probabilities, logs kinds, and modulates the `trust` map.
- **Compute budget:** CPU-only `T0`; <= 3 min wall time.
- **Stop rule:** Early stop on val loss plateau; mark `DROPPED` if neither detection F1 nor inpainting MAE clears margin.

## Model 3 — `RegimeEncoder` (Contrastive Weather-Window Encoder)

- **Baseline:** Standardized `k-means` on summary weather statistics (`mean/std/max` of wind, temp, RH, precip).
- **Metrics:**
  1. Cluster stability across random seeds / augmentations (Adjusted Rand Index, ARI).
  2. Linear-probe accuracy for wind / dryness regime labels.
  3. Downstream toy policy gain per regime vs unconditioned baseline.
- **Minimum margin to KEEP:** ARI **>= +0.05** over `k-means` **OR** linear-probe accuracy **>= +0.05** over `k-means` cluster-ID probe on disjoint test scenarios.
- **Compute budget:** CPU-only `T0`; <= 2 min wall time.
- **Stop rule:** Stop on plateau or time cap; mark `DROPPED` if inferior on both ARI and linear probe.

## Model 4 — `FireNP` (Attentive Conditional Neural Process for ROS Multiplier)

- **Baseline:** (a) Constant multiplier (`1.0`), (b) `GradientBoostingRegressor` (GBM) trained on context cell features.
- **Metrics:**
  1. ROS multiplier RMSE / MAE vs number of context points `K in {4, 8, 16, 32}`.
  2. Calibration of predicted `sigma` (empirical 90% interval coverage vs nominal 0.90).
  3. Robustness under injected forecast bias (`x0.6` and `x1.5`).
- **Minimum margin to KEEP:** Beats constant multiplier by **>= 10% MAE** AND matches or beats GBM residual at low context (`K <= 16`) with 90% interval coverage within `[0.75, 0.98]`, with zero gradient steps at test time.
- **Compute budget:** CPU-only `T0`; <= 3 min wall time.
- **Stop rule:** Stop on val NLL plateau; mark `DROPPED` if worse than both constant and GBM across context sizes and bias shifts.
