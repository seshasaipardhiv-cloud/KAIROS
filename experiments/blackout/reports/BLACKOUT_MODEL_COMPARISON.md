# BLACKOUT Model Comparison (Dev-Diagnostic & Cross-Validation Metrics)

> [!IMPORTANT]
> **Checkpoint-66 Evaluation Role Disclosure:** `CAL01` checkpoint `t=66` is classified as a **development diagnostic / temporal-holdout validation checkpoint**, **NOT** an untouched locked test. During engineering iteration, Run 1 (`task-1628`) metrics at `t=66` and `t=18..66` SMC area fractions were inspected and revealed a bug where `obs_nudge_gain=0.45` ignited noisy false-alarm thermal packets (`affected=0.325` vs `truth=0.042` at `t=18`) and where `logistic_baseline` had been excluded from Model 1 selection despite outperforming MLP/GBDT on 5-fold GroupKFold. Those findings motivated Run 2 (`task-1645`: `obs_nudge_gain=0.0`, expanded `burnout_steps`/`hazard_scale` grid, `logistic_baseline` eligible). Furthermore, all `CAL01` temporal/spatial splits come from a **single labelled scenario** and do not establish generalization to unseen wildfire scenarios.

## Model 1 — Fire Transition Hazard (5-Fold GroupKFold by `scenario_id`, 12,000 rows)

| Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |
|---|---:|---:|---:|---:|---:|---:|
| `logistic_baseline` | 0.57607 | 0.83219 | 0.11645 | 0.37092 | 0.00713 | 0.56066 |
| `lightgbm_raw` | 0.55919 | 0.82313 | 0.11905 | 0.37977 | 0.01182 | 0.54695 |
| `lightgbm_platt` | 0.55816 | 0.8224 | 0.11902 | 0.37951 | 0.00648 | 0.5503 |
| `lightgbm_isotonic` | 0.54303 | 0.82041 | 0.11984 | 0.3901 | 0.00902 | 0.54398 |
| `xgboost_raw` | 0.57027 | 0.82753 | 0.11751 | 0.37494 | 0.00851 | 0.55181 |
| `xgboost_platt` | 0.56899 | 0.82662 | 0.11764 | 0.37548 | 0.00554 | 0.54826 |
| `mlp_pytorch` | 0.5736 | 0.83005 | 0.11686 | 0.3726 | 0.00754 | 0.55858 |

## Models 2 & 3 — Temporal-Holdout Development Diagnostic (CAL01 Cutoff `t=66`, trained on `[18,30,42]`, blend weights fit on `54`)

| Target | Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |
|---|---|---:|---:|---:|---:|---:|---:|
| `burning_now` | `pure_physics` | 0.22672 | 0.77342 | 0.08446 | 0.38718 | 0.05048 | 0.16897 |
| `burning_now` | `smc_posterior` | 0.33741 | 0.8502 | 0.07512 | 0.32733 | 0.03369 | 0.40994 |
| `burning_now` | `lightgbm` | 0.41383 | 0.89246 | 0.07102 | 0.23359 | 0.03627 | 0.40114 |
| `burning_now` | `cnn_multihead` | 0.3794 | 0.88528 | 0.21072 | 0.66831 | 0.26347 | 0.35564 |
| `burning_now` | `hybrid_raw` | 0.37286 | 0.87941 | 0.07225 | 0.25047 | 0.02978 | 0.40362 |
| `burning_now` | `hybrid_consistent` | 0.37291 | 0.87951 | 0.07225 | 0.25046 | 0.02979 | 0.40362 |
| `affected_now` | `pure_physics` | 0.96298 | 0.93758 | 0.08616 | 0.34769 | 0.06889 | 0.92362 |
| `affected_now` | `smc_posterior` | 0.9747 | 0.95381 | 0.06921 | 0.36361 | 0.03947 | 0.93916 |
| `affected_now` | `lightgbm` | 0.98582 | 0.96717 | 0.06719 | 0.21649 | 0.03008 | 0.93542 |
| `affected_now` | `cnn_multihead` | 0.86473 | 0.74164 | 0.20058 | 0.69854 | 0.16533 | 0.82781 |
| `affected_now` | `hybrid_raw` | 0.98694 | 0.96989 | 0.05881 | 0.19299 | 0.0189 | 0.94132 |
| `affected_now` | `hybrid_consistent` | 0.98614 | 0.96761 | 0.06186 | 0.20064 | 0.01306 | 0.93755 |
| `new_affected_3` | `m2_rothermel_ref` | 0.14289 | 0.66063 | 0.05651 | 0.51357 | 0.04677 | 0.18519 |
| `new_affected_3` | `pure_physics` | 0.16469 | 0.7884 | 0.05356 | 0.28401 | 0.03321 | 0.03891 |
| `new_affected_3` | `smc_forward` | 0.24144 | 0.85565 | 0.04936 | 0.22023 | 0.0252 | 0.21159 |
| `new_affected_3` | `lightgbm` | 0.2858 | 0.88365 | 0.0493 | 0.18457 | 0.02961 | 0.21605 |
| `new_affected_3` | `cnn_multihead` | 0.18881 | 0.834 | 0.07022 | 0.23238 | 0.05977 | 0.29612 |
| `new_affected_3` | `hybrid_raw` | 0.26728 | 0.88129 | 0.04878 | 0.18181 | 0.02234 | 0.22099 |
| `new_affected_3` | `hybrid_consistent` | 0.26673 | 0.88185 | 0.0488 | 0.18207 | 0.02281 | 0.21607 |
| `new_affected_6` | `m2_rothermel_ref` | 0.286 | 0.67344 | 0.08437 | 0.81662 | 0.06892 | 0.31596 |
| `new_affected_6` | `pure_physics` | 0.32089 | 0.83601 | 0.08093 | 0.35931 | 0.05714 | 0.18797 |
| `new_affected_6` | `smc_forward` | 0.4549 | 0.89065 | 0.0675 | 0.2738 | 0.03178 | 0.48313 |
| `new_affected_6` | `lightgbm` | 0.45156 | 0.88409 | 0.07345 | 0.25512 | 0.04943 | 0.31338 |
| `new_affected_6` | `cnn_multihead` | 0.36267 | 0.87086 | 0.09029 | 0.30077 | 0.06853 | 0.46127 |
| `new_affected_6` | `hybrid_raw` | 0.48838 | 0.90615 | 0.06563 | 0.21425 | 0.02485 | 0.48011 |
| `new_affected_6` | `hybrid_consistent` | 0.49014 | 0.91048 | 0.06579 | 0.21366 | 0.02763 | 0.46797 |

## Models 2 & 3 — 4-Fold Contiguous Spatial-Block CV (All 5 timestamps grouped per 16×16 block)

| Target | Model | PR-AUC | ROC-AUC | Brier | Log-Loss | ECE-10 | F1@thr |
|---|---|---:|---:|---:|---:|---:|---:|
| `burning_now` | `pure_physics` | 0.28548 | 0.87074 | 0.05682 | 0.21073 | 0.0239 | 0.3097 |
| `burning_now` | `smc_posterior` | 0.44764 | 0.92166 | 0.04743 | 0.17447 | 0.01277 | 0.48076 |
| `burning_now` | `lightgbm` | 0.51438 | 0.94491 | 0.0436 | 0.13928 | 0.00641 | 0.53622 |
| `burning_now` | `cnn_multihead` | 0.4649 | 0.92863 | 0.07276 | 0.22511 | 0.08485 | 0.48099 |
| `burning_now` | `hybrid` | 0.48322 | 0.93848 | 0.04548 | 0.14683 | 0.00759 | 0.50265 |
| `affected_now` | `pure_physics` | 0.95741 | 0.98252 | 0.05599 | 0.19319 | 0.04952 | 0.89348 |
| `affected_now` | `smc_posterior` | 0.96741 | 0.98471 | 0.04182 | 0.17228 | 0.00905 | 0.91726 |
| `affected_now` | `lightgbm` | 0.98182 | 0.99103 | 0.03279 | 0.11261 | 0.00387 | 0.93514 |
| `affected_now` | `cnn_multihead` | 0.95531 | 0.97972 | 0.05081 | 0.17401 | 0.02083 | 0.90611 |
| `affected_now` | `hybrid` | 0.98077 | 0.99064 | 0.0336 | 0.1152 | 0.00698 | 0.93473 |
| `new_affected_3` | `m2_rothermel_ref` | 0.16527 | 0.71942 | 0.04249 | 0.33166 | 0.03335 | 0.26383 |
| `new_affected_3` | `smc_forward` | 0.28709 | 0.89853 | 0.03503 | 0.14115 | 0.00772 | 0.31475 |
| `new_affected_3` | `lightgbm` | 0.27327 | 0.91167 | 0.03564 | 0.12373 | 0.01147 | 0.29576 |
| `new_affected_3` | `cnn_multihead` | 0.25354 | 0.87996 | 0.06162 | 0.19445 | 0.07712 | 0.3149 |
| `new_affected_3` | `hybrid` | 0.30496 | 0.91701 | 0.03436 | 0.11964 | 0.00458 | 0.30798 |
| `new_affected_6` | `m2_rothermel_ref` | 0.25672 | 0.71043 | 0.07337 | 0.60711 | 0.0567 | 0.38151 |
| `new_affected_6` | `smc_forward` | 0.45976 | 0.91249 | 0.05517 | 0.20036 | 0.01501 | 0.51308 |
| `new_affected_6` | `lightgbm` | 0.47482 | 0.91738 | 0.05439 | 0.17803 | 0.01651 | 0.49795 |
| `new_affected_6` | `cnn_multihead` | 0.40239 | 0.88305 | 0.09008 | 0.28474 | 0.09595 | 0.44146 |
| `new_affected_6` | `hybrid` | 0.50393 | 0.92773 | 0.05249 | 0.16902 | 0.0106 | 0.52702 |

## Spatial-Block Border-Eroded Interior Audit (`pad=2` cells, `66.0%` of grid)

| Target / Model | PR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|
| `burning_now_lgb` | 0.47585 | 0.94256 | 0.04334 |
| `burning_now_cnn` | 0.435 | 0.92449 | 0.07375 |
| `affected_now_lgb` | 0.98217 | 0.99163 | 0.03094 |
| `affected_now_cnn` | 0.95316 | 0.98016 | 0.04867 |
| `new_30m_lgb` | 0.2848 | 0.91313 | 0.03545 |
| `new_30m_cnn` | 0.24796 | 0.87419 | 0.06328 |
| `new_60m_lgb` | 0.47575 | 0.91757 | 0.05531 |
| `new_60m_cnn` | 0.39309 | 0.87643 | 0.09428 |

Note: Raw unclipped vs logically consistent (`hybrid_raw` vs `hybrid_consistent`) metrics are reported side-by-side above so consistency enforcement never hides calibration quality.
