# Phase 6 — Consolidated Scientific Model Comparison

This matrix unites Phase 5.2 frozen real-event baselines, Phase 6 calibrated/transfer models, and Phase 6 Track B particle-filter ablations without overwriting any historical result.

## 1. Real Historical European Events (`74` ERA5-Aligned Pairs)

| Region / Cohort | Model | Calibration Scope | Soft IoU | Med Area Rel Err | `cov90` | Mean Width (ha) | Winkler-90 (ha) | Verdict / Recommendation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| PT `eval` (`n=24`) | `B0` Persistence | None | 0.0465 | — | — | — | — | Weak baseline on fast PT fires |
| PT `eval` (`n=24`) | `T1` M2 (ERA5) | Frozen | **0.2177** | — | — | — | — | Strongest uncalibrated PT IoU |
| PT `eval` (`n=24`) | `T2b` Rothermel (`k=1.00`) | Frozen | 0.1997 | `+222.4%` | 0.125\* | 770.93 | 9,610.13 | Severe overshoot |
| PT `eval` (`n=24`) | `T2b` Rothermel (`k=0.40, σ=0.35`) | Train/cal only | **0.2103** | **`+41.4%`** | 0.500\* | **568.26** | **1,202.47** | Best raw ensemble (ΔIoU CI crosses 0) |
| PT `eval` (`n=24`) | `T2b` + Sym Conformal (`trcal=26`) | Exact `25/26` | 0.2103 | `+41.4%` | **1.000** | 25,251.85 | 25,251.85 | Finite-sample valid, too wide |
| PT `eval` (`n=24`) | `T2b` + Bias-Ctr Conformal (`trcal=26`) | Exact `25/26` | 0.2103 | `+41.4%` | **1.000** | 16,652.15 | 16,652.15 | Tighter exact valid, still wide |
| PT `eval` (`n=24`) | `T2b` + Empirical Plug-In (`trcal=26`) | **Not exact** | 0.2103 | `+41.4%` | 0.917 | 912.68 | 951.50 | Diagnostic only (no guarantee) |
| NWE (`n=24`) | **`B0` Persistence** | None | **0.5004** | — | — | — | — | **Best overall on NW Europe** |
| NWE (`n=24`) | `T1` M2 (persisted wx) | Frozen | 0.4576 | — | — | — | — | Best physics overall |
| NWE (`n=24`) | `T1` M2 (ERA5 wx) | Frozen | 0.4550 | — | — | — | — | Beats `B0` when `growth > 1.5×` (`0.317 vs 0.300`) |
| NWE (`n=24`) | `T2b` Rothermel (`k=1.00`) | Frozen | 0.2807 | `+100.6%` | 0.750 | 1,957.94 | 3,946.45 | Overshoot on cool/moist events |
| NWE (`n=24`) | `T2b` PT-ROS-Cal (`k=0.40`) | **Zero-shot** | 0.4012 | **`-13.9%`** | 0.583 | 477.24 | **1,267.53** | `+42.9%` IoU vs frozen; still `< B0` |
| NWE (`n=24`) | `T3` ConvLSTM | Zero-shot | 0.1329 | — | — | — | — | Poor transfer |
| NWE (`n=24`) | `T4` Hybrid | Zero-shot | 0.2341 | — | — | — | — | Poor transfer |

*\*vs in-grid rasterized observed `a1_in_grid_ha` (`PT eval`).*

## 2. Cross-Region Area-Growth Regression (`log(a1/a0)`)

| Direction / Model | Few-Shot `k` | Baseline (`Persist=0`) MAE | Model MAE | Model `R²` | Status |
| --- | :---: | ---: | ---: | ---: | --- |
| PT Forward (`std_ridge_a10`) | 0 | 1.8437 | **0.9461** | **`+0.4405`** | Strongest in-region baseline |
| PT → NWE (`raw_ridge_a5` / `std_a10`) | 0 | **0.8886** | 0.9578 / 1.5268 | `-0.77` / `-2.49` | **FAIL (zero-shot)** |
| NWE → PT (`shrunken_a50` / `std_a10`) | 0 | 1.8437 (`1.3921` med) | 1.3758 / 1.9489 | `-0.53` / `-1.20` | **FAIL (`R² < 0`)** |
| PT → NWE (`fewshot_k5_diag`) | 5 (diag) | 0.7333 | 0.7160 | `-0.7002` | Diagnostic only (`n_test=19`) |
| NWE → PT (`fewshot_k5_diag`) | 5 (diag) | 1.8325 | 1.0231 | `+0.0994` | Diagnostic only (`n_test=19`) |

## 3. Synthetic Data Assimilation (`Track B PF`, Python Mirror, `96` runs/arm)

| Arm | Active IoU | Brier | Arr MAE (min) | Missed Frac | `ESS_min/M` | Low ESS `<0.1` | Diversity | Role |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| `no_assimilation` | 0.7883 | 0.0069 | 7.9293 | 0.0772 | 1.0000 | 0/96 | 1.0000 | Open-loop floor |
| `PF_baseline_M16` | **0.8424** | **0.0047** | 7.3920 | 0.0481 | 0.3880 | 2/96 | 0.7424 | Baseline filter |
| `PF_tempered_rejuv_M64` (`p≥0.50`) | 0.8395 | 0.0048 | **7.1253** | **0.0314** | **0.6529** | **0/96** | **0.9466** | Recommended Rust port |
| `PF_softarr_rejuv_M64` (`p≥0.30`) | 0.8395 | 0.0048 | **4.8125** | **0.0072** | 0.6529 | 0/96 | 0.9466 | Soft-arrival sensitivity |

## 4. What Phase 6 Explicitly Does NOT Claim

- Does **not** claim operational `100 m / 10 min` real-time dispatch readiness.
- Does **not** claim GPU training or inference execution.
- Does **not** claim `B0` was beaten on Northwest Europe overall.
- Does **not** claim zero-shot cross-region transfer succeeds.
- Does **not** claim Western Ghats or tropical biome validation.
- Does **not** claim archived operational weather forecast skill (only retrospective ERA5).
