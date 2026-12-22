# Phase 6 — Portugal Overprediction Recovery & Conformal Calibration (G2)

**Gate Verdict:** `PASS` (bias and proper-score interval error sharply reduced without touching locked `PT eval` during fitting)
**Evidence Class:** `REAL RECONSTRUCTED PROGRESSION` (`PT-FireSprd v2.0`) + `RETROSPECTIVE ERA5`
**Outputs:** `experiments/phase6/metrics/pt_eval_per_event_phase6.csv`, `experiments/phase6/metrics/phase6_results.json`

## 1. Root Cause of Phase 5.2 Overshoot

Frozen zero-retraining evaluation on `PT eval (2023–2024, n=24)` exhibited severe positive area bias:

- Median area relative error: **`+222.4%`** (`2.2243`)
- Median absolute log area error: **`1.4220`**
- Raw `Ens24` 90% coverage vs in-grid observed area `a1`: **`0.125`** (`21/24` events fell **below** `q05`, `0/24` above `q95`)
- Raw `Ens24` Winkler-90 interval score: **`9,610.13 ha`**

Physically, the uncalibrated Rothermel-matched kernel uses fuel/rate defaults tuned to synthetic grassland benchmarks, causing systematic rate-of-spread (ROS) overprediction relative to heterogeneous Mediterranean shrubland/forest fuels and suppression barriers present in reconstructed Portuguese large-fire intervals.

## 2. Leakage-Free Calibration Protocol

1. **Train-only ROS multiplier (`k_ros`):** Swept `k_ros ∈ {0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00}` strictly on **`PT train (n=16)`**. Selected **`k_ros = 0.40`**, which maximized train Soft IoU and minimized train median `|log error|`.
2. **Spread parameter (`ros_log_sigma`):** Fixed/uncalibrated prior **`0.35`** (NOT swept on `PT cal (n=10)` in `run_phase6_experiments.py`; disclosed as a fixed prior assumption).
3. **Conformal calibration:** Evaluated separately using `cal=10` (held-out calibration set, finite-sample rank `10/10`) and `trcal=26` (pools `PT train` where `k_ros` was fit — disclosed as NOT strict split-conformal). Note: large interval widths (`>10,000–261,598 ha`) must be read alongside `cov90 = 1.00`.
4. **Locked evaluation:** Evaluated **once** on **`PT eval (2023–2024, n=24)`**.

### Train-Only ROS Sweep (`PT train, n=16`)

| `k_ros` | Train Mean Soft IoU | Train Median Area Rel Err | Train Median `\|log err\|` |
| ---: | ---: | ---: | ---: |
| 0.20 | 0.2166 | -44.6% | 0.6585 |
| 0.30 | 0.2403 | -17.3% | 0.4601 |
| **0.40 ★** | **0.2416** | **+16.1%** | **0.4234** |
| 0.50 | 0.2349 | +46.9% | 0.5944 |
| 0.60 | 0.2300 | +69.8% | 0.7204 |
| 0.75 | 0.2189 | +110.0% | 0.9743 |
| 1.00 (frozen) | 0.2006 | +168.6% | 1.3566 |

## 3. Locked `PT eval (n=24)` Results: Frozen vs ROS-Calibrated

| Metric | Frozen `T2b` (`k=1.00`) | ROS-Calibrated `T2b` (`k=0.40, σ=0.35`) | Change |
| --- | ---: | ---: | --- |
| `B0` Persistence Soft IoU | 0.0465 | 0.0465 | — |
| Mean Soft IoU (95% CI) | 0.1997 `[0.1609, 0.2440]` | **0.2103 `[0.1618, 0.2554]`** | `+0.0106` (`CI95 [-0.0289, +0.0459]`, `12/24` wins) |
| Beats `B0` Persistence | 23/24 | 23/24 | 0 |
| Median Area Rel Err | `+222.4%` (`2.2243`) | **`+41.4%` (`0.4141`)** | **-81.4% error** |
| Median `\|log area err\|` | `1.4220` | **`0.7593`** | **-46.6%** |
| Mean Symmetric Boundary Err (m) | 703.5 | 716.9 | `+13.4 m` |
| Mean HD95 (m) | 1,743.0 | 1,816.8 | `+73.8 m` |
| Raw `Ens24 cov90` (vs in-grid `a1`) | 0.125 (`21` below / `0` above) | **0.500 (`11` below / `1` above)** | `+0.375` |
| Raw `Ens24` Mean Width (ha) | 770.93 | **568.26** | **-26.3% narrower** |
| Raw `Ens24` Winkler-90 (ha, ↓) | 9,610.13 | **1,202.47** | **-87.5%** |

**Honest Interpretation:** While area overshoot, log error, raw coverage, interval width, and Winkler-90 all improved substantially, the paired `Δ Soft IoU = +0.0106` bootstrap 95% confidence interval (`[-0.0289, +0.0459]`) **crosses zero**, and mean boundary errors (`sym_m`, `HD95`) increased marginally (`+13 m`, `+74 m`). This is a decisive bias-and-calibration recovery, not proof of large spatial-IoU gains on every fire shape.

## 4. Conformal & Interval Calibration Comparison (`PT eval, n=24`)

| Calibration Cohort & Method | Rank | Finite-Sample Valid | Log Offsets `[lo, hi]` | `cov90` | Below / Above | Mean Width (ha) | Median Width (ha) | Winkler-90 (ha) | Log Pinball |
| --- | :---: | :---: | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| Frozen `cal=10` · Symmetric | `10/10` | YES | `[-5.5491, +5.5491]` | 1.0000 | `0 / 0` | 261,597.95 | 134,456.51 | 261,597.95 | 0.2775 |
| Frozen `cal=10` · Bias-Centered | `10/10` | YES | `[-7.3665, +5.5491]` | 1.0000 | `0 / 0` | 261,601.26 | 134,458.21 | 261,601.26 | 0.3229 |
| Frozen `cal=10` · Empirical Plug-In* | `10/10` | NO | `[-2.1600, +2.8193]` | 0.8750 | `3 / 0` | 16,947.55 | 8,710.73 | 17,079.67 | 0.1354 |
| ROS-Cal `cal=10` · Symmetric | `10/10` | YES | `[-5.5491, +5.5491]` | 1.0000 | `0 / 0` | 108,998.37 | 68,746.46 | 108,998.37 | 0.2775 |
| ROS-Cal `cal=10` · Bias-Centered | `10/10` | YES | `[-5.6990, +5.5491]` | 1.0000 | `0 / 0` | 108,998.60 | 68,746.60 | 108,998.60 | 0.2812 |
| ROS-Cal `cal=10` · Empirical Plug-In* | `10/10` | NO | `[-1.1230, +3.3578]` | 0.7500 | `6 / 0` | 12,045.90 | 7,597.48 | 12,133.25 | 0.1358 |
| ROS-Cal `trcal=26` · Symmetric | `25/26` | YES | `[-4.0869, +4.0869]` | **1.0000** | `0 / 0` | 25,251.85 | 15,926.62 | 25,251.85 | 0.2043 |
| ROS-Cal `trcal=26` · Bias-Centered | `25/26` | YES | `[-4.0869, +3.6707]` | **1.0000** | `0 / 0` | 16,652.15 | 10,502.69 | 16,652.15 | 0.1939 |
| ROS-Cal `trcal=26` · Empirical Plug-In* | `25/26` | NO | `[-1.7823, +0.8416]` | 0.9167 | `0 / 2` | **912.68** | 575.63 | **951.50** | **0.0921** |

*\*Explicit caveat:* `empirical_asymmetric_plugin` uses separate empirical lower/upper tail quantiles without a joint Bonferroni or finite-sample rank adjustment. It is **not** a finite-sample exact conformal guarantee and must not be presented as one.

## 5. Key Operational Trade-Off

With small, heavy-tailed calibration sets (`n=10`), exact split conformal hits rank `10/10` (the sample maximum residual), inflating intervals above `100,000 ha`. Pooling `train+cal (n=26)` drops exact rank to `25/26` and cuts bias-centered mean width from `108,999 ha` to **`16,652 ha`** while keeping `cov90 = 1.0000`, though `16,652 ha` remains far too wide for tactical resource placement. Achieving operationally sharp *and* valid intervals requires substantially larger event cohorts and regime-conditional uncertainty modeling (e.g., fuel/slope/suppression-aware spread priors).
