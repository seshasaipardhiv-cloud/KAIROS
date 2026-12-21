# Phase 6 — Northwest Europe Model Audit & Stratification (G3)

**Gate Verdict:** `PARTIAL` (zero-shot `k_ros=0.40` from PT dramatically improved `T2b`, but `B0` Persistence still wins overall)
**Evidence Class:** `REAL SATELLITE-DERIVED OBSERVATION` (VIIRS-derived NW Europe perimeters) + `RETROSPECTIVE ERA5`
**Outputs:** `experiments/phase6/metrics/nwe_eval_per_event_phase6.csv`, `experiments/phase6/metrics/phase6_results.json`

## 1. Zero-Shot Model Comparison (`n=24`)

No Northwest Europe events were used to tune `k_ros=0.40` or `ros_log_sigma=0.35`.

| Model | Mean Soft IoU | 95% CI | Median Area Rel Err | Median `\|log err\|` | Sym Err (m) | HD95 (m) | `cov90` | Mean Width (ha) | Winkler-90 (ha) | Beats `B0` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B0` Persistence** | **0.5004** | — | — | — | — | — | — | — | — | — |
| `T1` M2 (persisted wx) | 0.4576 | — | — | — | — | — | — | — | — | — |
| `T1` M2 (ERA5 wx) | 0.4550 | — | — | — | — | — | — | — | — | — |
| `T2b` Rothermel (frozen `k=1.00`) | 0.2807 | `[0.2263, 0.3354]` | `+100.6%` (`1.0059`) | 0.6150 | 645.7 | 1,555.3 | 0.7500 (`5`/`1`) | 1,957.94 | 3,946.45 | 6/24 |
| **`T2b` PT-ROS-Cal (`k=0.40`, 0-shot)** | **0.4012** | `[0.3250, 0.4781]` | **`-13.9%` (`-0.1392`)** | **0.5462** | **623.9** | **1,423.8** | 0.5833 (`4`/`6`) | **477.24** | **1,267.53** | 6/24 |
| `T3` ConvLSTM (0-shot) | 0.1329 | — | — | — | — | — | — | — | — | — |
| `T4` Hybrid (0-shot) | 0.2341 | — | — | — | — | — | — | — | — | — |

### Notable Zero-Shot Effect

Applying the Portugal-only `k_ros = 0.40` scaling **zero-shot** to NW Europe lifted `T2b` Soft IoU from **`0.2807` → `0.4012` (`+42.9%`)**, flipped median area error from `+100.6%` overshoot to mild `-13.9%` undershoot, improved HD95 (`1,555.3 → 1,423.8 m`), and cut Winkler-90 by **`67.9%`** (`3,946.45 → 1,267.53 ha`). However, raw `cov90` dropped `0.750 → 0.583` (`6/24` events exceeded `q95`), confirming that the narrower spread prior undercovers fast NWE wind-driven surges.

## 2. Why Persistence (`B0`) Beats Every Model Overall

Stratifying the 24 NWE events by **time interval (`dt_h`)** and **observed growth ratio (`a1 / a0`)** reveals the mechanism directly:

| Stratum | n | Median Growth Ratio | `B0` Persistence | `T1` M2 (ERA5) | `T2b` Frozen | `T3` DL | `T4` Hybrid | Winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dt_h ≤ 12 h` | 11 | 1.49× | **0.4904** | 0.4251 | 0.2664 | 0.1202 | 0.2105 | `B0` |
| `dt_h > 12 h` | 13 | 2.26× | **0.5088** | 0.4802 | 0.2928 | 0.1437 | 0.2541 | `B0` |
| `growth ≤ 1.5×` | 11 | 1.12× | **0.7378** | 0.6181 | 0.3100 | 0.0934 | 0.2270 | `B0` (by +0.120) |
| **`growth > 1.5×`** | **13** | **4.39×** | 0.2995 | **0.3169** | 0.2559 | 0.1664 | 0.2401 | **`T1` M2 (+0.017)** |

1. Nearly half of the NWE cohort (`11/24`) barely grew (`median 1.12×`), where predicting "no change" (`B0`) trivially achieves `0.7378` Soft IoU while any active spread model pays an overprediction penalty.
2. On genuinely growing fires (`growth > 1.5×`, `n=13`, median `4.39×`), **`T1` M2 (`0.3169`) actually beats `B0` (`0.2995`)**.
3. Even in `T2b` PT-ROS-Cal, some events (`NWE_Fir_34`, `NWE_NWE_2428`, `NWE_Fir_72`, `NWE_Fir_90`) showed zero ensemble width (`width_raw_ha = 0.0`) because moist temperate weather/fuel thresholds suppressed active spread across all perturbed members — a genuine physical modeling limitation to fix before claiming temperate readiness.

## 3. Preferred Model Recommendation for NW Europe

**`B0_Persistence` or `T1_M2`** (no uncalibrated spread model beats `B0` overall on NW Europe). For active-growth screening (`growth > 1.5×`), `T1` M2 is promising but requires temperate fuel calibration and non-degenerate moisture uncertainty.
