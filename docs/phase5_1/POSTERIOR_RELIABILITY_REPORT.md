# KAIROS Phase 5.1 — Posterior Reliability, PPC & Conformal Repair Report

**Evidence Class:** **`SIMULATED EVIDENCE ONLY`** (`m2-physics/py/engine.py` reality engine, `n_cal=10` `val`, `n=8` `eval`, `n=4` OOD `stress`).  
**Source Artifacts:** [`experiments/phase5_1/metrics/reliability_and_physics.json`](../../experiments/phase5_1/metrics/reliability_and_physics.json), [`experiments/phase5_1/metrics/ppc_per_event_m24.csv`](../../experiments/phase5_1/metrics/ppc_per_event_m24.csv), [`experiments/phase5_1/metrics/ppc_per_event_calibrated_m24.csv`](../../experiments/phase5_1/metrics/ppc_per_event_calibrated_m24.csv)

---

## 1. Diagnosis of Phase 5's Severe Underdispersion

Phase 5 reported raw PPC `cov90 = 0.1442` (`spread_skill_ratio = 0.1529`) and event-level conformal `cov = 0.6667` with mean width **`532.4 min`**. Phase 5.1 traced this failure to **four distinct root causes**:

1. **Wrong physics mean (Track 2a heuristic bias):** Phase 5's `fast_physics_prior_rollout` used an uncalibrated elliptical heuristic with `59.09 min` eval arrival MAE and `-16.68 min` bias (vs `18.69 min` for Rothermel-matched `M=24`).
2. **Insufficient ensemble diversity:** Phase 5 perturbed only scalar wind noise inside a weak heuristic, producing tiny `arrival_std_min` and fake Gaussian resampling (`rng.normal(p50, std)`).
3. **Mixing `eval` and shifted `stress` in conformal testing:** Evaluating a `val`-calibrated quantile on a pool containing 4 extreme shifted `stress` events (`120–175°` reversals, `9–14 m/s` wind) violated exchangeability.
4. **Correlated-pixel binary conformal & extreme `max` outlier inflation:** Pooled-pixel binary conformal (`alpha=0.10`) suffered `0.135–0.193` empirical miss rates due to spatial correlation inside events, and `max_i |err_i| / max(std_i, 5)` inflated `q_hat` to `27.19` whenever a single cell missed.

---

## 2. Real Ensemble PPC Variance-Source Ablation (`rigor/ppc.py`, Nominal `0.90`)

*(Uses actual simulated `M=24` ensemble arrival members from `rothermel_matched_rollout_ensemble` — NO synthetic Gaussian resampling except in the `legacy_gaussian_synth` control row.)*

| Ensemble Variant | Split | Empirical 90% Cov | Mean Width (`min`) | Spread / Skill Ratio | Event-Blocked KS `p` |
|---|---|---:|---:|---:|---:|
| `legacy_gaussian_synth` *(Phase 5 ref)* | `eval` (`n=8`) | **`0.1479`** | `32.1` | `0.1535` | `0.0226` *(severely underdispersed)* |
| `init_state_only` | `eval` (`n=8`) | `0.4938` | `29.1` | `0.5659` | `0.0468` |
| `fuel_moisture_ros_only` | `eval` (`n=8`) | `0.7415` | `56.4` | **`1.0344`** | `0.2703` |
| `weather_only` | `eval` (`n=8`) | `0.9179` | `117.8` | `1.6377` | `0.4244` |
| **`all_sources_m24`** *(recommended)* | `eval` (`n=8`) | **`0.9584`** | `137.9` | `1.7332` | **`0.4244`** |
| `all_sources_m24` | `stress` (`n=4`) | **`0.8332`** | `51.1` | `1.2606` | *(shifted OOD)* |
| `all_sources_calibrated_m24` *(wider)* | `eval` (`n=8`) | `0.9688` | `183.7` | `1.8206` | `0.4244` |
| `all_sources_calibrated_m24` | `stress` (`n=4`) | `0.8795` | `70.8` | `1.4841` | *(shifted OOD)* |

**Honest Interpretation:**
- Forecast **weather uncertainty** is the single largest contributor (`0.9179` coverage alone), followed by **fuel/moisture/ROS** (`0.7415`, best `spread/skill = 1.0344`), then **initial-state jitter** (`0.4938`).
- Combining all independent sources (`all_sources_m24`) completely fixes the Phase 5 underdispersion (`0.1479 → 0.9584` on `eval`, KS `p = 0.0226 → 0.4244`), **but is slightly overdispersed on ordinary `eval` (`spread/skill = 1.7332`, width `137.9 min`) while still modestly below `0.90` on extreme `stress` (`0.8332`, e.g., `ST_01_R2 = 0.7423`, `ST_02_R3 = 0.8122`)**. We do **NOT** claim sharp conditional calibration across shifted regimes.

---

## 3. Per-Event PPC Breakdown (`all_sources_m24`)

| Event | Split | Regime | Cells | Emp. Cov90 | Width (`min`) | Spread/Skill | MAE (`min`) | Bias (`min`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `EV_00_R1` | `eval` | `R1_grass_windy` | `815` | `0.8638` | `129.1` | `1.3605` | `21.45` | `+18.54` |
| `EV_01_R2` | `eval` | `R2_timber_steep` | `797` | `0.9737` | `161.0` | `2.1097` | `21.02` | `+15.71` |
| `EV_02_R3` | `eval` | `R3_shrub_drought` | `608` | `1.0000` | `134.2` | `1.9237` | `17.03` | `+3.70` |
| `EV_03_R4` | `eval` | `R4_mixed_coastal_shift` | `578` | `1.0000` | `128.9` | `2.1658` | `18.68` | `+9.92` |
| `EV_04_R1` | `eval` | `R1_grass_windy` | `413` | `0.9976` | `191.6` | `2.5141` | `19.07` | `+0.95` |
| `EV_05_R2` | `eval` | `R2_timber_steep` | `536` | `0.9963` | `140.3` | `1.5370` | `18.26` | `-7.42` |
| `EV_06_R3` | `eval` | `R3_shrub_drought` | `1005` | `0.9005` | `121.8` | `1.1164` | `29.61` | `+18.51` |
| `EV_07_R4` | `eval` | `R4_mixed_coastal_shift` | `902` | `0.9357` | `96.2` | `1.5967` | `14.83` | `+9.60` |
| `ST_00_R1` | `stress` | `R1_grass_windy` | `1015` | `0.8749` | `70.6` | `1.8315` | `11.15` | `-1.29` |
| `ST_01_R2` | `stress` | `R2_timber_steep` | `1013` | **`0.7423`** | `41.0` | `0.7359` | `13.38` | `+12.98` |
| `ST_02_R3` | `stress` | `R3_shrub_drought` | `1017` | `0.8122` | `43.5` | `1.1712` | `9.28` | `+6.09` |
| `ST_03_R4` | `stress` | `R4_mixed_coastal_shift` | `954` | `0.9036` | `49.5` | `1.5969` | `7.79` | `+5.32` |

*(Zero `eval` events fell below `0.70`; lowest stress event is `ST_01_R2` at `0.7423` with `spread/skill = 0.7359` and `+12.98 min` late bias — rapid timber wind-reversal run under `9–14 m/s`.)*

---

## 4. Repaired Event-Level Split-Conformal Suite (`n_cal=10` `val`, rank `ceil(11×0.9)=10`)

| Variant | Split | Sim-100% Event Cov | ≥95% Cell Event Cov | Mean Cell Cov | Mean Width (`min`) | Failed Events |
|---|---|---:|---:|---:|---:|---|
| `A_legacy_max_norm` *(P5 ref)* | `eval` | **`0.500`** | `1.000` | `0.9985` | **`625.8`** | `EV_00, EV_02, EV_04, EV_07` |
| `A_legacy_max_norm` | `stress` | `1.000` | `1.000` | `1.0000` | `345.5` | `[]` |
| **`B_rothermel_max_norm`** | `eval` | **`1.000`** | `1.000` | `1.0000` | **`286.5`** *(−54% vs A!)* | `[]` |
| **`B_rothermel_max_norm`** | `stress` | **`1.000`** | `1.000` | `1.0000` | **`136.2`** *(−61% vs A!)* | `[]` |
| **`C_rothermel_q95_norm`** | `eval` | `0.125` | **`1.000`** | `0.9848` | **`149.9`** | `[]` |
| **`C_rothermel_q95_norm`** | `stress` | `0.000` | **`1.000`** | `0.9833` | **`71.3`** | `[]` |
| `D_rothermel_q95_abs` | `eval` | `0.000` | `0.875` | `0.9794` | `156.0` | `EV_05_R2` |
| `E_rothermel_max_abs` | `eval` | `0.875` | `1.000` | `0.9975` | `326.5` | `EV_05_R2` |

**Guarantee Scope Warning:**
- `max_norm` targets 100% simultaneous cell coverage in ≥90% of **exchangeable** events (`286.5 min` is valid on `eval`, but operationally wide for 10-min dispatch!).
- `q95_norm` targets ≥95% within-event cell coverage (NOT 100% simultaneous) in ≥90% of exchangeable events, cutting width nearly in half (`149.9 min` eval, `71.3 min` stress).
- **NO distribution-free guarantee holds under arbitrary real-world wildfire domain shift.**

---

## 5. Binary Conformal Flagging (`new_affected_6` at `t=220 min`, `alpha=0.10`)

- **Legacy pooled-pixel (`m1-data` wrapper):** `n_cal_pos=924`, `thr=0.2407`, `eval miss_rate=0.1355` *(exceeds `alpha=0.10` due to correlated pixels)*, `flagged_area=0.1667`.
- **Event-level FNR conformal (each fire = 1 exchangeable unit, target `FNR <= 0.15`):** `n_cal_events=10`, `rank=10`, `thr=0.18244`:
  - `eval` (`8/8` events with positives): **`1.000` satisfied**, mean event FNR `0.03692`, worst `0.09091`, flagged area `0.2290`.
  - `stress` (**caveat: only `1/4` events still had positive `new_affected_6` cells** because 3 fast stress fires burned the full 32×32 grid before `t=220 min`): `1.000` satisfied (`n=1`), flagged area `0.01831`.
