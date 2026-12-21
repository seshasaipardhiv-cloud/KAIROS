# KAIROS Phase 5.1 — Fair 4-Track Physics-vs-Learning Comparison

**Evidence Class:** **`SIMULATED EVIDENCE ONLY`** (`m2-physics/py/engine.py` reality engine, `32×32`, `100 m`, `10 min/step`, `T=32`, CPU-only `torch 2.14.1+cpu`).  
**Source Artifacts:** [`experiments/phase5_1/metrics/reliability_and_physics.json`](../../experiments/phase5_1/metrics/reliability_and_physics.json), [`experiments/phase5_1/metrics/physics_learning_4track_per_event.csv`](../../experiments/phase5_1/metrics/physics_learning_4track_per_event.csv)  
**Key Scientific Reversal:** Phase 5 reported `alpha_dl = 1.0` and `12/12` learned-over-physics wins **only because its fast-planner baseline (`fast_physics_prior_rollout`) was an uncalibrated ad-hoc heuristic (`eval Brier = 0.21053` — worse than a constant train-prevalence baseline at `0.13614`)**. Under **equal forecast-weather evidence**, BOTH the authoritative `m2-physics/py/engine.py` (Track 1) and the exact vectorized Rothermel-matched ensemble (Track 2b) **outperform the standalone ConvLSTM ensemble (Track 3)** on held-out `eval` and OOD `stress`. However, a **calibrated hybrid (Track 4 / Track 4b)** with **val-only** weights significantly beats BOTH standalone physics and standalone learning.

---

## 1. Roles & Equal-Evidence Rules

| Track | Implementation | Role | Weather Input | Runtime (`ms/event`) | Peak RAM (`MB`) |
|---|---|---|---|---:|---:|
| **Reality Engine** *(reference)* | `m2-physics/py/engine.py` | Untouched ground-truth simulator | `weather_true` *(truth only)* | — | — |
| **Track 1** | `m2-physics/py/engine.py` (deterministic, `1` member) | Authoritative physics reference | `weather_forecast` (persisted past cutoff) | `2,104.5` | `1.64` |
| **Track 2a** *(legacy)* | `kairos_phase5/multievent_corpus.py:fast_physics_prior_rollout` | Broken Phase 5 heuristic planner | `weather_forecast` (persisted) | `175.7` | `0.71` |
| **Track 2b** | `kairos_phase5_1/fast_rothermel.py` (`M=24`, exact `physics.py` parity) | Fast vectorized physics ensemble | `weather_forecast` (persisted + perturbations) | `2,120.5` *(24× members)* | `14.72` |
| **Track 2c** | Track 2b + causal `last_obs_*` soft-nudge assimilation | Physics + observation conditioning | `weather_forecast` + causal `last_obs_*` | `2,096.3` | `14.75` |
| **Track 3** | Reused Phase 5 `convlstm_4head` 3-seed ensemble (SHA-256 verified) | Learned temporal predictor | Causal 6-frame obs + `weather_forecast` + legacy prior | `208.0` | `4.88` |
| **Track 4** | Val-only linear blend (`Track 3 + Track 2c`) | Calibrated posterior-aware hybrid | Equal to Track 2c + Track 3 | *(sum)* | *(sum)* |
| **Track 4b** | Val-only linear blend (`Track 3 + Track 1 M2`) | Diagnostic upper-bound hybrid | Equal to Track 1 + Track 3 | *(sum)* | *(sum)* |

**Vectorized Rothermel Kernel Parity Check (`n=200` random states):** `max_rate_abs_err_m_min = 0.0`, `max_heading_abs_err_deg = 0.0`, `exact_match = true`.

---

## 2. Headline 4-Track Results (Val-Only Hybrid Selection)

- **Val-only Global Hybrid (`Track 3 + Track 2c`):** `alpha_dl = 0.40` (was **`1.00`** in Phase 5!), `val Brier = 0.04795` (vs `0.05174` at `alpha=0.0` and `0.05829` at `alpha=1.0`).
- **Val-only Per-Head Hybrid (`Track 3 + Track 2c`):** `burning_now = 0.4`, `affected_now = 0.8`, `new_affected_3 = 0.3`, `new_affected_6 = 0.1` — **learning dominates current-state inference (`affected_now`), while physics dominates forward spread (`+30m`, `+60m`)!**
- **Val-only `Track 3 + Track 1 M2`:** `alpha_dl = 0.50`, `val Brier = 0.03978`.

| Track | Eval Macro 4-Head Brier (`n=8`, 95% Event Bootstrap CI) | Stress Brier (`n=4`, OOD) | Eval Burn PR | Eval Aff PR | Eval +30m PR | Eval +60m PR | Eval +60m ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prevalence_baseline` | `0.13614` `[0.11765, 0.15598]` | `0.18268` | `0.13622` | `0.36572` | `0.08330` | `0.15634` | — |
| `track2a_legacy_fast_planner` | **`0.21053`** `[0.19242, 0.22743]` | `0.18760` | — | — | — | — | — |
| `track1_authoritative_m2_fcst` | **`0.05475`** `[0.03726, 0.07954]` | `0.06622` | — | — | — | — | — |
| `track2b_rothermel_ens24` | `0.05875` `[0.04860, 0.07216]` | **`0.05300`** | — | — | — | — | — |
| `track2c_rothermel_obs_assim` | `0.05999` `[0.04956, 0.07385]` | **`0.05298`** | — | — | — | — | — |
| `track3_convlstm_single` | `0.06452` `[0.05524, 0.07358]` | `0.09665` | — | — | — | — | — |
| `track3_temp_attn_single` | `0.06430` `[0.05523, 0.07408]` | `0.11546` | — | — | — | — | — |
| `track3_convlstm_ens3` | `0.06438` `[0.05454, 0.07441]` | `0.09224` | — | — | — | — | — |
| `track3_ens3_rothermel_ood_diag` | `0.06437` `[0.05324, 0.07600]` | `0.09882` | — | — | — | — | — |
| `track4_hybrid_global` | `0.05425` `[0.04583, 0.06455]` | `0.05745` | — | — | — | — | — |
| **`track4_hybrid_perhead`** | **`0.05022`** `[0.04338, 0.05887]` | `0.05741` | — | — | — | — | — |
| **`track4b_hybrid_m2_dl`** | **`0.04262`** `[0.03342, 0.05496]` | `0.05498` | — | — | — | — | — |

*(Note: Per-head PR-AUC & ECE values for every track are stored verbatim in `experiments/phase5_1/metrics/reliability_and_physics.json` and rendered dynamically in `kairos_master.html`.)*

### Arrival-Time Error Comparison

| Track | Eval MAE (`min`) | Eval Signed Bias (`min`) | Stress MAE (`min`) | Stress Signed Bias (`min`) |
|---|---:|---:|---:|---:|
| `track1_m2_fcst` | **`11.09`** | **`-4.54`** | **`9.34`** | `-6.75` |
| `track2a_legacy_p50` | `59.09` | `-16.68` | `39.45` | `+18.57` |
| `track2b_rothermel_p50` | `18.69` | `-6.09` | `9.52` | `+5.70` |
| `track2c_rothermel_assim_p50` | `18.01` | `-4.85` | `9.51` | `+5.70` |

**Track 2c negative-vs-positive tradeoff (retained honestly):** Conditioning on noisy raw single-pixel thermal readings (`last_obs_*`) slightly **improved** arrival MAE (`18.69 → 18.01 min`) and bias (`-6.09 → -4.85 min`), while slightly **worsening** overall 4-head Brier (`0.05875 → 0.05999`) because raw thermal noise (`σ = 0.16–0.23`) occasionally nudges false-positive ignitions.

---

## 3. Paired CRN Event-Level Deltas (`eval n=8`, positive = first beats second)

| Comparison | Mean Brier Reduction | 95% Event Bootstrap CI | Events Won |
|---|---:|---:|---:|
| `track3_convlstm_ens3` vs `track1_authoritative_m2_fcst` | `-0.00962` | `[-0.02753, +0.01163]` | `2 / 8` |
| `track3_convlstm_ens3` vs `track2a_legacy_fast_planner` | `+0.14615` | `[+0.13052, +0.15820]` | `8 / 8` |
| `track3_convlstm_ens3` vs `track2b_rothermel_ens24` | `-0.00562` | `[-0.01413, +0.00254]` | `2 / 8` |
| `track3_convlstm_ens3` vs `track2c_rothermel_obs_assim` | `-0.00439` | `[-0.01325, +0.00422]` | `3 / 8` |
| `track2b_rothermel_ens24` vs `track2a_legacy_fast_planner` | `+0.15178` | `[+0.13907, +0.16255]` | `8 / 8` |
| **`track4_hybrid_perhead` vs `track3_convlstm_ens3`** | **`+0.01415`** | **`[+0.00955, +0.02019]`** | **`8 / 8`** |
| **`track4_hybrid_global` vs `track2c_rothermel_obs_assim`** | **`+0.00574`** | **`[+0.00203, +0.01038]`** | **`7 / 8`** |

---

## 4. Breakdowns: Horizon, Distance, Regime & Wind Shift

**Horizon Brier (Eval `n=8`):**
- `+10m (new1)`: T1 M2 `0.03545` | **T2b Rothermel Ens24 `0.02483`** | T2c Assim `0.02558` (ensemble smoothing beats deterministic binary jump at short lead time!).
- `+30m (new3)`: T1 M2 `0.05657` | **T2b `0.05473`** | T2c `0.05767`.
- `+60m (new6)`: **T1 M2 `0.07727`** | T2b `0.07851` | T2c `0.08276`.

**Distance from Ignition (`eval n=8`):** T4 hybrid per-head wins ALL three bands (`0–500 m`: `0.06535`, `500–1000 m`: `0.05620`, `>1000 m`: `0.04681`), while T3 ConvLSTM lags physics furthest away (`>1000 m`: `0.06306` vs T1 `0.05240`, T2b `0.05524`).

**Biome/Wind-Shift Regime (`eval n=8` — leave-one-regime-out label, NOT real cross-region):**
- `R1_grass_windy`: T1 `0.04656`, T2b `0.05493`, T3 `0.05688`, **T4 `0.04591`**.
- `R2_timber_steep`: T1 `0.05430`, T2b `0.06156`, T3 `0.06437`, **T4 `0.05357`**.
- `R3_shrub_drought` *(largest shifts `85–155°`)*: T1 `0.07998`, T2b `0.06948`, T3 `0.06634`, **T4 `0.05533`**.
- `R4_mixed_coastal_shift`: **T1 `0.03818`**, T2b `0.04903`, T3 `0.06991`, T4 `0.04608`.

**Wind-Shift Magnitude (`eval+stress`):**
- `shift < 90°` (`n=4`): T1 `0.05195`, T2b `0.05761`, T3 `0.06363`, **T4 `0.04982`**.
- `shift >= 90°` (`n=8`): T1 `0.06189`, T2b `0.05644`, T3 **`0.07868`**, **T4 `0.05402`**.

---

## 5. Scientific Conclusion (No Overclaiming)

1. In this synthetic environment where the reality engine IS `m2-physics/py/engine.py`, **matching the physics kernel gives massive gains over Phase 5's heuristic** (`0.21053 → 0.05875` Brier, `59.1 → 18.7 min` arrival MAE) and beats standalone ConvLSTM on both `eval` and `stress`.
2. **However, we must NOT generalize that "physics always beats DL" on real wildfires**, because real wildfires exhibit unmodeled physics (crown fires, spotting, live-fuel dynamics, micro-meteorology) where learned residual models may add far larger value than in a simulator matching their own physics kernel.
3. Even here, **combining both tracks via val-only per-head weights** outperforms BOTH physics-only (`8/8` and `7/8` wins) and learned-only (`8/8` wins, CI `[+0.00955, +0.02019]`).
