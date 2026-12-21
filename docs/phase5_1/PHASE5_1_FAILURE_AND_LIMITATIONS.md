# KAIROS Phase 5.1 — Failures, Bugs Fixed, Sensitivity Findings & Limitations

**Evidence Class:** **`DERIVED` + `SIMULATED EVIDENCE ONLY`** (`docs/phase5/` historical reports are preserved untouched — this document serves as the dated `2026-12-21` Phase 5.1 correction addendum).

---

## 1. Real Bugs Caught & Fixed in Phase 5.1 (Audit Addendum)

| Bug / Flaw Found in Phase 5 | Root Cause | Phase 5.1 Fix | Regression Test |
|---|---|---|---|
| **1. `event_contract.py[:2000]` validation blind spot** | `validate_event_record` only checked timestamps on the first `2,000` packets (`ev.packets[:2000]`) while events carry `>10,000` packets. | Removed `[:2000]` cap; ALL packets now checked for `obs <= arr <= avail`. | `test_mutation_invalid_timestamp_past_index_2000` |
| **2. Zero exact-cutoff observation blind spot** | Packets acquired at `t_obs = cutoff_step * 10` carry non-zero latency (`0.4–3.0 min`), so `obs_mask_t[cutoff_step]` was **always `0.0`** — hiding observations from `Track 2c`, drone VOI mask, and UI KPI. | Added causal `last_obs_mask`, `last_obs_val`, `last_obs_rel`, `last_obs_age_steps`, and `recent_obs_mask_3step` to `latest_summary` without altering ConvLSTM input `seq`. | `test_last_available_obs_summary_handles_nonzero_latency`, `test_obs_assimilation_changes_rothermel_posterior` |
| **3. Legacy `sens_wx` left `ev.weather_forecast` unperturbed** | `run_phase5.py` only shifted `wind_u_shift` inside `fast_physics_prior_rollout`, leaving `ev.weather_forecast` untouched inside `build_causal_sequence_tensor`. | `run_reliability_and_physics.py` perturbs **both** `ev.weather_forecast` and physics prior, testing wind speed **and** wind direction separately. | Verified in `sensitivity_fixed` below |
| **4. `burned_ha` counted `state==3` fireline cells** | `dispatch_engine.py` counted `np.isin(final_state, (1, 2, 3))`, making `P2` appear to burn *more* ha than `P0`. | Phase 5.1 separates `burned_or_burning_ha` (`state in {1, 2}`) from `contained_line_ha` (`state == 3`). | `test_multistep_voi_anti_leakage_gate` |
| **5. Uncalibrated Phase 5 fast-planner (`0.21053` Brier)** | `fast_physics_prior_rollout` used an ad-hoc elliptical heuristic unmatched to `m2-physics/py/physics.py`. | Built `kairos_phase5_1/fast_rothermel.py` matching `physics.py` to `0.0 m/min` and `0.0°`. | `test_rothermel_vectorized_exact_parity` |
| **6. Instruction-audit regex false positives** | Decimal suffixes (`0.045 m/s`) matched `\b\d{3,}\s*m/s` and negated disclaimers matched `validated`. | Added negative lookbehind `(?<![\d.])` and negation context filter `RE_NEGATED_VALIDATION`. | Manual row check on raw CSV rows |
| **7. Correlated-pixel binary conformal & mixed `eval+stress`** | Pooling cells inside events violated i.i.d. exchangeability; mixing `stress` with `eval` caused `0.6667` coverage and `532.4 min` width. | Implemented `event_level_binary_conformal_fnr` and separated `eval` (`n=8`) vs `stress` (`n=4`) across `max_norm` and `q95_norm`. | `test_event_level_fnr_conformal_behavior`, `test_conformal_finite_sample_and_overlap_guard` |

---

## 2. Why Phase 5's `sens_wx` Looked Weak — Resolved

Once `ev.weather_forecast` was perturbed directly in BOTH the sequence tensor AND the physics prior (`eval n=8`):

| Factor | Track 3 (ConvLSTM Ens3) Brier Range | Track 2b (Rothermel Ens24) Brier Range | Interpretation |
|---|---:|---:|---|
| Wind speed bias (`0 → 6 m/s`) | `0.06438 → 0.06733` (`+0.00295`) | `0.06342 → 0.11242` (`+0.04900`) | **16.6×** stronger physics response |
| Wind direction (`0 → 180°`) | `0.06438 → 0.07349` (`+0.00911`) | `0.06342 → 0.22824` (`+0.16482`) | **18.1×** stronger physics response |
| Obs missingness (`0 → 80%`) | `0.06438 → 0.10334` (`+0.03896`) | *(not obs-conditioned)* | ConvLSTM heavily anchors on thermal history |
| Obs delay / comms (`0 → 60 m`) | `0.06438 → 0.14738` (`+0.08300`) | *(not obs-conditioned)* | Severe degradation when thermal lag grows |
| Fuel moisture (`-0.04 → +0.10`) | — | `0.08668 → 0.06342 → 0.14017` | Strong non-monotonic sensitivity |
| Spread rate (`0.7× → 1.3×`) | — | `0.09722 → 0.06342 → 0.07973` | Strong physics sensitivity |
| Init timing jitter (`0 → 30 m`) | — | `0.06255 → 0.06701` (`+0.00446`) | Modest vs weather/moisture |

**Conclusion:** Both mechanisms were real! Phase 5 had a script bug, **AND** the ConvLSTM itself relies predominantly on lagged thermal frames rather than forecast wind — explaining why it excels at `affected_now` state inference (`alpha_dl = 0.8`) yet degrades heavily on OOD wind-reversal `stress` (`0.09224` vs physics `0.05300`).

---

## 3. 10-Mode Reproducible Failure Taxonomy

| # | Category | Reproducible Example | Measured Signal | Mitigation |
|---|---|---|---|---|
| 1 | `data_provenance_failure` | `wildfire_simulation_instruct (1).csv` | `966` excluded + `2,717` quarantined / `5,000`; loader rejects `verified_evidence != False` | Quarantine in `INSTRUCTIONAL TEXT` layer |
| 2 | `observation_failure` | `ST_00_R1..ST_03_R4` blackout (`72%` miss, `9%` NaN) | Track 3 Brier `0.06438 → 0.10334` at `+80%` extra miss | Keep `mask == 0` distinct from no-fire |
| 3 | `inference_failure` | Phase 5 legacy pooled-pixel conformal (`new_affected_6`) | `miss_rate = 0.1355` vs nominal `alpha = 0.10` | Switch to event-level FNR conformal |
| 4 | `propagation_model_failure` | `shift >= 90°` wind reversals (`n=8`) | Track 1 persistence M2 Brier `0.06189` (vs `0.05195` `<90°`) | Wind-direction ensemble jitter + OOD flag |
| 5 | `planner_approximation_failure` | Phase 5 legacy `fast_physics_prior_rollout` | `0.21053` Brier vs `0.05875` Rothermel `M=24` | Vectorized exact Rothermel surrogate |
| 6 | `dispatch_failure` | Phase 5 `P2` line-cell accounting & `EV_07_R4` conflict | P2 `814.6 ha` vs P0 `809.9 ha`; `stress` fallback `1` conflict | Separate `state==3` + role-partitioned Hungarian |
| 7 | `communication_failure` | Closed-loop comms-delay sweep (`0..40 min`) | Packets held until `avail <= cur`; `40m` adds `+0.36 J` | Enforce full-list 3-timestamp validation |
| 8 | `resource_shortage` | 6-unit Shapley vs empty team on `EV_00..EV_07` | Total gain `+6.8` to `+51.0 J`; `1.5×` speed saves `29.3 J` | Report utilization & CVaR asset triage |
| 9 | `model_uncertainty` | Legacy Gaussian PPC vs `all_sources_m24` | `cov90 = 0.1479` → `0.9584` (`eval`), `0.8332` (`stress`) | Independent multi-source ensemble + split eval |
| 10 | `irreducible_stochastic_luck` | Controlled CRN test in `rigor/failure_taxonomy.py` | `dominant_cause = 'luck_stochastic'` (`plan_err=0.5`, shock=`+5.5 J`) | Strictly require CRN oracle comparison |

---

## 4. Persistent Structural Limitations

- **Zero real-world 100 m / 10 min fire-progression validation.** All Phase 5 and Phase 5.1 dynamic results remain `SIMULATED EVIDENCE ONLY`.
- **Leave-one-regime-out ≠ real cross-region generalization:** The 4 synthetic biome/wind regimes all share `m2-physics/py/engine.py` dynamics.
- **CPU-only compute:** Physical RTX 5050 Laptop GPU exists, but installed PyTorch is `2.14.1+cpu`.
- **Conformal `stress` `new_affected_6` sample sparsity:** `3/4` fast-burning `stress` events burned the full 32×32 domain before `t=220 min`, leaving `n=1` stress event with positive `+60m` labels.
- **Slightly overdispersed `all_sources_m24` on `eval` (`spread/skill = 1.733`)** while still under `0.90` on `ST_01_R2` (`0.742`).
- **Negative net VOI** for 5×5 local thermal drone scouting (`-0.89` to `-3.13 J`) under synoptic wind-forecast error.
- **Reachability fallback conflict:** `1` conflict on `stress` (and `4` for Oracle) when two units reroute to the same closest safe cell.
