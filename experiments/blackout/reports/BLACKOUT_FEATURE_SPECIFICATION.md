# BLACKOUT Feature Specification

Generated UTC: `2026-12-21T09:21:17.014394+00:00` | Channels: **77** (`(C, 64, 64)` float32, raw CSV row=`y_m/100` North, col=`x_m/100` East).
Single source of truth: `scripts/blackout/features_asof.py:build_asof_checkpoint_features(...)` (shared identically by CAL01 training AND BLIND01/BLIND02 inference).

## Temporal & Missingness Rules
- Immediate filter on entry: `available_step <= cutoff_step` AND `event_step <= cutoff_step`.
- Unobserved cells NEVER become `0` (no-fire): spatial smoothers (`th_rec_s3/5/7`, `th_maxall_s3/5`, `th_last_s3/5`, `th_rec_max3`) use masked valid-only normalized convolutions.
- `scenario_id` (0..119 in historical transitions) and raw `(row, col)` coordinates are strictly EXCLUDED from tabular ML features to prevent memorization and ensure wind-shift generalization.
- All `calibration_truth` columns (`burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `burnable`) are strictly targets — never inputs. Burnability input channel comes from the static terrain-only Burnability model.
- `y_m = row*100` is empirically verified as **North** (CAL01 step 30: `wind_to=8.7°` vs `new3-burning=9.1°`; step 42: `23.9°` vs `26.8°`). North-up renderers apply `np.flipud`.

## Complete Channel List

| # | Feature Name | Category | Leakage Check |
|---:|---|---|---|
| 0 | `cutoff_step_norm` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 1 | `th_last_3_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 2 | `th_last_3_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 3 | `th_mean_6_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 4 | `th_mean_6_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 5 | `th_max_6_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 6 | `th_mean_prev6_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 7 | `th_mean_prev6_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 8 | `th_max_all_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 9 | `th_max_all_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 10 | `th_last_all_val` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 11 | `th_last_all_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 12 | `obs_age_steps` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 13 | `age_since_hot_55` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 14 | `blackout_mask` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 15 | `rec_src_count` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 16 | `all_src_count` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 17 | `rec_src_std` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 18 | `rec_src_range` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 19 | `conflict_flag` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 20 | `max_quality_hint` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 21 | `max_delay_steps` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 22 | `reliability_score` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 23 | `valid_pkt_cell` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 24 | `anom_pkt_cell` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 25 | `th_rec_s3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 26 | `th_rec_s3_obs` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 27 | `th_rec_s5` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 28 | `th_rec_s7` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 29 | `th_maxall_s3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 30 | `th_maxall_s5` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 31 | `th_last_s3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 32 | `th_last_s5` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 33 | `th_rec_max3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 34 | `th_hot_recent_frac3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 35 | `th_hot_all_frac3` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 36 | `src_drone_a_rec` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 37 | `src_drone_b_rec` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 38 | `src_sat_a_rec` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 39 | `src_ground_a_rec` | thermal/sensor (as-of) | `available_step <= cutoff` |
| 40 | `wind_to_u_ms` | weather (as-of) | `available_step <= cutoff` |
| 41 | `wind_to_v_ms` | weather (as-of) | `available_step <= cutoff` |
| 42 | `wind_speed_ms` | weather (as-of) | `available_step <= cutoff` |
| 43 | `temp_c` | weather (as-of) | `available_step <= cutoff` |
| 44 | `rh_pct` | weather (as-of) | `available_step <= cutoff` |
| 45 | `wx_freshness_steps` | weather (as-of) | `available_step <= cutoff` |
| 46 | `wx_uncertainty` | weather (as-of) | `available_step <= cutoff` |
| 47 | `wx_conflict_std` | weather (as-of) | `available_step <= cutoff` |
| 48 | `elevation_m` | terrain/geometry | `available_step <= cutoff` |
| 49 | `slope_deg` | terrain/geometry | `available_step <= cutoff` |
| 50 | `fuel_density` | terrain/geometry | `available_step <= cutoff` |
| 51 | `fuel_density_missing` | terrain/geometry | `available_step <= cutoff` |
| 52 | `fuel_moisture` | terrain/geometry | `available_step <= cutoff` |
| 53 | `fuel_moisture_missing` | terrain/geometry | `available_step <= cutoff` |
| 54 | `lc_forest` | terrain/geometry | `available_step <= cutoff` |
| 55 | `lc_grass` | terrain/geometry | `available_step <= cutoff` |
| 56 | `lc_shrub` | terrain/geometry | `available_step <= cutoff` |
| 57 | `lc_rock` | terrain/geometry | `available_step <= cutoff` |
| 58 | `burnable_prob` | terrain/geometry | `available_step <= cutoff` |
| 59 | `dist_ign_m` | terrain/geometry | `available_step <= cutoff` |
| 60 | `align_curr_wind` | terrain/geometry | `available_step <= cutoff` |
| 61 | `align_hist_wind` | terrain/geometry | `available_step <= cutoff` |
| 62 | `m2_rothermel_p3` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 63 | `m2_rothermel_p6` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 64 | `m2_rothermel_ros` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 65 | `smc_aff_hist_max` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 66 | `smc_burn_hist_sum` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 67 | `smc_nbr_burn_max` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 68 | `smc_nbr_hazard_flux` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 69 | `smc_p_affected` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 70 | `smc_p_burn_3` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 71 | `smc_p_burn_6` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 72 | `smc_p_burning` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 73 | `smc_p_new_3` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 74 | `smc_p_new_6` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 75 | `smc_unc_affected` | physics-SMC / M2 prior | `available_step <= cutoff` |
| 76 | `smc_unc_burning` | physics-SMC / M2 prior | `available_step <= cutoff` |
