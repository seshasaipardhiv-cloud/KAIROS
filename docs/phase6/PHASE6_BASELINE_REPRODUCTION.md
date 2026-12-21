# Phase 6 — Baseline Reproduction & Frozen Manifest Audit (G1)

**Gate Verdict:** `PASS` (`reproduced_exact = true` across all 4 cohorts)
**Branch:** `kairos/phase6-scientific-recovery`
**Baseline Commit:** `54204e2f9ed4ea986fdd58e17cc1612d47e3c78f` (`origin/main`)
**Run Timestamp (UTC):** `2026-12-21T16:00:05.508640+00:00`
**Runner:** `scripts/phase6/run_phase6_experiments.py` (`72.18 s`, exit `0`)

## 1. Purpose

Before fitting any Phase 6 calibration or ablation, we locked and hashed all Phase 5.2 real-event artifacts and M2 Rust Track B artifacts, then verified exact numerical reproduction of every cohort metric previously reported on the deployed Master Console.

No Phase 5.2 artifact, historical model weight, raw archive, or `BLIND01`/`BLIND02` file was modified. Raw extracted progression data and the ERA5 weather cache were mounted read-only from the main repository checkout.

## 2. Frozen Input SHA-256 Manifest

Full digests are recorded in [frozen_input_sha256.json](../../experiments/phase6/manifests/frozen_input_sha256.json).

| Artifact | SHA-256 (prefix 16) |
| --- | --- |
| `real_events_catalog.csv` | `60b6c2c83b21954c` |
| `real_event_eval_per_event.csv` | `61300f0fd897f196` |
| `real_event_validation.json` | `658dcd0813877ae8` |
| `cross_region_area_growth_features.csv` | `35f5b64750216fc2` |
| `inverse_crime_audit.json` | `ea86da75a7471685` |
| `m2-physics/results/track_b/summary.csv` | `294b50cc963d52eb` |
| `m2-physics/simulation/track_b_config.json` | `4a5d974b8ae0d595` |

## 3. Exact Cohort Reproduction

| Cohort | n | B0 Persistence | T1 M2 (ERA5) | T2b Rothermel | Ens24 `cov90` (native `a1`) | `a1 < q05` | `a1 > q95` | Exact Match vs Phase 5.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pt_train_cal_n` | 26 | 0.0423 | 0.2218 | 0.2005 | 0.3077 | 12 | 1 | `true` |
| `pt_cal_2022` | 10 | 0.0387 | 0.2167 | 0.2004 | 0.4000 | 4 | 1 | `true` |
| `pt_eval_2023_2024` | 24 | 0.0465 | 0.2177 | 0.1997 | 0.1250 | 16 | 1 | `true` |
| `nwe_external_region_test` | 24 | 0.5004 | 0.4550 | 0.2807 | 0.7500 | 5 | 1 | `true` |

## 4. Native vs In-Grid Area Accounting Note

In Phase 5.2, `cov90` compared the grid-simulated `Ens24` quantiles (`q05`, `q95`) against the **native polygon area `a1`** (`16/24` below `q05`, `1/24` above `q95` on `PT eval`). In Phase 6 G2, calibrated coverage comparisons evaluate against the **in-grid rasterized observed area `a1_in_grid_ha`** to isolate model dynamics error from grid-clipping/rasterization artifacts (`21/24` below `q05`, `0/24` above `q95` for the uncalibrated `k=1.0` baseline; `11/24` below `q05`, `1/24` above `q95` after `k=0.40` ROS calibration). Both numbers are reported side by side so historical comparisons remain transparent.

## 5. Split Disjointness Verification

Verified programmatically in `kairos_phase6/tests/test_phase6.py`:

- `PT train (n=16)`, `PT cal (n=10)`, and `PT eval (n=24)` have pairwise empty intersections.
- Every `event_id` in `real_events_catalog.csv` is unique.
- `NW Europe (n=24)` is strictly separate from Portugal.

## 6. Evidence Limitations

- PT-FireSprd v2.0 progressions are **reconstructed multi-source polygons**, not raw 100 m / 10 min sensor streams.
- ERA5 meteorology is **retrospective reanalysis**, not archived operational forecasts.
- No Western Ghats or field-deployment data are included.
