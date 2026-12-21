# KAIROS — M2 Contribution Traceability (`m2/physics-world-model`)

**Integration Branch:** `kairos/full-project-integration` (`HEAD` base `7885e7d`)
**Merge Commit:** `e85978a` | **Verified Source Head:** `0b62d78` | **Tags Preserved:** `m2-v0.1 → 6ed0144`, `m2-v0.2 → 2b4c3c2`, `m2-v1.0 → 0b62d78`.

## 1. Why `m2-physics/py/` and `m2-physics/ml/` Have Zero Changed Lines
The four new commits on `origin/m2/physics-world-model` intentionally keep the Python reference engine untouched and add an independent offline **Rust** implementation (`92` vendored crates under `m2-physics/vendor/`), Criterion benchmarks, Track B S8 particle-filter evaluation, conformance scripts, and docs:

| Source Commit | Tag | Files Changed (excl. `vendor/`) | Key Additions Verified Present in `HEAD` |
| --- | --- | ---: | --- |
| `6ed0144` | `m2-v0.1` | 15 (`+2799/-5`) | `m2-physics/rust/engine/` (S5 CLI + `audit.rs` + `rng.rs` + `rollout.rs` bench), `m2-physics/.cargo/config.toml`, `m2-physics/tests/rust_seed_conformance.py`, `results/rust_engine_benchmark.md` (`55.113 ms/rollout`), `.gitignore` Rust rules |
| `2b4c3c2` | `m2-v0.2` | 14 (`+2647/-3`) | `m2-physics/rust/planner/` (S6 16-neighbor arrival-field ensemble planner + `arrival_fields.rs` bench), `m2-physics/tests/planner_conformance.py`, `results/planner_benchmark.md` (`127.35 ms/run`) |
| `c68161a` | — | 9 (`+1636/-3`) | `m2-physics/rust/filter/` (S7 delayed-observation particle filter + `tests/filter.rs`) |
| `0b62d78` | `m2-v1.0` | 10 (`+1301/-5`) | `m2-physics/rust/filter/src/bin/track_b.rs`, `m2-physics/simulation/track_b_config.json`, `m2-physics/results/track_b/{metrics.csv,summary.csv,report.md}` |

## 2. Root-Cause Diagnosis of Track B S8 Findings (`summary.csv` & `lib.rs`)

From `m2-physics/simulation/track_b_config.json` (`16×16` grid, `6` ticks, `ensemble_members = 16`, `observation_sigma_active_fraction = 0.15`, `resample_threshold_fraction = 0.5`, noiseless exact block-average observations):

1. **Single-particle collapse (`ESS ≈ 1`):** In settings `0` (`2×2, 0m, 0% gap`) and `2` (`2×2, 10m, 0% gap`), `ess_min_fraction_mean` is **`0.062505`** and **`0.062540`** — literally **`1 / 16 = 0.0625`**! `12/12` runs trigger `ESS < 0.1` and systematic resampling runs on **all `5/5` ticks** (`resampling_events_mean = 5.0`) with **zero particle rejuvenation/jittering**.
2. **Arrival-threshold penalty drives worse MAE in `8/8` settings (`6.685` vs `5.990 min`):** `m2-physics/rust/filter/src/lib.rs` records `arrival_min = time` only when weighted probability crosses `>= 0.5`, and `track_b` imputes unreached truth cells at `70 min`. Collapsed ensembles miss **~2× more truth-reached cells** (`0.1021` in setting 0 and `0.1141` in setting 4 vs `0.0544` for `no_assimilation`), directly worsening arrival MAE even while improving active-mask overlap (`IoU 0.834 vs 0.797`, `Brier 0.0437 vs 0.0471`, `ECE 0.0406 vs 0.0439`).
3. **Decision:** Preserved in full under `newly_integrated_m2_rust_and_track_b` without promoting over the Python reference or suppressing negative results.
4. **Local Verification Limit:** `cargo`/`rustc`, WSL distros, and Docker are absent on this Windows host; Rust tests/benchmarks require Linux CI (`cargo test --offline --locked`). Python `m2-physics/tests/` passes **`19/19 OK`**.
