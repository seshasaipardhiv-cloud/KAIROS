# m3-decision — Status, Audit & Verification Report

> **Branch:** `m3/witness-core` (local only — **not pushed yet** pending Member 3 review).
> **Evidence scope:** All runtime results below are tagged `simulated` or `derived` on standalone stub engines/scenarios — **never** `observed`.
> **Nothing outside `m3-decision/` was modified.**
> **Truthfulness policy:** Every number below is freshly measured against the current code. Unfavorable comparisons, bugs found, and unresolved limitations are reported plainly.

## 1. Completed Stages (S1–S9)

| Stage | Milestone Tag | Status | Key Deliverables |
| --- | --- | --- | --- |
| S1 | `m3-v0.1` | **DONE** | `witness_m3/stubs/engine.py` (`StubEngine`), `witness_m3/stubs/arrival.py` (`StubArrivalFields`), provisional contract & JSON schemas in `schemas/`. |
| S2 | `m3-v0.1` | **DONE** | `configs/units.yaml`, `witness_m3/units.py` (6-state FSM), `witness_m3/pathing.py` (cost raster, impassable slope/barrier/fire avoidance, Dijkstra, two-phase `ReservationTable`). |
| S3 | `m3-v0.1` | **DONE** | `witness_m3/baselines.py` (`B0_none`, `B1_nearest`, `B2_static_perimeter`, `B2_random_perimeter`, `B3_heuristic`), `witness_m3/simulator.py`, `witness_m3/metrics.py`, `results/baselines_small.json`. |
| S4 | `m3-v0.2` | **DONE** | `rust/cut/` (`witness-cut` lib + offline CLI): dual-graph shortest cycle, planar Dinic min-cut, barrier/boundary anchors, iterative time feasibility, explicit partial-line fallback, Python bridge `witness_m3/cut_bridge.py`. |
| S5 | `m3-v0.2` | **DONE** | `julia/oracle/` (JuMP 1.33.0 + HiGHS 1.29.1 exact MIP + LP dual exporter + independent solution verifier), `results/oracle_gap.md`, `results/oracle_gap_summary.json`, `fixtures/oracle_duals_sample.json`. |
| S6 | `m3-v0.2` | **DONE** | `configs/safety.yaml`, `witness_m3/safety.py` (CVaR tail scorer, Byram intensity gate `[VERIFY]` ~346 / ~1730 kW/m, margin-of-safety rule). **Simulator rules only — NOT real-world safety certification.** |
| S7 | `m3-v0.3` | **DONE** | `witness_m3/assignment.py` (Hungarian + LP dual prices), `witness_m3/observe.py` (EVOI decision-regret reduction), `witness_m3/replan.py` (all 5 triggers), `witness_m3/policy.py` (`use_dual_prices`, `use_observe`, `use_cvar` toggles, `from_yaml`). |
| S8 | `m3-v0.3` | **DONE** | `rust/cut/src/state_model.rs` + `rust/cut/tests/invariants_prop.rs`: **proptest** fuzzing + **Kani 0.68.0 / CBMC 6.11.0** bounded proofs. |
| S9 | `m3-v0.3` | **DONE** | `witness_m3/tuning.py` (7-parameter DE fallback; optional `cma`), strictly disjoint seeds, frozen `configs/tuned_policy.yaml`, `results/tuning_log.json`, `results/eval_summary.json`, leak-check test. |
| S10 | `m3-v1.0` | **PAUSED** | Blocked: `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` are **not** on `main` yet. Per instructions, S10 has not been started. |

## 2. Independent Audit — Real Bugs Found & Fixed

During full end-to-end verification, **8 concrete defects** were caught and fixed:

1. **CRITICAL — `rust/cut/src/lib.rs` (`shortest_dual_cycle_around_cell`):** Used bitwise XOR `v0 ^ flip` to jump between the two parity layers, which silently corrupted vertex indices on every grid where `(rows + 1) * (cols + 1)` is not a power of 2 (it only passed `3×3` because `16` is a power of 2). **Fixed** with explicit layer indexing (`u0`/`v0`/`u1`/`v1`) and covered by new `proptest` property `prop_dual_cycle_matches_mincut_non_power_of_two_grids` over `2..=6 × 2..=6` grids.
2. **HIGH — `witness_m3/baselines.py` & `policy.py` (`ReservationTable`):** Discovered a real `RuntimeError: Reservation violation at step 11: uav_1 and doz_1 on (12, 6)` on `scenario_containable.yaml` because moving units could step onto a stationary unit's unreserved cell before that unit ran `tick_status`. **Fixed** with a two-phase `_pre_tick_units` + `occupied_cells` guard inside `next_step_toward` and checked `reserve()` return values.
3. **HIGH — `witness_m3/replan.py` (`new_ignition` trigger):** Compared `current_burning` against a 1-cell dilation of a stale `burning_mask`, falsely firing `new_ignition` every 2–3 steps on normal continuous fire growth (inflating `replan_count` to `9` on `scenario_small.yaml` and `14` on `scenario_medium.yaml`). **Fixed** using 8-connected components of `(BURNING | BURNED)` scar masks; `replan_count` dropped to `2` genuine triggers on `scenario_small.yaml`. Added regression test in `tests/test_s7_assignment_observe_replan.py`.
4. **HIGH — `witness_m3/policy.py` (Byram gate on `BUILD_LINE`):** Evaluated `intensity_kw_m[cell]` on `UNBURNED` cells (always `0.0`), silently bypassing the Byram gate for line construction. **Fixed** with `_local_fireline_intensity` taking the max intensity across the target cell and its 8 neighbors.
5. **MEDIUM — `witness_m3/pathing.py` & `witness_m3/units.py`:** Replaced a no-op `pass` for barriers with explicit `BARRIER` blocking for ground units (aerial scouts `max_slope_deg >= 89` fly over freely) and simplified aerial `LOST` logic. Added regression test + full `run_episode` `Actions.json` exact-replay test in `tests/test_s2_units_pathing.py`.
6. **MEDIUM — `julia/oracle/src/oracle.jl` & `run_oracle_gap.jl`:** `edge_duals` previously dropped the reverse inequality (`x[b] - x[a]`) duals; **fixed** via `edge_cons_map` summing both duals per edge. Added an **independent BFS + cost + time verifier** inside `run_oracle_gap.jl` checking every feasible solution from both Rust and Julia.
7. **MEDIUM — `rust/cut/src/state_model.rs` (Kani proofs):** `prove_cooldown_respected_and_capacity_nonnegative` and `prove_no_double_tasking` previously fixed some fields (`active_task: None`, `mode: Moving`, `capacity: 5`). **Generalized** all fields to fully symbolic inputs (with `cap <= max_cap` well-formedness assumption).
8. **LOW — `fixtures/generate_fixtures.py` & `witness_m3/policy.py`:** Added `deterministic_content_sha256` (stripping wall-clock `runtime_ms`) to `fixtures/manifest.json`, added `WitnessPolicy.from_yaml`, improved EVOI candidate-line separation in `policy.py`, and re-ran S9 tuning + comparisons on the fixed codebase.

## 3. Measured Results (Offline, Deterministic, Post-Fix)

### Baseline vs. WITNESS — `configs/scenario_small.yaml` (20×20, `dt_s=60`, `seed=101`, total asset value `160.0`)

Fast-overrun synthetic scenario (`base_spread_mps=0.25`, `wind=3.5 m/s`, 3 ground units):

| Policy | Burned Cells | Asset Lost | Asset Saved | Lines | Supp | Obs | Units Lost | Replans | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 3 | 0 | 24.0 |
| `B1_nearest` | 319 | 160.0 | 0.0 | 0 | 3 | 0 | 3 | 0 | 26.0 |
| `B2_static_perimeter` | **296** | 160.0 | 0.0 | 6 | 0 | 0 | 3 | 0 | 23.7 |
| `B2_random_perimeter` | 321 | 160.0 | 0.0 | 2 | 0 | 0 | 3 | 0 | 25.2 |
| `B3_heuristic` | 319 | 160.0 | 0.0 | 3 | 2 | 0 | 3 | 0 | 32.6 |
| `WITNESS_full` | 320 | 160.0 | 0.0 | 1 | 0 | 0 | 3 | 2 | 509.4 |
| `WITNESS_no_prices` | 320 | 160.0 | 0.0 | 1 | 0 | 0 | 3 | 2 | 497.5 |
| `WITNESS_no_obs` | 320 | 160.0 | 0.0 | 1 | 0 | 0 | 3 | 2 | 505.6 |
| `WITNESS_no_cvar` | 320 | 160.0 | 0.0 | 1 | 0 | 0 | 3 | 2 | 515.6 |
| `WITNESS_tuned` | 318 | 160.0 | 0.0 | 2 | 0 | 0 | 3 | 3 | 691.5 |

### Baseline vs. WITNESS — `configs/scenario_containable.yaml` (16×16, `dt_s=60`, `seed=303`, total asset value `180.0`)

Balanced synthetic scenario where containment is physically feasible (`base_spread_mps=0.12`, `wind=2.0 m/s`):

| Policy | Burned Cells | Asset Lost | Asset Saved | Lines | Supp | Obs | Units Lost | Replans | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 83 | 120.0 | 60.0 | 0 | 0 | 0 | 3 | 0 | 10.7 |
| `B1_nearest` | **1** | **0.0** | **180.0** | 0 | 1 | 0 | **0** | 0 | 7.1 |
| `B2_static_perimeter` | 60 | 0.0 | 180.0 | 12 | 0 | 0 | 1 | 0 | 14.3 |
| `B2_random_perimeter` | 79 | 120.0 | 60.0 | 7 | 0 | 0 | 2 | 0 | 16.6 |
| `B3_heuristic` | 71 | 0.0 | 180.0 | 2 | 2 | 0 | 3 | 0 | 16.2 |
| `WITNESS_full` | **1** | **0.0** | **180.0** | 4 | 0 | 0 | **0** | 1 | 136.1 |
| `WITNESS_no_prices` | **1** | **0.0** | **180.0** | 4 | 0 | 0 | **0** | 1 | 138.8 |
| `WITNESS_no_obs` | **1** | **0.0** | **180.0** | 4 | 0 | 0 | **0** | 1 | 132.1 |
| `WITNESS_no_cvar` | **1** | **0.0** | **180.0** | 4 | 0 | 0 | **0** | 1 | 133.9 |
| `WITNESS_tuned` | **1** | **0.0** | **180.0** | 4 | 0 | 0 | **0** | 1 | 137.0 |

Machine-readable output saved in [results/comparison_all.json](results/comparison_all.json).

### S5 Exact Oracle Gap (`results/oracle_gap.md`, 2,000 random small instances, `seed=20261219`)

- Both feasible: **1,437** | Both infeasible: **563** | Feasibility disagreements: **0**
- Independent verifier failures (cost + BFS fire/asset/exterior separation + global time bound): **`rust_inv=0` / `oracle_inv=0`**
- Flagged above 0.01% relative gap threshold: **0**
- Relative gap — median: **`0.0`**, p95: **`1.16e-16`**, worst: **`2.55e-16`** (floating-point precision)
- Why 0 gap: for the coupled bottleneck constraint `travel + Σ cost·y + egress <= min_{e in cut} p20[e]`, monotone pruning of the tightest offending edge cannot discard any edge belonging to an optimal feasible cut of equal or higher cost.

### S9 Tuning Harness (`scipy_differential_evolution`, 7 params, disjoint seeds, post-fix)

- Tuning seeds: `[1001, 1002, 1003, 1004]` — 14 evaluations — best mean loss: **`1118.25`**
- Held-out evaluation seeds (disjoint): `[9001, 9002, 9003, 9004]` — mean loss: **`1120.25`**
- Disjointness verified automatically by `tests/test_s9_tuning_disjoint.py` and `tests/test_conformance.py`.

## 4. Verified vs. Fuzzed Invariants (S8)

**Scope disclaimer:** Proofs and property tests verify the **canonical Rust state-transition model** (`rust/cut/src/state_model.rs`) mirroring `schemas/PROVISIONAL_CONTRACT_v0.1.md`, **NOT** M2's full physics PDE solver.

| Invariant | Kani Bounded Proof (CBMC 6.11.0) | `proptest` Fuzzing | Python Runtime Checks |
| --- | --- | --- | --- |
| No reburn (once `Burned`, stays `Burned`) | **Proven** (unwind 6, 5 symbolic steps) | Fuzzed (1..60 random events) | Enforced in `Trace.validate()` |
| Fuel nonnegative (`fuel_milli >= 0`, monotone) | **Proven** (unwind 6, `u32` + `saturating_sub`) | Fuzzed (1..60 random events) | Enforced in `Trace.validate()` |
| Capacity nonnegative (`0 <= cap <= max_cap`) | **Proven** (fully symbolic unit state) | Fuzzed (1..80 random actions) | Enforced in `Unit.check_invariants()` |
| Cooldown respected (blocks suppress/build_line) | **Proven** (fully symbolic `cd_rem > 0`) | Fuzzed (1..80 random actions) | Enforced in `Unit.suppress()` / `build_line()` |
| No double-tasking (`Assign` rejected if busy) | **Proven** (fully symbolic unit state + `Some(task_a)`) | Fuzzed (1..80 random actions) | Enforced via two-phase `ReservationTable` |
| Dual cycle = primal min-cut (non-power-of-2 grids) | — | Fuzzed (`2..=6 × 2..=6` grids) | Verified vs Julia/JuMP on 2,000 instances |

## 5. Honest Limitations & Open Gaps

1. **Performance on fast-overrun scenario (`scenario_small.yaml`):** `B2_static_perimeter` burned fewer cells (`296`) than `WITNESS_full` (`320`) and `WITNESS_tuned` (`318`), and every policy lost all `160.0` asset value and all 3 ground units because the stub fire advances nearly 1 cell/step while ground crews have `cooldown_steps = 1..2` with no tactical retreat action when adjacent fire closes in during cooldown.
2. **Feature-toggle sensitivity not yet separated on these two seeds:** `WITNESS_full`, `WITNESS_no_prices`, `WITNESS_no_obs`, and `WITNESS_no_cvar` produced identical burned counts on both single-seed scenarios above (fast overrun in `scenario_small.yaml`; immediate 4-cell containment in `scenario_containable.yaml`). `obs=0` in both runs because EVOI did not exceed `observe_regret_threshold=0.15` before containment/overrun; unit tests prove each toggle and EVOI estimator work mathematically.
3. **Ratified Contract (`contracts/CONTRACT_v0.1.md`):** Still a blank frozen template. All schemas live provisionally in `m3-decision/schemas/PROVISIONAL_CONTRACT_v0.1.md` (`[ASSUMPTION]`).
4. **S10 Independent Julia Engine:** Waiting on `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` on `main`.
5. **Byram thresholds (`[VERIFY]`):** `346.0` and `1730.0 kW/m` in `configs/safety.yaml` require primary-source verification before external citation.
6. **Stub physics & unit specs (`[ASSUMPTION]`):** Test doubles only; re-tune `configs/tuned_policy.yaml` against M2's real engine at integration.
7. **CI workflow dependencies:** `.github/workflows/ci.yml` (outside `m3-decision/`, untouched) installs Python 3.11 without `requirements.txt`, Rust, or Julia.
8. **Optional `cma` package:** Not installed locally; S9 uses `scipy.optimize.differential_evolution` fallback.
9. **Binary fixtures (`*.npz`):** Gitignored by root `.gitignore`; generated offline via `make -C m3-decision fixtures`.
