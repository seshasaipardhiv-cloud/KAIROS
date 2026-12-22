# m3-decision — Status, Audit & Verification Report

> **Branch:** `m3/witness-core` (pushed to `origin/m3/witness-core`; PR review pending Member 4).
> **Evidence scope:** All runtime results below are tagged `simulated` or `derived` on standalone stub engines/scenarios — **never** `observed`.
> **Nothing outside `m3-decision/` was modified.**
> **Truthfulness policy:** Every number below is freshly measured against the current code. Unfavorable comparisons, bugs found, and unresolved limitations are reported plainly.

## 1. Completed Stages (S1–S9)

| Stage | Milestone Tag | Status | Key Deliverables |
| --- | --- | --- | --- |
| S1 | `m3-v0.1` | **DONE** | `witness_m3/stubs/engine.py` (`StubEngine`), `witness_m3/stubs/arrival.py` (`StubArrivalFields`), provisional contract & JSON schemas in `schemas/`. |
| S2 | `m3-v0.1` | **DONE** | `configs/units.yaml`, `witness_m3/units.py` (6-state FSM + tactical `withdraw()`), `witness_m3/pathing.py` (cost raster, impassable slope/barrier/fire avoidance, Dijkstra, two-phase `ReservationTable`). |
| S3 | `m3-v0.1` | **DONE** | `witness_m3/baselines.py` (`B0_none`, `B1_nearest`, `B2_static_perimeter`, `B2_random_perimeter`, `B3_heuristic`), `witness_m3/simulator.py`, `witness_m3/metrics.py`, `results/baselines_small.json`. |
| S4 | `m3-v0.2` | **DONE** | `rust/cut/` (`witness-cut` lib + offline CLI): dual-graph shortest cycle, planar Dinic min-cut, barrier/boundary anchors, iterative time feasibility, explicit partial-line fallback, Python bridge `witness_m3/cut_bridge.py`. |
| S5 | `m3-v0.2` | **DONE** | `julia/oracle/` (JuMP 1.33.0 + HiGHS 1.29.1 exact MIP + LP dual exporter + independent solution verifier), `results/oracle_gap.md`, `results/oracle_gap_summary.json`, `fixtures/oracle_duals_sample.json`. |
| S6 | `m3-v0.2` | **DONE** | `configs/safety.yaml`, `witness_m3/safety.py` (CVaR tail scorer, Byram intensity gate `[VERIFY]` ~346 / ~1730 kW/m, margin-of-safety rule). **Simulator rules only — NOT real-world safety certification.** |
| S7 | `m3-v0.3` | **DONE** | `witness_m3/assignment.py` (Hungarian + LP dual prices), `witness_m3/observe.py` (EVOI decision-regret reduction), `witness_m3/replan.py` (all 5 triggers), `witness_m3/policy.py` (toggles, tactical `WITHDRAW`, `from_yaml`). |
| S8 | `m3-v0.3` | **DONE** | `rust/cut/src/state_model.rs` + `rust/cut/tests/invariants_prop.rs`: **proptest** fuzzing + **Kani 0.68.0 / CBMC 6.11.0** bounded proofs. |
| S9 | `m3-v0.3` | **DONE** | `witness_m3/tuning.py` (7-parameter DE fallback; optional `cma`), strictly disjoint seeds, frozen `configs/tuned_policy.yaml`, `results/tuning_log.json`, `results/eval_summary.json`, leak-check test. |
| S10 | `m3-v1.0` | **PAUSED** | Blocked: `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` are **not** on `main` yet. Per instructions, S10 has not been started. |

## 2. Independent Audit — Real Bugs Found & Fixed

1. **CRITICAL — `rust/cut/src/lib.rs` (`shortest_dual_cycle_around_cell`):** Replaced bitwise XOR `v0 ^ flip` (broken whenever `(rows+1)*(cols+1)` is not a power of 2) with explicit layer indexing; verified by `proptest` across `2..=6 × 2..=6` grids.
2. **HIGH — `ReservationTable` collision:** Fixed a real `RuntimeError: Reservation violation at step 11: uav_1 and doz_1 on (12, 6)` using two-phase `_pre_tick_units` + `occupied_cells` guarding in `next_step_toward` and checked `reserve()` return values.
3. **HIGH — False `new_ignition` replanning:** Fixed `replan.py` to detect genuine disconnected ignitions via 8-connected components of `(BURNING | BURNED)` scar masks instead of stale `burning_mask` dilation.
4. **HIGH — Byram gate bypassed on `BUILD_LINE`:** Fixed `policy.py` to check max intensity across target cell + 8 neighbors (`_local_fireline_intensity`).
5. **HIGH — No tactical safety retreat:** Added `Unit.withdraw()` and `WITHDRAW` retreat logic in `policy.py` when ground crews face extreme Byram intensity (`>= 1730 kW/m`), imminent `p20` overrun, or empty capacity near active fire. Reduced crew losses from `3/3` to `1/3` on `scenario_small.yaml` (`WITNESS_full`) and `3/3` to `2/3` on `scenario_ablation.yaml` (`WITNESS_tuned`).
6. **MEDIUM — Ground barrier traversal & exact replay:** Blocked `BARRIER` cells for ground units (aerial scouts pass freely), simplified `is_aerial` check, and added full `run_episode` `Actions.json` exact-replay test.
7. **MEDIUM — Oracle dual export & independent verifier:** Fixed `edge_duals` in `oracle.jl` to sum both inequality duals via `edge_cons_map`. Added independent BFS fire/asset/exterior separation + cost + global-time verifier in `run_oracle_gap.jl` (`rust_inv=0 / oracle_inv=0`).
8. **MEDIUM — Kani proof generalization:** Generalized all unit fields in `prove_cooldown_respected_and_capacity_nonnegative` and `prove_no_double_tasking` to fully symbolic inputs.
9. **LOW — Fixture determinism & YAML loader:** Added `deterministic_content_sha256` (excluding wall-clock `runtime_ms`) to `fixtures/manifest.json`, added `WitnessPolicy.from_yaml`, improved EVOI candidate-line separation, and added `scenario_ablation.yaml` + `scenario_containable.yaml`.
10. **SECOND-PASS DEEP AUDIT (P0/P1/P2 fixes across Rust, Kani, Julia, Contract v0.1, Policy, Safety, Units, Pathing):**
    - **`R-01` (P0):** Removed the `max_iters = edges.len().min(64) + 1` cap in `rust/cut/src/lib.rs` (now `edges.len() + 1`). Verified on 10×10 (> 65 iters) and expanded `run_oracle_gap.jl` to `3×3..8×8` grids (`|E|` up to 144).
    - **`R-02`/`R-03` (P1):** Partial-line fallback now always uses the unconstrained min-cut and selects a **jointly** time-feasible prefix; added full `validate_instance` / `try_solve_containment_cut` (rejecting short arrays, `NaN`, negatives, invalid margins, OOB coords), dynamic `inf_cap`, `fire == asset` `+0.0` handling, `fire == barrier` suppression, `f64::total_cmp`, clean exit code `2` in `main.rs`, and consistent `<=` feasibility semantics.
    - **`P-01`–`P-04` (P0):** Fixed `st.time_s` time-base mismatch when calling `build_cut_instance`; added exhausted-unit depot refill dispatch in `WitnessPolicy`; fixed `cvar_weight` to scale strictly the tail-risk premium (`mean + cvar_weight * (cvar - mean)`); made `check_margin_of_safety` fail closed on `NaN`/`-inf` (plus `NaN` guards in `compute_cvar`/`byram_regime` and empty-line breach handling).
    - **`P-05`–`P-13` (P1):** Ran `_pre_tick_units` before `evaluate_replan_triggers` (zero 1-step `unit_loss` lag); filtered imminent `p20` out of `BUILD_LINE` tasks; disallowed `dist == 0` self-barrier `BUILD_LINE` in `_act_toward_target`; blocked ground multi-cell tunneling in `next_step_toward` (with `allow_overfly=True` for aerial); ranked burning cells downwind before slicing; kept non-anchor exterior edges in `extract_line_target_cells`; excluded `BURNED` scars from `_compute_obs_residual`; passed `step_idx` and fire-distance safety check into `_choose_retreat_cell`; added idle dummy columns to `assign_units_hungarian` to skip net-negative tasks.
    - **`C-01`–`C-05` & `S-01` (P1):** Mapped static barriers to `CONTRACT_STATE_NON_BURNABLE (4)` and built lines to `CONTAINED (3)`; required `amount > 0` threshold in `contract_engine.direct_attack` and separated `drop` moist/suppression; rejected float/`NaN` masks in `apply_observation_mask`; hardened all `validate_contract_*` + `Trace.validate()` + `ArrivalFields.validate()` + `canonical_json(allow_nan=False)`; guarded delayed OOB ignitions; fixed `StubArrivalFields` to never resurrect phantom fires on all-`BURNED` states and propagate perturbations into `wind_events`.
    - **`K-01`/`K-02` & `J-01`/`J-02` (P1):** Blocked `StartRefill` cooldown bypass and fixed `Tick`/`Suppress`/`BuildLine` mode checks in `state_model.rs` with strengthened Kani proofs (`3/3`, `0` failures) and `proptest` (`11/11` Rust tests); removed tautological `max_possible_cost` `budget_con` in `oracle.jl`, set `mip_rel_gap = 0.0`, separated flow vs time duals, deduplicated/bounds-checked constraints, and tightened `run_oracle_gap.jl` verifier (duplicates, unknown IDs, signed negative gaps, non-zero exit).
    - Added 21 regression tests in `tests/test_audit_regressions.py` (`61/61` Python tests passing) and `withdraw_actions` in `metrics.py` so every table column matches `results/comparison_all.json`.
11. **THIRD-PASS FULL-BRANCH AUDIT (`B-01`–`B-37` across Rust, Julia, Python, schemas, and docs):**
    - **`B-01` (P0):** Fixed `edge_cost_and_p20` in both `rust/cut/src/lib.rs` and `julia/oracle/src/oracle.jl` so dual edges separating an active fire cell (`p20 = 0.0`) from an unburned cell use the **unburned side's `p20`** instead of poisoning every fire-border edge to `0.0`.
    - **`B-02` (P0):** Sealed diagonal L-bend corners in `cut_bridge.extract_line_target_cells` (`close_diagonals=True`) and excluded protected `asset` cells so extracted lines block 8-connected fire spread without bulldozing assets.
    - **`B-03` (P0):** Shifted future `wind_events` by `-step_idx`, dropped elapsed events, and clamped remaining `horizon_steps` in `StubArrivalFields.generate` (plus `current_state.shape` validation).
    - **`B-04` (P0):** Replaced `rem_pos: set` with multiset `pos_counts` (`_build_pos_counts` / `_pop_pos`) in `baselines.py` so duplicate start cells never crash `B1`/`B2`/`B3` with `Reservation violation`.
    - **`B-05`–`B-16` (P1):** Blocked intermediate `reservations` tunneling in `pathing.py`; enforced `observe_radius_cells` transit-before-sensing in `policy.py`; added 8-connected bypass & pre-completion asset-hit checks in `safety.py`/`observe.py` (plus 8-connected `asset_buffer` in EVOI); skipped `BARRIER` cells in `_compute_obs_residual`; kept `af_rel` time bases consistent across `p20`/`p50`/`p80`/`members`, used builder-based `cell_build_time_s`/`travel_s`, and routed `policy.py` margins through `check_margin_of_safety()`; blocked off-depot refill when `depots == []`; separated positive LP value duals from `contention_penalties` and wired Dijkstra `cost_rasters` into `assign_units_hungarian`; counted bulldozed assets as lost in `metrics.py`; added `withdraw_actions` to `schemas/metrics.schema.json` & `PROVISIONAL_CONTRACT_v0.1.md`; tightened `contract_v01.py` with `_is_real_number` (rejecting `bool`/`str`/`None`), `slope_rad >= 0`, `native_res_m > 0`, and moved `EpisodeResult` import under `TYPE_CHECKING` to break the circular import; fixed `REPORT.md` table claims.
    - **`B-17`–`B-37` (P2/P3):** Fixed `compute_cvar` extreme-`alpha` clamp; guarded `Unit.withdraw()` on `LOST`; added explicit `is_aerial` to `units.yaml`/`UnitSpec`; hardened `validate_scenario`, `build_slope_raster` (`np.maximum`), `Trace.validate()` (fuel/barrier monotonicity), `ArrivalFields.validate()` (non-negative + `members`), `contract_engine.init` shape/weather checks + `drop` skip on `NON_BURNABLE`/`BURNED`, `StubEngine` shared intensity helper + counter-based RNG, `rust/cut` `0×0` rejection + `FLOW_EPS` + CLI arg/BOM guards + `state_model.rs` stuck-mode recovery, `oracle.jl` `_validate_instance` + consistent non-optimal dict schema, `run_oracle_gap.jl` stress coverage (`p20=0`, `p20=null`, `margin>0`) + exact `FEAS_EPS` + non-zero exit on disagreements; re-tuned `configs/tuned_policy.yaml` on `scenario_containable.yaml`.
    - Added regression tests covering `B-01`–`B-34` (`66/66` Python, `14/14` Rust, `3/3` Kani / `0/49` failed, `2,000/2,000` Julia oracle gap with `0` disagreements).

## 3. Measured Results (Offline, Deterministic, Current Code)

### `configs/scenario_small.yaml` (20×20, `dt_s=60`, `seed=101`, asset value `160.0` — fast overrun)

| Policy | Burned | Lost | Saved | Lines | Supp | Obs | Withdraw | Units Lost | Replans | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 0 | 3 | 0 | 25.2 |
| `B1_nearest` | 325 | 160.0 | 0.0 | 0 | 3 | 0 | 0 | 3 | 0 | 27.0 |
| `B2_static_perimeter` | **315** | 160.0 | 0.0 | 4 | 0 | 0 | 0 | 3 | 0 | 26.3 |
| `B2_random_perimeter` | 323 | 160.0 | 0.0 | 2 | 0 | 0 | 0 | 3 | 0 | 26.3 |
| `B3_heuristic` | 319 | 160.0 | 0.0 | 3 | 2 | 0 | 0 | 3 | 0 | 33.8 |
| `WITNESS_full` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 10 | **1** | 2 | 647.9 |
| `WITNESS_no_obs` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 10 | **1** | 2 | 641.8 |
| `WITNESS_no_prices` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 10 | **1** | 2 | 682.9 |
| `WITNESS_no_cvar` | 325 | 160.0 | 0.0 | 0 | 0 | 0 | 10 | **1** | 2 | 663.5 |
| `WITNESS_tuned` | 322 | 160.0 | 0.0 | 1 | 0 | 0 | 0 | 3 | 4 | 934.1 |

### `configs/scenario_containable.yaml` (16×16, `dt_s=60`, `seed=303`, asset value `180.0` — balanced)

| Policy | Burned | Lost | Saved | Lines | Supp | Obs | Withdraw | Units Lost | Replans | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 101 | 120.0 | 60.0 | 0 | 0 | 0 | 0 | 3 | 0 | 12.1 |
| `B1_nearest` | **1** | **0.0** | **180.0** | 0 | 1 | 0 | 0 | **0** | 0 | 6.6 |
| `B2_static_perimeter` | 80 | **0.0** | **180.0** | 7 | 0 | 0 | 0 | **0** | 0 | 16.8 |
| `B2_random_perimeter` | 95 | 120.0 | 60.0 | 3 | 0 | 0 | 0 | 1 | 0 | 17.5 |
| `B3_heuristic` | 98 | **0.0** | **180.0** | 2 | 0 | 0 | 0 | 1 | 0 | 18.9 |
| `WITNESS_full` | 84 | **0.0** | **180.0** | 3 | 2 | 0 | 10 | 2 | 2 | 390.6 |
| `WITNESS_no_obs` | 84 | **0.0** | **180.0** | 3 | 2 | 0 | 10 | 2 | 2 | 409.8 |
| `WITNESS_no_prices` | 84 | **0.0** | **180.0** | 3 | 2 | 0 | 10 | 2 | 2 | 397.4 |
| `WITNESS_no_cvar` | 90 | **0.0** | **180.0** | 3 | 2 | 0 | 9 | 2 | 2 | 486.1 |
| `WITNESS_tuned` | 85 | **0.0** | **180.0** | 3 | 2 | 0 | 3 | 2 | 2 | 365.2 |

### `configs/scenario_ablation.yaml` (22×22, `dt_s=60`, `seed=404`, asset value `380.0` — contested dual ignition)

| Policy | Burned | Lost | Saved | Lines | Supp | Obs | Withdraw | Units Lost | Replans | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 307 | 380.0 | 0.0 | 0 | 0 | 0 | 0 | 3 | 0 | 24.0 |
| `B1_nearest` | 307 | 380.0 | 0.0 | 0 | 2 | 0 | 0 | 3 | 0 | 26.5 |
| `B2_static_perimeter` | **295** | 380.0 | 0.0 | 8 | 0 | 0 | 0 | **2** | 0 | 26.6 |
| `B2_random_perimeter` | 305 | 380.0 | 0.0 | 2 | 0 | 0 | 0 | 3 | 0 | 31.4 |
| `B3_heuristic` | 303 | 380.0 | 0.0 | 3 | 0 | 0 | 0 | **2** | 0 | 38.5 |
| `WITNESS_full` | 305 | 380.0 | 0.0 | 2 | 1 | 0 | 1 | 3 | 4 | 1073.5 |
| `WITNESS_no_obs` | 305 | 380.0 | 0.0 | 2 | 1 | 0 | 1 | 3 | 4 | 1088.5 |
| `WITNESS_no_prices` | 305 | 380.0 | 0.0 | 2 | 1 | 0 | 1 | 3 | 4 | 1086.7 |
| `WITNESS_no_cvar` | 305 | 380.0 | 0.0 | 2 | 1 | 0 | 1 | 3 | 4 | 1109.2 |
| `WITNESS_tuned` | 307 | 380.0 | 0.0 | 1 | 0 | 0 | 6 | **2** | 3 | 841.4 |

Full JSON including every `withdraw_actions` field: [results/comparison_all.json](results/comparison_all.json).

### S5 Exact Oracle Gap (`results/oracle_gap.md`, 2,000 random `3×3..8×8` instances, `seed=20261219`, including `p20=0.0` fire cells, `p20=null`, and `safety_margin_fraction > 0`)

- Both feasible: **1,284** | Both infeasible: **716** | Feasibility disagreements: **0**
- Independent verifier failures (cost + BFS fire/asset/exterior separation + global time bound + duplicate/unknown IDs): **`rust_inv=0` / `oracle_inv=0`**
- Flagged above 0.01% relative gap threshold: **0**
- Relative gap — median: **`0.0`**, p95: **`1.66e-16`**, worst: **`2.38e-16`** (floating-point precision)
- Measured runtime — Rust batch: **`0.1884 s`** | Julia/JuMP+HiGHS (`mip_rel_gap=0.0`): **`30.5781 s`**

### S9 Tuning Harness (`scipy_differential_evolution`, 7 params, disjoint seeds, `scenario_containable.yaml`)

- Tuning seeds: `[1001, 1002, 1003, 1004]` — best mean loss: **`89.0`**
- Held-out evaluation seeds (disjoint): `[9001, 9002, 9003, 9004]` — mean loss: **`90.75`**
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

## 5. Honest Remaining Limitations (Blocked Outside `m3-decision/` or Requires More Physics)

1. **S10 (`julia/engine`) is paused** until `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` land on `main` (checked `origin/main` at `27dd0bd` — only the scaffold exists in `m2-physics/`).
2. **`contracts/CONTRACT_v0.1.md` is now merged & conformed** (`27dd0bd`): exact adapters & validators exist in `witness_m3/contract_v01.py` and `witness_m3/stubs/contract_engine.py`, verified by `test_contract_v01_adapter.py` and `test_conformance.py`.
3. **Byram thresholds (`346` / `1730` kW/m `[VERIFY]`)** require primary-source citation verification before operational/external claims.
4. **Stub physics & baseline ranking:** In `m3-decision/results/comparison_all.json`, `B2_static_perimeter` burns fewer total cells than `WITNESS` across all three synthetic scenarios (`ablation`: `295` vs `305–307`; `containable`: `80` vs `84–85`; `small`: `315` vs `322–325`). On `scenario_ablation.yaml`, `WITNESS_tuned` ties `B2_static_perimeter` on crew loss (`2/3` lost; `WITNESS_full` loses `3/3`); on `scenario_small.yaml`, `WITNESS_full` loses fewer crews (`1/3` vs `3/3`). `observe_actions = 0` across **all** scenarios and policies in `comparison_all.json` (only `withdraw_actions` triggered: `1–10`). Re-tune `configs/tuned_policy.yaml` on M2's real physics engine at integration.
5. **CI workflow (`.github/workflows/ci.yml`)** is outside `m3-decision/` and currently lacks `pip install -r m3-decision/requirements.txt`, Rust, and Julia.
6. **Optional `cma` package** is not installed locally; S9 automatically uses `scipy.optimize.differential_evolution`.
