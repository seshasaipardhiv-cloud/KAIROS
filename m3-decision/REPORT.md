# m3-decision — Status & Verification Report

> **Branch:** `m3/witness-core` (local only — **not pushed yet** per Member 3 instruction pending review).
> **Evidence scope:** All runtime results below are tagged `simulated` or `derived` on standalone stub engines/scenarios — **never** `observed`.
> **Nothing outside `m3-decision/` was modified.**

## 1. Completed Stages (S1–S9)

| Stage | Milestone Tag | Status | Key Deliverables |
| --- | --- | --- | --- |
| S1 | `m3-v0.1` | **DONE** | `witness_m3/stubs/engine.py` (`StubEngine`), `witness_m3/stubs/arrival.py` (`StubArrivalFields`), provisional contract & JSON schemas in `schemas/`. |
| S2 | `m3-v0.1` | **DONE** | `configs/units.yaml`, `witness_m3/units.py` (6-state FSM), `witness_m3/pathing.py` (cost raster, impassable slope/fire avoidance, Dijkstra, `ReservationTable`). |
| S3 | `m3-v0.1` | **DONE** | `witness_m3/baselines.py` (`B0_none`, `B1_nearest`, `B2_static_perimeter`, `B2_random_perimeter`, `B3_heuristic`), `witness_m3/simulator.py`, `witness_m3/metrics.py`, `results/baselines_small.json`. |
| S4 | `m3-v0.2` | **DONE** | `rust/cut/` (`witness-cut` library + offline CLI): dual-graph shortest cycle, planar Dinic min-cut, barrier/boundary anchors, iterative time feasibility, explicit partial-line fallback, Python bridge `witness_m3/cut_bridge.py`. |
| S5 | `m3-v0.2` | **DONE** | `julia/oracle/` (JuMP 1.33.0 + HiGHS 1.29.1 exact MIP + LP dual exporter), `results/oracle_gap.md`, `results/oracle_gap_summary.json`, `fixtures/oracle_duals_sample.json`. |
| S6 | `m3-v0.2` | **DONE** | `configs/safety.yaml`, `witness_m3/safety.py` (CVaR tail scorer, Byram intensity gate `[VERIFY]` ~346 / ~1730 kW/m, margin-of-safety rule). **Simulator rules only — NOT real-world safety certification.** |
| S7 | `m3-v0.3` | **DONE** | `witness_m3/assignment.py` (Hungarian + LP dual prices), `witness_m3/observe.py` (EVOI decision-regret reduction estimator), `witness_m3/replan.py` (all 5 triggers), `witness_m3/policy.py` (`use_dual_prices`, `use_observe`, `use_cvar` toggles). |
| S8 | `m3-v0.3` | **DONE** | `rust/cut/src/state_model.rs` + `rust/cut/tests/invariants_prop.rs`: **proptest** fuzzing + **Kani 0.68.0 / CBMC 6.11.0** bounded proofs. |
| S9 | `m3-v0.3` | **DONE** | `witness_m3/tuning.py` (7-parameter DE fallback; optional `cma`), strictly disjoint seeds, frozen `configs/tuned_policy.yaml`, `results/tuning_log.json`, `results/eval_summary.json`, leak-check test. |
| S10 | `m3-v1.0` | **PAUSED** | Blocked: `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` are **not** on `main` yet. Per instructions, S10 has not been started. |

## 2. Measured Results (Offline, Deterministic)

### S3 Baselines (`configs/scenario_small.yaml`, 20×20 grid, `dt_s=60`, `seed=101`, StubEngine)

| Policy | Burned Cells | Asset Value Lost | Line Cells Built | Suppressed | Runtime (measured) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B0_none` | 325 | 160.0 | 0 | 0 | 26.1 ms |
| `B1_nearest` | 323 | 160.0 | 0 | 2 | 24.1 ms |
| `B2_static_perimeter` | 295 | 160.0 | 6 | 0 | 26.6 ms |
| `B2_random_perimeter` | 321 | 160.0 | 2 | 0 | 25.6 ms |
| `B3_heuristic` | 319 | 160.0 | 3 | 2 | 31.4 ms |

### S5 Exact Oracle Gap (`results/oracle_gap.md`, 2,000 random small instances, `seed=20261219`)

- Both feasible: **1,437** | Both infeasible: **563** | Feasibility disagreements: **0**
- Flagged above 0.01% relative gap threshold: **0**
- Relative gap — median: **`0.0`**, p95: **`1.16e-16`**, worst: **`2.55e-16`** (floating-point precision)
- See [results/oracle_gap.md](results/oracle_gap.md) for full table and measured runtimes.

### S9 Tuning Harness (`scipy_differential_evolution`, 7 params, disjoint seeds)

- Tuning seeds: `[1001, 1002, 1003, 1004]` — 14 evaluations — best mean loss: **`1106.5`**
- Held-out evaluation seeds (disjoint): `[9001, 9002, 9003, 9004]` — mean loss: **`1108.25`**
- Disjointness verified automatically by `tests/test_s9_tuning_disjoint.py` and `tests/test_conformance.py`.

## 3. Verified vs. Fuzzed Invariants (S8)

**Scope disclaimer:** Proofs and property tests verify the **canonical Rust state-transition model** (`rust/cut/src/state_model.rs`) mirroring `schemas/PROVISIONAL_CONTRACT_v0.1.md`, **NOT** M2's full physics PDE solver.

| Invariant | Kani Bounded Proof (CBMC 6.11.0) | `proptest` Fuzzing | Python Runtime Checks |
| --- | --- | --- | --- |
| No reburn (once `Burned`, stays `Burned`) | **Proven** (unwind 6, 5 symbolic steps) | Fuzzed (1..60 random events) | Enforced in `Trace.validate()` |
| Fuel nonnegative (`fuel_milli >= 0`, monotone) | **Proven** (unwind 6, `u32` + `saturating_sub`) | Fuzzed (1..60 random events) | Enforced in `Trace.validate()` |
| Capacity nonnegative (`0 <= cap <= max_cap`) | **Proven** (symbolic initial state, all actions) | Fuzzed (1..80 random actions) | Enforced in `Unit.check_invariants()` |
| Cooldown respected (blocks suppress/build_line) | **Proven** (symbolic `cd_rem > 0` rejected) | Fuzzed (1..80 random actions) | Enforced in `Unit.suppress()` / `build_line()` |
| No double-tasking (`Assign` rejected if busy) | **Proven** (symbolic `task_a`, `task_b`) | Fuzzed (1..80 random actions) | Enforced via `ReservationTable` + per-step claim sets |

## 4. Known Gaps, `[VERIFY]`, and `[ASSUMPTION]` Items

1. **Ratified Contract (`contracts/CONTRACT_v0.1.md`):** Currently a blank frozen template. All schemas live provisionally in `m3-decision/schemas/PROVISIONAL_CONTRACT_v0.1.md` (`[ASSUMPTION]`). Adapters (`witness_m3/contract.py`, `witness_m3/stubs/`) will need alignment once all 4 members ratify the shared contract.
2. **S10 Independent Julia Engine:** Waiting on `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` on `main`.
3. **Byram thresholds (`[VERIFY]`):** `346.0` and `1730.0 kW/m` in `configs/safety.yaml` are approximate rule-of-thumb values (`~100` / `~500 BTU/ft/s`) requiring primary-source verification before external citation.
4. **Stub physics & unit specs (`[ASSUMPTION]`):** `StubEngine`, `StubArrivalFields`, `heat_yield_kj_kg = 18000`, fuel loads, unit capacities/speeds, and synthetic scenario configs are test doubles. Re-tune `configs/tuned_policy.yaml` against M2's real engine at integration.
5. **CI workflow dependencies:** `.github/workflows/ci.yml` sets up Python 3.11 without installing `requirements.txt` (`numpy`, `scipy`, `pyyaml`, `jsonschema`), Rust, or Julia. Outside `m3-decision/`, so not edited here — team should decide whether to add `pip install -r m3-decision/requirements.txt` to CI during integration.
6. **Optional `cma` package:** `cma` is not installed locally; S9 automatically uses `scipy.optimize.differential_evolution` as specified.
7. **Binary fixtures (`*.npz`):** Gitignored by root `.gitignore`; generated deterministically offline via `make -C m3-decision fixtures` with SHA-256 manifest in `fixtures/manifest.json`.
