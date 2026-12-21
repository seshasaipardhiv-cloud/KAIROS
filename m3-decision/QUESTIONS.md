# m3-decision — Open Questions & Blockers

> Per workflow rules: **do not guess** when `contracts/CONTRACT_v0.1.md` or task specifications are ambiguous.
> Work on S1–S10 is paused at the items below pending Member 3 / team confirmation.
> Nothing outside `m3-decision/` has been modified.

---

## Critical Blockers

### Q1. `contracts/CONTRACT_v0.1.md` — **RESOLVED** (`27dd0bd` on `origin/main`)
`contracts/CONTRACT_v0.1.md` is now populated and frozen (`27dd0bd`), and merged cleanly into `m3/witness-core`.
`witness_m3/contract_v01.py` and `witness_m3/stubs/contract_engine.py` implement exact canonical adapters, validators, `run_hash` (little-endian SHA-256), and exporters for `Landscape.npz`, `Weather.npz`, `Scenario.json`, `SimState`, `Actions`, `Trace.npz`, `Observation.json`, `ArrivalFields.npz`, and `Metrics.json`.
`tests/test_contract_v01_adapter.py` and `tests/test_conformance.py` verify full conformance offline.

> Historical note: originally `contracts/CONTRACT_v0.1.md` was a blank frozen template; the original question text below is preserved for traceability.
Sections 2 (`m3-decision` inputs/outputs), 3 (`Shared Data Schemas & Units`), and 4 (`Error & Edge-Case Semantics`) in `contracts/CONTRACT_v0.1.md` contain only `TODO` placeholders. I must not edit `contracts/` (frozen, requires all 4 approvals).

Missing canonical definitions required by S1–S10:
1. **Engine API (`init` / `step` / `Trace` / `Trace.npz`)** — function signatures, state fields, array keys, dtypes, axis order (`[t, row, col]` vs `[t, y, x]` vs `[t, x, y]`), units (m, s, kg/m², kW/m), cell state enum codes.
2. **`ArrivalFields` schema** — file format (`.npz` vs `.json`), keys (`p20`, `p50`, `p80`, `burn_prob`), time units (seconds vs minutes vs steps), sentinel for never-burned cells (`inf`, `NaN`, or `-1`), coordinate origin (top-left vs bottom-left).
3. **`Actions` JSON schema** — per-step vs episode log, unit IDs, action types (including `observe` and line-building), target coordinates, reservation semantics, provenance/tag envelope.
4. **`Metrics.json` schema** — exact keys, units, baseline-vs-optimized comparison layout, provenance/tag envelope.
5. **Provenance & tag schema** — required metadata fields alongside `observed | derived | forecast | simulated` (e.g., `source`, `seed`, `config_hash`, `generator`, `schema_version`).
6. **Config schema** — canonical YAML/JSON keys for `grid_rows`, `grid_cols`, `cell_size_m`, `dt_s`, `horizon_steps`, `seed`, fuel/terrain/barrier/asset/weather rasters.

**Decision needed:**
- **(A)** Wait until all 4 members ratify `contracts/CONTRACT_v0.1.md` and `m1`/`m2` schemas?
- **(B)** Proceed now against a **provisional, versioned contract** inside `m3-decision/schemas/PROVISIONAL_CONTRACT_v0.1.md` (every unratified field marked `[ASSUMPTION]`), keeping adapters isolated so swapping in the ratified `CONTRACT_v0.1.md` later is minimal?

---

### Q2. Missing Toolchains (`cargo`/`rustc`, `kani`, `julia`, `cma`)
Observed in this environment:
- **Present:** `python3` 3.12.16 (`numpy`, `scipy`, `pyyaml`, `pytest`, `jsonschema`, `networkx`, `pydantic`, `matplotlib`), `gcc`, `g++`, `cmake`, `git`, `make`, `gh`.
- **Missing:**
  - `rustc` / `cargo` (required for **S4** `rust/cut` and **S8** `proptest`)
  - `cargo-kani` / `kani` (required for **S8** bounded model-checking proofs)
  - `julia` (required for **S5** `julia/oracle` with JuMP + offline LP/MIP solver, and **S10** `julia/engine`)
  - `cma` Python package (optional for **S9**; `scipy.optimize.differential_evolution` is available as the specified fallback)

Also note: `.github/workflows/ci.yml` currently only installs Python 3.11 (no `pip install`, no Rust, no Julia) and runs `make -C m3-decision test` and `make -C m3-decision conformance`.

**Decisions needed:**
1. Should I install `rustup`/`cargo`, `kani`, and `juliaup`/`julia` (+ JuMP + HiGHS precompiled for offline use) here, or will you provide/configure a different environment?
2. Should `make -C m3-decision test` and `conformance` stay **pure Python stdlib + declared local deps** (skipping Rust/Julia checks with a clear skip message if toolchains aren't present), while separate targets (e.g., `make test-rust`, `make test-julia`, `make verify-kani`) run those toolchains?
3. Note: `scipy.optimize.milp` (HiGHS) is available right now, so S5 could also be cross-checked in Python, **but I will not substitute Python for the requested Julia/JuMP oracle** without explicit approval.

---

### Q3. S10 Prerequisite Not Met
`m2-physics/spec/physics.md` and `m2-physics/spec/rng.md` are **not** on `main` yet (only the initial scaffold exists at `c9f15dd`). Per instructions, S10 (`julia/engine`) will **not** be started until those specs land on `main`.

---

## Specification Ambiguities (S4–S9)

### Q4. Dual-Graph Containment Cut Formulation (S4 & S5)
1. Grid connectivity: 4-neighbor or 8-neighbor primal graph?
2. Line anchors/barriers: are barriers/map edges treated as zero-cost dual edges, or as open boundary terminals so a line can anchor at two separate points on a barrier/edge instead of forming a full loop?
3. Multiple fires & assets: enclose **each** fire separately, enclose **all** fires in one cycle, or minimize `(build_time + asset_loss_penalty)`?
4. Travel + egress term: `segment_completion + travel + egress < p20` — is travel from nearest available unit/depot, and is egress to nearest safe/anchor cell or back to map edge? What egress speed and arrival quantile apply if multiple units share a cycle?
5. Partial line on infeasible instances: exact fallback criterion (e.g., maximize protected asset value or burned-area reduction along the longest feasible sub-path, or cheapest prefix covering the head of the fire)?
6. `results/oracle_gap.md`: what exact gap threshold should flag an instance (e.g., `> 1%`, `> 5%`, or `> 1e-6`), and how many random small instances (e.g., 1,000 / 2,000 / 5,000)?

### Q5. Safety Gates & CVaR (S6)
1. Default CVaR confidence level (e.g., `alpha = 0.90` or `0.95`) and exact loss scalar (burned asset value, area burned, arrival-time deficit, or composite cost)?
2. Byram intensity thresholds (`~346` and `~1730 kW/m`, marked `[VERIFY]`): exact mapping to allowed tactics (e.g., `< 346`: hand crew / direct attack; `346–1730`: heavy equipment / flank or indirect; `> 1730`: aerial or indirect only / withdraw)?
3. Margin-of-safety rule: multiplicative (`t_total <= (1 - margin) * p20`) or additive (`p20 - t_total >= margin_s`)? What default margin value (tagged `[ASSUMPTION]`)?

### Q6. Assignment, `observe`, & Replan Triggers (S7)
1. `observe` action model: which unit types can observe, sensor footprint/radius, duration, noise model, and how observations reduce ensemble uncertainty / state error?
2. "Observation residual" replan trigger: exact residual metric and threshold (e.g., IoU mismatch, arrival-time RMSE, or fraction of newly misclassified burning cells)?
3. Wind shift (`> 30 deg`) and wind speed change (`> 30%`): compared against the wind snapshot used by the **last committed plan** (rather than previous single tick)?
4. Contention dual prices: how should LP shadow prices (on cells, roads, units) be combined with Hungarian assignment cost (additive price adjustment with a configurable weight `lambda`)?

### Q7. Verified Invariants Scope (S8)
Since `m2-physics` is not on `main` yet, should `no reburn` and `fuel >= 0` in Rust/Kani model the canonical cell state-transition FSM (`UNBURNED -> BURNING -> BURNED`, matching our StubEngine), and explicitly document that the proof covers the transition model (not M2's full PDE/solver)?

### Q8. Tuning Harness Parameters & Seeds (S9)
1. Are there specific 6–8 policy parameters you want tuned, or should I pick 6–8 core dispatch/planner weights (e.g., CVaR weight, safety margin factor, Byram buffer, dual-price weight, observe value threshold, head-vs-flank bias, asset priority weight, replan hysteresis)?
2. Seed ranges / scenario counts for tuning vs held-out evaluation?

---

## Repository Hygiene & Naming

### Q9. Branching, Tagging, `.gitignore`, & Project Name
1. **Branching:** `README.md` specifies `m3/{short-topic}` and never pushing directly to `main`. Should I work on **one branch per stage** (`m3/s1-stubs`, `m3/s2-units-pathing`, ...) or **one branch for S1–S9** (e.g., `m3/witness-core`)?
2. **Tags:** Should milestone tags (`m3-v0.1`, `m3-v0.2`, `m3-v0.3`, `m3-v1.0`) be pushed to `origin` immediately after each milestone?
3. **`*.npz` in `.gitignore`:** Repo root `.gitignore` ignores `*.npz` globally. Consistent with the repo's no-large-binaries rule, I plan to ship **generator scripts + JSON/YAML manifests** (plus small JSON fixtures) and generate `.npz` traces on demand during tests — please confirm.
4. **Naming:** The repository is named `KAIROS` while the prompt specifies `PROJECT: WITNESS`. Should docs say `WITNESS (KAIROS repo)` or just one of them?
