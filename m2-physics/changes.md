# M2 Changes

## S1 — RNG

- Added the order-independent SplitMix64-style Python RNG and a 1,024-row
  specification-derived vector set at `spec/rng_vectors.json`.
- Added exact uint64/uniform, normal/lognormal tolerance, boundary, and
  request-order tests; expanded `make test` to discover all module tests.

## S2 — Physics specification

- Documented the source-equation form, units and conversions, synthetic fuel
  table, 16-neighbor propagation, CFL substeps, spotting, burnout, intensity,
  suppression semantics, and audit criteria.
- At the time of this entry, S3–S8 remained unimplemented.

## S3 — Python reference

- Implemented the standard-library NPZ codec, source-equation spread model,
  deterministic engine/CLI, and contract trace hashing.
- Added three deterministic scenario/trace fixtures and tests for trace shape,
  hash, action suppression, spread, and NPZ round-trip. Manually verified
  interoperability with NumPy-generated and NumPy-readable archives.
- Follow-up: compute ROS from the initial fuel-bed load while a cell burns;
  refreshed fixtures and strengthened the spread test to require propagated
  cells.

## S4 — Physics audit

- Added the ten predeclared physics audits under `tests/physics/` and recorded
  their measured results in `results/physics_audit.md`, including the initial
  radial-sampling failure and diagnosis.
- At the time of this entry, S5–S8 remained unimplemented.

## S5 — Rust reality engine

- Added the offline Rust engine and CLI, pinned dependency lockfile, vendored
  crate sources, native and WASM build targets, Rust physics/RNG tests, and a
  seeded Rust/Python differential test.
- Added a DEFLATE-compressed NPZ input case to exercise normal NumPy-style
  compressed archives.
- Recorded the Criterion rollout measurement and its workload in
  `results/rust_engine_benchmark.md`.
- Verification: `make -C m2-physics test conformance rust-wasm` passed (19
  Python tests, 10 physics audits, 11 Rust engine audits, 3 Rust RNG tests,
  contract conformance, 3 fixture and 100 seeded Rust/Python trace
  comparisons, compressed NPZ input, and the WASM target build). A clean
  Rust test build with isolated empty Cargo and target directories also passed
  using the checked-in vendor source.
- Limitation: Rustfmt is not installed in the available toolchain, so the
  Rust formatter could not be run.

## S6 — Rust arrival-field planner

- Added the offline Rust planner crate and `planner run` CLI. It integrates
  directed 16-neighbor edge travel over the weather timeline, stops edge
  progress when the source burns out, and respects invalid, non-burnable,
  water, and optional contained-cell masks.
- Added seeded wind, moisture, and trust-scaled ROS ensemble perturbations;
  linear p20/p50/p80 arrival quantiles; burn probability; and weighted
  per-ignition path betweenness.
- Added planner tests for flat-grid agreement with the reality engine,
  weather transitions, source burnout, water/contained barriers, ensemble
  determinism, trust scaling, ray blocking, quantiles, and tied/multiple-
  ignition path centrality.
- Added a fixture CLI conformance test and Makefile targets that run planner
  tests, fixture conformance, and its Criterion benchmark offline.
- Verification: `make -C m2-physics test conformance` passed (19 Python tests,
  10 Python physics audits, 11 Rust engine audits, 3 Rust RNG tests, 5 planner
  unit tests, 7 planner integration tests, contract checks, 3 fixture trace
  comparisons, 100 seeded Rust/Python comparisons, compressed-NPZ input, and
  planner ArrivalFields conformance for 3 fixtures).
- Criterion measured 127.24–127.48 ms per 32×32, 8-weather-tick, 8-member
  ensemble (100 samples, 10 outliers); details are in
  `results/planner_benchmark.md`.
- The reality-engine flat-grid comparison allows up to 5 minutes absolute
  arrival-time difference on its 9×9 fixture because the engine advances on
  discrete CFL substeps while the planner integrates continuously.

## S7 — Delayed-observation particle filter

- Added the offline `rust/filter` library with the requested `FireModel` and
  `Operator` traits, plus a deterministic block-average stub operator.
- Implemented configurable quality-weighted Gaussian likelihoods, strict
  mask exclusion, normalized particle weights, ESS, systematic resampling,
  and a deterministic mask-history diversity safeguard.
- Delayed observations are assimilated at delivery time using acquisition-time
  particle snapshots; resampling carries the snapshots alongside model state.
- Added Trace-compatible `state_t`, `arrival_min`, `units`, and `meta.json`,
  plus `ensemble_active`, posterior weights, burn probability, normalized
  uncertainty, ESS, and resampling diagnostics.
- Verification: `cargo test --offline --locked` passed (5 filter unit tests and
  6 integration tests covering block averaging, masked cells, quality,
  delayed-observation replay, resampling diversity, determinism, grid
  validation, and Trace output). The archive test checks contract shapes,
  metadata, and the `run_hash` definition.
- S8 Track B evaluation is recorded in the following section.

## S8 — Track B filter evaluation

- Added a predeclared 2x2x2 experiment: 2x2/4x4 coarse blocks, 0/10 minute
  observation delivery latency, and 0/50% complete-frame cloud-gap
  probability. Both no-assimilation and filter arms use the same 12 recorded
  evaluation seeds; no tuning is performed.
- Added a Rust runner over a synthetic 16x16 truth-known engine scenario,
  exact block-average observations, a counter-RNG prior ensemble, and
  deterministic full-frame dropout masks. Added focused design and metric
  tests plus `make -C m2-physics track-b`.
- Wrote `results/track_b/metrics.csv` (192 paired run rows) and
  `results/track_b/summary.csv` (16 arm/design summaries). See
  `results/track_b/report.md` for scoring conventions, aggregate outcomes,
  and the observed ESS-degeneracy warning.
