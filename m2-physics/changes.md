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
- S6–S8 remain unimplemented.
