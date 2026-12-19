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
- S3–S8 remain unimplemented.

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
- S5–S8 remain unimplemented.
