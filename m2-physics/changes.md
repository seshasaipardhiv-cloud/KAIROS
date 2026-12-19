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
