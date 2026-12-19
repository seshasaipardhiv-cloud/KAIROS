# M2 Changes

## S1 — RNG

- Added the order-independent SplitMix64-style Python RNG and a 1,024-row
  specification-derived vector set at `spec/rng_vectors.json`.
- Added exact uint64/uniform, normal/lognormal tolerance, boundary, and
  request-order tests; expanded `make test` to discover all module tests.
- S2–S8 remain unimplemented.
