# M2 Decision Log

| ID | Decision | Status | Rationale / notes |
| --- | --- | --- | --- |
| D-001 | Keep M2 research/simulation-only; do not describe it as operational fire behavior or safety certification. | Accepted | User clarified this scope. |
| D-002 | Use a synthetic, fully documented fuel table because M1 has no table. | Accepted | User selected synthetic after M1 contents were checked. Values must be tagged `simulated`, not calibrated. |
| D-003 | Allow necessary Python/Rust dependencies with pinned lockfiles and checked-in vendoring for offline clean-clone tests. | Accepted | User approved vendored dependencies. D-009 records the selected direct Rust crate versions. |
| D-004 | Interpret `wind_speed_ms` as mid-flame wind; hold `m_dead` static and do not modify it from temperature/RH/precipitation in v1. | Accepted | User selected this bounded contract interpretation; disclose as a limitation. |
| D-005 | Use Rothermel-inspired head ROS plus an explicit elliptical directional projection for the 16-neighbor stencil. | Accepted | User approved the ellipse adaptation; the chosen ratio and audit tolerances are documented in the spec. |
| D-006 | Spotting defaults off; enabled mode uses configured probability/distance and counter-based RNG. | Accepted | User approved stochastic-config behavior; the draft uses uniform distance/bearing and tags it `[VERIFY]`. |
| D-007 | Commit/push M2 milestones to the existing branch and tag only after their acceptance gates pass. | Accepted | User confirmed the configured Git author identity and S5 publication on 2026-12-19 after the acceptance gates passed. |
| D-008 | Proceed after the user approved the written specifications and waived the unavailable fresh-context review. | Accepted | The independent reviewer could not launch because no complementary model was configured; implementation proceeds with direct self-review and test evidence. |

## D-009 — Implement the Rust reality engine as an offline, contract-compatible engine

- **Date:** 2026-12-19
- **Category:** Engine implementation and reproducibility
- **Status:** Implemented
- **Related Decisions:** D-003, D-004, D-005, D-006, D-008
- **Affected Files:** `rust/engine/` (crate, CLI, tests, and benchmark),
  `.cargo/config.toml`, `vendor/`, `tests/rust_seed_conformance.py`,
  `Makefile`, `README.md`, `changes.md`, and `results/rust_engine_benchmark.md`

### 1. Context and Problem

S5 requires a faster Rust reality engine that follows the approved physics and
RNG specifications, exposes the contract CLI, builds for native and WASM
targets, and can be verified without a network dependency. The Python engine
remains the readable reference.

### 2. Decision

Implement a separate Rust engine and CLI with pinned dependencies, a checked-in
Cargo lockfile, and vendored crate sources. Keep the simulation hot loop on
contiguous arrays and preallocated buffers. Compare CLI traces against the
Python reference over seeded cases, including counter-RNG spotting.

### 3. Rationale

This keeps the Rust implementation independently executable while preserving
the Python reference as a differential oracle. Vendoring makes the selected
dependency graph buildable offline. The decision implements the already
approved offline-vendoring policy in D-003; the exact direct versions are
recorded in `rust/engine/Cargo.toml` and `Cargo.lock`.

### 4. Alternatives Considered

No alternatives were recorded as evaluated during this implementation.

### 5. Implementation Details

- Added the Rust simulation, NPZ/NPY handling, trace hashing, suppression
  actions, and `engine run --scenario ... --out ...` CLI.
- Added Rust physics audits, RNG vector/property tests, a Criterion benchmark,
  native/WASM Make targets, and a 100-seed Python/Rust differential harness.
- Added a DEFLATE-compressed NPZ differential case in addition to the stored
  archive cases.
- Pinned direct crates: `serde_json` 1.0.157, `sha2` 0.11.3, `zip` 9.10.0,
  `proptest` 1.12.0, and `criterion` 0.8.2.

### 6. Consequences and Trade-offs

Vendoring supports offline clean builds but adds repository size and requires
dependency updates to refresh the vendor tree and lockfile together. The
benchmark is a local synthetic workload, not an operational fire prediction
or a cross-machine performance guarantee. The ten Rust physics audits execute
as library tests; the CLI is checked separately by fixture conformance,
randomized differential tests, and compressed-input testing.

### 7. Verification and Testing

- `make -C m2-physics test conformance rust-wasm` passed: 19 Python tests, 10
  Python physics audits, 11 Rust engine audits, 3 Rust RNG tests, Python
  contract conformance, exact Rust/Python comparisons for 3 tracked fixtures
  and 100 randomized uint64 seeds, and the `wasm32-unknown-unknown` build.
- The differential harness also passed a DEFLATE-compressed NPZ input case.
- `cargo test --offline --locked` passed with a new isolated empty
  `CARGO_HOME` and target directory, compiling from the project vendor source.
- Criterion measured the 64×64, eight-tick workload at 55.113 ms per rollout,
  with reported interval `[55.014, 55.213]` ms and one high-mild outlier among
  100 samples. Full setup and environment are in
  `results/rust_engine_benchmark.md`.
- Rustfmt could not be run because the installed toolchain lacks the component;
  formatting was reviewed manually.

### 8. Future Considerations

S6 planner, S7 filter, and S8 Track B experiments remain outstanding. Run
rustfmt and repeat the benchmark on a controlled host when those resources are
available.
