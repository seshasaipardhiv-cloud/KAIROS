# M2 Physics World Model — Draft Specification

**Status:** APPROVED FOR IMPLEMENTATION
**Branch:** `m2/physics-world-model`
**Scope:** Research/simulation only; not an operational fire-behavior or safety system.

## Objective

Deliver an auditable M2 world model that reads the frozen KAIROS Landscape,
Weather, and Scenario contracts; produces deterministic fire traces; and
provides arrival fields, data assimilation, and evaluation experiments. A
Python reference is the readable baseline. Rust implementations provide the
reality engine, arrival-field planner, and filter. The module must work offline
after dependencies have been vendored.

## Decisions and assumptions for review

- M1 currently has no fuel-property table. M2 will use a small, explicitly
  synthetic table with complete units and parameter provenance. It is not a
  standard fuel-model catalog and must not be used for operational prediction.
- `wind_speed_ms` is interpreted as mid-flame wind speed. The `m_dead` layer is
  static during a run; temperature, relative humidity, and precipitation are
  retained as inputs/metadata but do not change fuel moisture in v1.
- The Rothermel-inspired head rate is projected onto an elliptical front for
  the 16-direction stencil. This ellipse is an explicit simulator adaptation,
  not part of the cited Rothermel equations.
- Spotting defaults off. When enabled, it uses configured probability and
  distance parameters with counter-based RNG; this is a stochastic research
  approximation, not an ember-transport model.
- Third-party dependencies are approved only when necessary and must be
  pinned and vendored so `make test` and `make conformance` work offline from a
  clean clone.
- The frozen shared contract is read-only. Proposed contract changes must use
  the repository's contract-change process.

## Tech stack

- Python 3.12+ reference implementation; use type hints and the standard
  library where practical. NumPy is permitted for contract NPZ interoperability.
- Rust stable for the engine, planner, and filter. Exact crate versions will be
  recorded in Cargo manifests and lockfiles; vendored sources are required for
  offline builds.
- `unittest` for Python tests; Rust unit/integration tests, `proptest` property
  tests, Kani bounded proofs, and Criterion benchmarks where supported.
- Native Rust target and `wasm32-unknown-unknown` build are required for S5.

## Commands

From the repository root:

```sh
make -C m2-physics test
make -C m2-physics conformance
```

The module targets must also expose focused commands for Python audits, Rust
tests, Kani proofs, offline native/wasm builds, and Criterion benchmarks. Each
must use offline dependency resolution after vendoring.

## Project structure

```text
m2-physics/
  SPEC.md
  spec/                 RNG and physics specifications
  py/                   Readable reference engine and contract I/O
  rust/engine/          Rust reality engine and CLI
  rust/planner/         Ensemble arrival fields
  rust/filter/          Fire-model and observation-operator traits
  tests/physics/        Audits, properties, and conformance fixtures
  simulation/           Track B scenarios and experiment runner
  results/              Audits, benchmarks, and experiment summaries
  fixtures/             Small deterministic contract-compatible fixtures
  decision-log.md
  changes.md
```

Keep generated traces, large landscapes, and raw datasets out of Git. Fixtures
must be small and reproducible.

## Code style

- Keep the Python reference explicit and readable; use typed functions and
  reject invalid inputs with actionable errors.
- Keep Rust engine hot loops on contiguous arrays and avoid per-cell
  allocations. Use named units in APIs and convert at documented boundaries.
- Name RNG streams centrally; never rely on mutable global RNG state.
- Make deterministic ordering explicit in reductions, queues, and event
  processing.

```python
def noise(seed: int, cell_id: int, step: int, stream_id: int) -> int:
    """Return the deterministic uint64 value for this counter tuple."""
```

## Testing strategy

- S1: at least 1,000 contract-independent RNG vectors, including seed 0 and
  `2**64 - 1`; verify counter/order independence and distribution transforms.
- S2–S4: spec checks, contract parsing, and the 10 requested physical audit
  cases (circle, directional formula, slope, reburn, refinement,
  determinism, moisture/extinction, wind convention, barriers/knight moves,
  rotation/reflection).
- S5: run the audit set through the Rust CLI; compare Python and Rust hashes
  over 100 seeded runs or report numeric tolerances and distribution-level
  equivalence; report measured Criterion timings; build native and wasm.
- S6: compare ensemble fields with the reality engine on flat uniform cases,
  test deterministic quantiles/probabilities/betweenness, and report timing.
- S7: test masked observations, stub-operator behavior, resampling diversity,
  effective sample size, and uncertainty output.
- S8: run all eight baseline/target factorial combinations with predeclared,
  recorded seed sets; report IoU, arrival-time MAE, calibration, and
  degeneracy diagnostics.
- Conformance validates output keys, shapes, dtypes, C-contiguity, metadata,
  and `run_hash` against `CONTRACT_v0.1.md`.

## Boundaries

- **Always:** preserve the frozen contract; label synthetic/adapted physics;
  document uncertainty; keep seeded runs reproducible; run offline tests and
  conformance before each milestone commit.
- **Ask first:** changing the shared contract; adding dependencies beyond the
  approved vendored set; changing public formats or model semantics; committing
  when the Git identity is not configured.
- **Never:** present simulator rules as real-world safety certification; use
  the output for operational dispatch; commit secrets or large generated
  datasets; push directly to `main`.

## Success criteria

1. `make -C m2-physics test` and `make -C m2-physics conformance` pass offline
   from a clean clone with vendored dependencies.
2. S1–S8 deliverables meet their milestone-specific tests in the task request.
3. Python and Rust agree within documented tolerances, and all trace hashes use
   the frozen contract definition.
4. Every approximation, unavailable source value, and unresolved ambiguity is
   recorded in `spec-ambiguities.md`.
5. Milestone commits are made on `m2/physics-world-model`; tags are created
   after S5 (`m2-v0.1`), S6 (`m2-v0.2`), and S8 (`m2-v1.0`).

## Open decisions

- Define and review the exact synthetic fuel parameter values before S2
  implementation; directional-spread, spotting, and suppression semantics are
  approved as written in `spec/physics.md`.
- Exact dependency versions will be selected from current compatible releases
  and recorded in lockfiles before implementation.
- Git identity for M2 commits must be confirmed before the first commit.
