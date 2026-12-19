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
- S6: implement a bounded min-heap Dijkstra over the 16-neighbor,
  supercover-ray-blocked grid. For each directed edge `i -> j`, use
  `t_ij = 0.5*d/R_i(a) + 0.5*d/R_j(a)`, where the two directional rates come
  from the shared engine physics API and `a` is the directed bearing from `i`
  to `j` for both cells; the reverse edge is evaluated independently at
  `a + 180 degrees`. Integrate edge progress across weather
  intervals using the weather active at each interval; stop at the end of the
  final weather interval. Invalid, water, zero-fuel, non-burnable, and
  caller-supplied contained cells block paths. Heap pushes are bounded by the
  number of ignition sources plus 16 times the cell count; deterministic
  ordering breaks equal-priority ties by cell index.
  Edge progress is credited only while its source cell is burning; use the
  scenario burn duration or the engine fuel-table duration, and never reburn a
  cell.
  - The caller supplies ensemble size, seed, and finite nonnegative base
    standard deviations for wind speed, wind direction, moisture, and ROS.
    No calibrated or implicit nonzero defaults are used. Wind speed and
    direction perturbations are normal draws shared spatially per member and
    weather tick; speed is clamped at zero and direction wraps to `[0, 360)`.
    Moisture is a per-cell, per-member normal draw clamped to `[0, 1]`.
    ROS uses a per-cell, per-member mean-preserving lognormal multiplier:
    `exp(sigma_i*z - sigma_i^2/2)`, with
    `sigma_i = ros_sigma * (1 - trust_i)`. All draws use the specified
    counter-based RNG and fixed stream IDs.
  - `p20_min`, `p50_min`, and `p80_min` use linear interpolation over finite
    member arrivals; if no member reaches a cell, the percentile is infinity.
    `burn_prob` is the fraction of members reaching a cell by the final
    weather interval. `path_betweenness` is the mean across members of the
    normalized shortest-path participation for ignition-to-reachable-cell
    pairs, excluding endpoints and splitting equal-cost ties evenly. With
    multiple ignitions, compute each ignition's paths separately and weight
    its normalized field by its count of reachable destination pairs before
    aggregating.
  - Keep `N` caller-supplied. Test repeatability, masks and ray blocking,
    trust-scaled ROS noise, weather transitions, output contract conformance,
    and flat-uniform agreement with the reality-engine ensemble using a
    5-minute absolute tolerance on the 9x9 flat-uniform fixture. The reality
    engine advances state on discrete CFL substeps, while the planner integrates
    edge travel continuously; this bound covers accumulated ignition-time
    quantization across the fixture's shortest paths.
    Report the measured runtime.
- S7: provide a particle-filter library using a `FireModel` trait
  (`Clone`, `step(t_min)`, `fine_active_mask`) and an `Operator` trait mirroring
  the contract's `observe(fine_active_mask, t_min, sensor_cfg)`. Include a
  deterministic block-average stub operator. Observation values are active
  fractions in `[0, 1]`; `mask=0` excludes a cell completely, and observed
  `quality` weights its likelihood contribution. For configured `sigma>0`,
  each observed cell contributes
  `quality * (-0.5*((predicted-observed)/sigma)^2 - ln(sigma*sqrt(2*pi)))`
  to the particle log likelihood. Normalize in log space and report
  `ESS = 1 / sum(weight_i^2)`. When ESS falls below a caller-configured
  fraction of `N`, use systematic resampling keyed by the frozen counter RNG.
  Preserve at least one particle for each distinct observed-mask history
  signature by replacing only duplicate resampled copies; reset weights to
  `1/N`. The signature is limited to the fine active-mask history, not hidden
  model state.
  - Keep acquisition and delivery times distinct. Retain per-particle masks
    at each `t_min_acquired`; apply likelihood at
    `t_min_acquired + latency_min`, and carry those snapshots with particle
    clones during resampling.
  - Emit `Trace.npz` contract keys plus `ensemble_active` `(O,N,rows,cols)`,
    `weights` `(O,N)`, `burn_prob` and normalized Bernoulli `uncertainty`
    `(O,rows,cols)`, `ess` `(O,)`, and `resampled` `(O,)`. The contract-shaped
    `state_t` is the weighted active-mask summary (`1` where burn probability
    is at least 0.5, otherwise `0`); `arrival_min` is the first delivery time
    at which that probability reaches 0.5, or infinity if none does. `units`
    has the contract shape `(O,0,5)`. These are filter summaries, not the
    hidden model's complete fire-state history. Hashes follow Contract §8:
    `run_hash` hashes `state_t` then `arrival_min`; `config_hash` hashes the
    serialized filter parameters and sensor descriptors.
  - Test mask exclusion, quality-weighted likelihood, delayed observations,
    stub block averages, deterministic resampling, diversity retention, ESS,
    and trace-array shapes/metadata.
- S8: run all eight baseline/target factorial combinations with predeclared,
  recorded seed sets; report IoU, arrival-time MAE, calibration, and
  degeneracy diagnostics.
  - Use the 2x2x2 design in `simulation/track_b_config.json`: coarse blocks
    of 2x2 versus 4x4 fine cells, 0 versus 10 minutes of delivery latency,
    and 0 versus 0.5 per-frame probability of dropping a complete observation.
    Compare the same 12 recorded evaluation seeds in the no-assimilation and
    filter arms for each design cell. No parameters are tuned in S8.
  - The synthetic 16x16, 10 m-cell experiment runs six 10-minute weather
    intervals with 16 prior particles. Truth wind speed and direction are
    drawn from the frozen counter RNG; prior particles use the broader scales
    in the config. Observations are exact block-averaged active fractions
    (no additive sensor noise); cloud gaps are independent complete-frame
    drops encoded with `mask=0`.
  - Score active-mask IoU at each delivery using the 0.5 probability
    threshold; both-empty masks score 1. Arrival MAE is over cells reached by
    truth, with a missed estimate imputed at horizon plus one time step;
    also report the missed-cell fraction. Calibration is Brier score plus
    10-bin expected calibration error over all cells and delivery frames.
    Report min/mean pre-resampling ESS fractions, frames below 0.1 ESS
    fraction, and resampling count. The 0.1 threshold is diagnostic only.
  - Run with `make -C m2-physics track-b`; save per-run and grouped CSVs under
    `results/track_b/`. These simulator experiments are not operational
    forecasts and do not establish real-world filter performance.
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
