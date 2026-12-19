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

## D-010 — Implement the offline Rust ensemble arrival-field planner

- **Date:** 2026-12-19
- **Category:** Arrival planning and ensemble uncertainty
- **Status:** Implemented
- **Related Decisions:** D-003, D-005, D-008, D-009
- **Affected Files:** `m2-physics/SPEC.md`, `README.md`, `Makefile`,
  `rust/engine/src/lib.rs`, `rust/planner/`, `tests/planner_conformance.py`,
  `results/planner_benchmark.md`, `changes.md`, and this log

### 1. Context and Problem

S6 requires offline ensemble arrival fields that conform to Contract v0.1 and
reuse the M2 directional spread physics. Paths must account for time-varying
weather, blocked cells, source burnout, multiple ignitions, and uncertainty.

### 2. Decision

Add a Rust planner library and CLI with deterministic, caller-configured
ensemble perturbations and contract-shaped `ArrivalFields.npz` output. For a
directed edge `i -> j`, interpret `a` as the bearing from `i` to `j` and
evaluate both cell rates at `a`; compute the reverse edge independently at
`a + 180 degrees`. Compute path participation per ignition and aggregate by
reachable ignition-destination pair counts.

### 3. Rationale

This follows the literal directed-edge formula in `SPEC.md`, uses the existing
shared physics/RNG implementation, and keeps all stochastic scales explicit.
Per-ignition paths avoid conflating destinations reachable from separate
ignition sources. The planner and engine have different time discretization,
so a 5-minute absolute comparison bound is documented for the 9×9 flat
uniform fixture rather than claiming exact per-cell equality.

### 4. Alternatives Considered

No alternative planner algorithm was benchmarked. Retrospective review found
that a multi-source path graph would not represent each ignition-destination
pair independently; S6 instead runs a single-source path pass per ignition
for betweenness while retaining multi-source Dijkstra for arrival fields.

### 5. Implementation Details

- Added a bounded min-heap 16-neighbor supercover Dijkstra implementation with
  weather-interval edge integration, ignition timing, per-cell burn duration,
  optional blocked masks, and multi-source arrival fields.
- Added wind/direction/moisture normal draws and mean-preserving lognormal ROS
  draws using fixed counter-RNG streams; trust scales the ROS sigma.
- Added linear finite-arrival quantiles, horizon burn probability, and
  pair-weighted path betweenness with equal-cost route splitting.
- Added the CLI, NPZ output, fixture conformance harness, offline Makefile
  integration, focused Rust tests, and Criterion benchmark.
- A flat-grid test exposed an infinity comparison that prevented any
  non-ignition nodes from entering the heap; the relaxation now treats an
  infinite target arrival as an unconditional first improvement.

### 6. Consequences and Trade-offs

The explicit ensemble API makes repeated runs reproducible but requires users
to provide all noise scales. Betweenness adds one shortest-path pass per
ignition per ensemble member. The local Criterion result is a synthetic
workload, not a cross-machine performance guarantee. This remains a
research/simulation output and is not an operational fire prediction.

### 7. Verification and Testing

- `make -C m2-physics test conformance` passed: 19 Python tests, 10 Python
  physics audits, 11 Rust engine audits, 3 Rust RNG tests, 5 planner unit
  tests, 7 planner integration tests, contract checks, 3 fixture trace
  comparisons, 100 seeded Rust/Python comparisons, compressed NPZ input, and
  planner output conformance on all 3 tracked scenarios.
- Criterion measured 127.24–127.48 ms for a 32×32 grid, 8 weather ticks,
  8 ensemble members, 100 samples, and 10 outliers on Linux x86_64 with
  rustc 1.100.1. Full results are in `results/planner_benchmark.md`.
- Rustfmt remains unavailable in the installed toolchain.

### 8. Future Considerations

S7 filter and S8 Track B experiments remain. Revisit the flat-uniform
comparison bound if the engine's CFL stepping or the planner's edge-time
integration changes.

## D-011 — Assimilate delayed observations with retained particle histories

- **Date:** 2026-12-19
- **Category:** Data assimilation and uncertainty
- **Status:** Implemented
- **Related Decisions:** D-003, D-008, D-010
- **Affected Files:** `m2-physics/SPEC.md`, `m2-physics/rust/filter/`,
  `m2-physics/Makefile`, `m2-physics/tests/`, `m2-physics/changes.md`, and
  this log

### 1. Context and Problem

S7 requires an ensemble filter that respects masked coarse observations,
reports effective sample size, and retains diversity. Contract §9 includes
acquisition time, latency, mask, values, and quality, but it does not define
their observation likelihood. The output must also remain compatible with
Contract §8 while preserving the ensemble and uncertainty.

### 2. Decision

Treat block-average stub values as coarse active-cell fractions. Use a
caller-configured Gaussian observation sigma; multiply each observed-cell
log-likelihood by its quality in `[0,1]`, and exclude masked cells entirely.
Retain each particle's active-mask snapshot at acquisition time, assimilate
the observation at delivery time, and copy snapshots along with particle
models during resampling. Emit the required Trace fields plus ensemble,
weights, burn probability, normalized Bernoulli entropy, ESS, and resampling
diagnostics.

For Trace compatibility, the summary `state_t` is the weighted binary active
mask at the 0.5 threshold. `arrival_min` is the first delivery time at which
the weighted active probability reaches 0.5. These summary fields do not
claim to reproduce the model's full burning/burned state history.

### 3. Rationale

This makes explicit the value meaning and likelihood left open by Contract
§9, while ensuring `mask=0` never acts as a no-fire observation. Delayed
assimilation uses the contract's acquisition and latency fields instead of
silently aligning old observations with the current model time. The additional
Trace arrays preserve posterior details that the binary summary cannot
represent.

### 4. Alternatives Considered

Boss selected the quality-weighted Gaussian active-fraction likelihood and
confirmed the Trace-plus-ensemble format. For delayed observations, boss
selected acquisition snapshots with delivery-time updates and history
preservation through resampling. Bernoulli labels, quality-as-sigma, and
metadata-only latency were offered but not selected.

### 5. Implementation Details

- Added `rust/filter/` with generic model/operator traits and the
  deterministic block-average stub. The filter aligns each particle's
  historical acquisition mask with each delayed observation, then applies the
  likelihood when the observation is delivered.
- Added log-space weight normalization, ESS reporting, deterministic
  systematic resampling, and a minimum-one diversity safeguard based on the
  available mask-history signature.
- Added Trace-compatible summary arrays and metadata plus posterior ensemble,
  weights, burn-probability, entropy, ESS, and resampling arrays.
- Wired filter tests and trace conformance into the offline Makefile targets.

### 6. Consequences and Trade-offs

Retaining model snapshots increases memory in proportion to particle count,
acquisition-time count, and grid size. The diversity signature observes only
fine active-mask history; two particles with identical masks but different
hidden model state are treated as one signature. The 0.5 Trace summary is a
derived filter output, not an engine trace.

### 7. Verification and Testing

- `cargo test --offline --locked` passed: 5 filter unit tests and 6
  integration tests. They cover log-weight stability, ESS, entropy, quality
  weighting, deterministic diversity preservation, block averages, masked
  cells with invalid ignored values, delayed likelihood updates through
  resampling, repeatability, invalid grid shape, and contract-shaped output.
- The trace archive test reads generated arrays back from NPZ, checks the
  required and extension shapes, parses `meta.json`, and independently checks
  the Contract §8 `run_hash` byte sequence.
- `make -C m2-physics test conformance` passed: all 19 Python tests, 10 Python
  physics audits, 11 Rust engine audits, 3 Rust RNG tests, 5 planner unit
  tests, 7 planner integration tests, 5 filter unit tests, 6 filter
  integration tests, fixture conformance, 100 seeded engine comparisons, and
  the filter Trace archive conformance test.

### 8. Future Considerations

The filter's Trace summary remains a binary 0.5-probability projection, not
the underlying model's complete state history. S8 Track B evaluation is
recorded in D-012.

## D-012 — Evaluate the particle filter on a predeclared synthetic factorial

- **Date:** 2026-12-19
- **Category:** Filter evaluation and reproducibility
- **Status:** Implemented
- **Related Decisions:** D-003, D-011
- **Affected Files:** `m2-physics/simulation/track_b_config.json`,
  `m2-physics/rust/filter/src/bin/track_b.rs`, `m2-physics/results/track_b/`,
  `m2-physics/Makefile`, `m2-physics/SPEC.md`, `m2-physics/README.md`,
  `m2-physics/changes.md`, and this log

### 1. Context and Problem

S8 requires truth-known experiments comparing the S7 filter with a
no-assimilation baseline across coarseness, delivery latency, and cloud-gap
conditions. The exact factorial levels and scoring conventions needed to be
fixed before evaluation to keep the results reproducible and interpretable.

### 2. Decision

Use the 2x2x2 design: 2x2 versus 4x4 coarse blocks, 0 versus 10 minutes of
delivery latency, and 0 versus 0.5 per-frame probability of complete-frame
dropout. Run both arms on the same 12 evaluation seeds in each setting. Use a
synthetic 16x16 engine world with 16 prior particles and no parameter tuning.
Generate exact block-average active fractions; a dropped observation is
represented by an all-zero mask and ignored NaN payloads.

Score per-run mean active IoU, truth-reached-cell arrival MAE with a fixed
horizon-plus-one-step imputation for missed predictions, missed-arrival
fraction, Brier score, and 10-bin ECE. Report minimum/mean pre-resampling ESS
fractions, count of frames below 10% ESS, and resampling count.

### 3. Rationale

The three binary factors make the eight required conditions explicit. Paired
seeds isolate arm comparisons from scenario variation. The full-frame mask
preserves the contract rule that cloud gaps are not no-fire labels. Brier and
ECE provide probabilistic calibration diagnostics, while thresholded IoU and
arrival error capture separate operationally relevant simulator outcomes.

### 4. Alternatives Considered

No experiment levels or prior seed list had been specified. The chosen values
are synthetic stress-test settings, not empirically calibrated sensor or
weather distributions. The 12 seeds were fixed in the committed config before
the campaign ran. No tuning phase applies to S8.

### 5. Implementation Details

- Added `simulation/track_b_config.json` as the versioned design and metric
  manifest, including all evaluation seeds and model scales.
- Added an offline Rust runner which uses the M2 engine as the truth and
  particle propagator, the S7 block-average operator, counter-based synthetic
  truth/prior weather, paired arms, and CSV output.
- Added runner tests for the eight unique design IDs, fixed seed count,
  empty-union IoU, missed-arrival imputation, Brier/ECE, and ESS diagnostics.
- Added per-seed `metrics.csv` and 16-row grouped `summary.csv`.

### 6. Consequences and Trade-offs

The experiment is intentionally small and synthetic: the grid is uniform,
truth observations have no additive sensor noise, weather is the only
particle-perturbed physical input, and only 12 seeds are used. The result is
not evidence of field performance. The fixed 0.1 ESS warning threshold is a
diagnostic convention, not a correctness or safety bound.

### 7. Verification and Testing

- `cargo test --offline --locked --bin track_b` passed the 4 focused runner
  tests.
- `make -C m2-physics track-b` completed all 192 seed/design/arm runs and
  emitted 192 detailed rows plus 16 grouped rows.
- Across the 96 filter runs, mean IoU was 0.834 versus 0.797 for baseline,
  Brier score was 0.0437 versus 0.0471, and 10-bin ECE was 0.0406 versus
  0.0439. Filter arrival MAE was worse: 6.685 versus 5.990 minutes.
- 77 of 96 filter runs crossed the predeclared low-ESS warning threshold;
  those runs triggered 364 resampling events in total. The baseline had no
  weight degeneracy because it performs no assimilation.

### 8. Future Considerations

The experiment indicates that better active-mask overlap and Brier score do
not guarantee better arrival-time estimates. The high low-ESS warning rate
and worse arrival MAE are limitations to investigate with larger ensembles,
sensor noise, alternative likelihood scales, and more varied synthetic
landscapes before making broader claims.
