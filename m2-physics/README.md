# m2-physics

- **Owner:** Member 2 (`@m2-owner`)
- **Reviewer (next in ring):** Member 3 (`@m3-owner`)
- **Branch naming:** `m2/{short-topic}`
- **Milestone tags:** `m2-v0.1`, `m2-v0.2`, ...

## Offline Verification

```bash
make -C m2-physics test
make -C m2-physics conformance
make -C m2-physics audit
```

On Windows without `make`, run from `m2-physics/`:

```powershell
python -m unittest discover -s tests -p "test_smoke.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```

## Python reference

The standard-library reference engine reads contract-compatible `Landscape.npz`,
`Weather.npz`, and `Scenario.json` inputs and writes `Trace.npz`:

```bash
m2-physics/engine run --scenario m2-physics/fixtures/calm-circle/Scenario.json \
  --out /tmp/trace.npz
```

The compact NPZ codec supports the numeric dtypes used by the frozen contract;
it has no runtime third-party dependency. Rebuild the three small tracked
fixtures and their traces with:

```bash
make -C m2-physics fixtures
```

## Rust reality engine (S5)

The independent Rust CLI reads the same scenario and NPZ inputs and writes
contract-shaped `Trace.npz` output:

```bash
m2-physics/rust/engine/target/debug/engine run \
  --scenario m2-physics/fixtures/calm-circle/Scenario.json \
  --out m2-physics/rust/engine/target/calm-circle-rust.npz
```

Offline verification, native and WASM builds, seeded differential checks, and
the Criterion benchmark are available through the Makefile:

```bash
make -C m2-physics test
make -C m2-physics conformance
make -C m2-physics rust-wasm
make -C m2-physics rust-bench
```

The benchmark workload, measured rollout time, and environment are recorded in
[`results/rust_engine_benchmark.md`](results/rust_engine_benchmark.md).

The Rust crate pins `serde_json` 1.0.157, `sha2` 0.11.3, `zip` 9.10.0,
`proptest` 1.12.0, and `criterion` 0.8.2 in `rust/engine/Cargo.toml` and
`Cargo.lock`. The sources are vendored under `m2-physics/vendor/`; Cargo's
project config replaces crates.io with that directory so the commands above
run offline. The simulation uses contiguous Rust vectors and preallocated
candidate, spotting, edge-progress, and trace buffers in the timestep loop.

## Rust arrival-field planner (S6)

The planner reads the same `Scenario.json`, `Landscape.npz`, and `Weather.npz`
inputs and writes contract-shaped `ArrivalFields.npz`. All ensemble controls
are explicit; the CLI has no implicit nonzero noise defaults:

```bash
m2-physics/rust/planner/target/debug/planner run \
  --scenario m2-physics/fixtures/calm-circle/Scenario.json \
  --out m2-physics/rust/planner/target/calm-circle-arrivals.npz \
  --members 32 \
  --seed 20261219 \
  --wind-speed-sigma 0.2 \
  --wind-direction-sigma 5 \
  --moisture-sigma 0.01 \
  --ros-sigma 0.1
```

An optional `--blocked PATH` reads an NPZ with a `blocked_mask` array. The
planner uses weather-time edge integration, burn-duration limits, a
16-neighbor supercover graph, and per-ignition path centrality. See `SPEC.md`
for the edge-cost, ensemble, output-statistic, and engine-comparison
conventions. `make -C m2-physics conformance` validates planner output against
all tracked fixture scenarios; `make -C m2-physics rust-bench` measures both
Rust workloads. Planner benchmark results are in
[`results/planner_benchmark.md`](results/planner_benchmark.md).

## Rust particle filter (S7)

The `rust/filter` library defines independent `FireModel` and observation
`Operator` traits, plus a deterministic block-average stub. It assimilates
quality-weighted Gaussian active-fraction observations in log space,
preserves acquisition-time masks through delivery-time resampling, and writes
the required Trace arrays with ensemble and normalized-entropy extensions.
Run its offline unit and integration tests with:

```bash
cd m2-physics/rust/filter
cargo test --offline --locked
```

The model summary in `state_t` is thresholded at 0.5; it is not a replacement
for the model's complete burning/burned state history. See `SPEC.md` and
decision D-011 for the exact likelihood, latency, resampling, and hash rules.

## Track B evaluation (S8)

Run the predeclared 2x2x2 coarseness/latency/cloud-gap experiment against the
no-assimilation baseline and filter using the 12 fixed evaluation seeds:

```bash
make -C m2-physics track-b
```

The configuration is recorded in `simulation/track_b_config.json`; per-seed
metrics and grouped summaries are written to `results/track_b/`. The report
states metric conventions and observed degeneracy. This is a synthetic
simulation study, not operational fire prediction.

The implementation follows the documented APIs for
[`serde_json::Value`](https://docs.rs/serde_json/1.0.157/serde_json/value/enum.Value.html),
[`zip::ZipArchive`](https://docs.rs/zip/9.10.0/zip/read/struct.ZipArchive.html),
[`zip::ZipWriter`](https://docs.rs/zip/9.10.0/zip/write/struct.ZipWriter.html),
[`sha2`](https://docs.rs/sha2/0.11.3/sha2/),
[`proptest`](https://docs.rs/proptest/1.12.0/proptest/macro.proptest.html),
[`criterion_group!`](https://docs.rs/criterion/0.8.2/criterion/macro.criterion_group.html),
and Cargo's
[source replacement](https://doc.rust-lang.org/cargo/reference/source-replacement.html).
The benchmark uses
[`std::hint::black_box`](https://doc.rust-lang.org/std/hint/fn.black_box.html)
to keep the rollout call observable to the optimizer. These sources document
library APIs; the simulation equations and modeling limits remain governed by
`m2-physics/spec/physics.md`.
