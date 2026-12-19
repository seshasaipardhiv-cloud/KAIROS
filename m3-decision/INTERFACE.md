# m3-decision — Module Interface Specification

> **Contract status:** Merged with frozen **`contracts/CONTRACT_v0.1.md`** (`27dd0bd` on `origin/main`).
> Exact canonical adapters & validators live in **`witness_m3/contract_v01.py`** and **`witness_m3/stubs/contract_engine.py`**
> (`Landscape.npz`, `Weather.npz`, `Scenario.json`, `SimState`, `Actions`, `Trace.npz` with little-endian SHA-256 `run_hash`,
> `Observation.json`, `ArrivalFields.npz`, `Metrics.json`).
> Internal extended schemas live in [schemas/PROVISIONAL_CONTRACT_v0.1.md](schemas/PROVISIONAL_CONTRACT_v0.1.md).
> Every output carries provenance with `data_tag` / `tag` in `{observed, derived, forecast, simulated}`.
> Stub outputs are **never** tagged `observed`.

## 1. Inputs Consumed

| Input | Format | Schema / Source | Notes |
| --- | --- | --- | --- |
| Scenario config | YAML | `schemas/config.schema.json` (e.g., `configs/scenario_small.yaml`) | Defines `grid` (`rows`, `cols`, `cell_size_m`), `time` (`dt_s`, `horizon_steps`), `seed`, `weather`, `ignitions`, `assets`, `barriers`, `depots`, `roads`, `units`, `slope_patches`, `wind_events`. No hardcoded grid sizes or `dt`. |
| Unit specifications | YAML | `configs/units.yaml` | Speed, capacity, cooldown, refill, `max_slope_deg`, suppression effect, line build cost, observe capability. |
| Safety configuration | YAML | `configs/safety.yaml` | CVaR alpha & weights, Byram thresholds (`[VERIFY]` ~346 and ~1730 kW/m), tactic mapping, margin-of-safety rule. |
| Policy configuration | YAML | `configs/policy.yaml` / `configs/tuned_policy.yaml` | Feature toggles (`use_dual_prices`, `use_observe`, `use_cvar`), weights, replan trigger thresholds. |
| Engine state (`init`/`step`) | Python Protocol | `witness_m3.stubs.StubEngine` (swappable for `m2-physics`) | Supplies `(H, W)` `state`, `fuel`, `intensity_kw_m`, `arrival_time_s`, wind speed/dir. |
| `ArrivalFields` | Dataclass / `.npz` | `schemas/arrival_fields.schema.json` (`StubArrivalFields` now, `m2-physics` later) | `p20`, `p50`, `p80`, `burn_prob`, optional ensemble `members` list for CVaR & EVOI. |
| Dual prices (optional) | JSON | `fixtures/oracle_duals_sample.json` | LP relaxation shadow prices (`cell_duals`, `edge_duals`, `unit_budget_dual`) from `julia/oracle`. |

## 2. Outputs Produced

| Output | Format | Schema | Evidence Tag |
| --- | --- | --- | --- |
| `Trace` / `Trace.npz` | `.npz` (generated on demand; gitignored) | `schemas/PROVISIONAL_CONTRACT_v0.1.md` §4 | `simulated` |
| `Actions` log | JSON | `schemas/actions.schema.json` | `simulated` |
| `Metrics.json` | JSON | `schemas/metrics.schema.json` | `simulated` |
| Containment cut plan | JSON (`witness-cut` CLI) | `rust/cut/src/lib.rs` `CutSolution` | `derived` |
| Oracle gap report | Markdown + JSON | `results/oracle_gap.md`, `results/oracle_gap_summary.json` | `simulated` |
| LP dual shadow prices | JSON | `fixtures/oracle_duals_sample.json` | `derived` |
| Frozen tuned policy | YAML | `configs/tuned_policy.yaml` | `simulated` |
| Tuning & eval logs | JSON | `results/tuning_log.json`, `results/eval_summary.json` | `simulated` |
| Fixture manifest | JSON | `fixtures/manifest.json` | `simulated` |

## 3. How to Run Standalone (100% Offline)

From the repository root:

```bash
# Python unit + contract conformance suites
make -C m3-decision test
make -C m3-decision conformance

# Build & test Rust containment-line planner + proptest fuzz suite
make -C m3-decision test-rust

# Run Kani bounded model-checking proofs (CBMC)
make -C m3-decision verify-kani

# Re-run 2,000-instance Julia JuMP/HiGHS oracle gap benchmark
make -C m3-decision oracle-gap

# Regenerate deterministic local *.npz and JSON fixtures
make -C m3-decision fixtures
```

### Direct CLI Usage — Rust Containment Cut Planner

```bash
# Single CutInstance JSON or JSON array batch from file or stdin
./m3-decision/rust/target/release/witness-cut instance.json
./m3-decision/rust/target/release/witness-cut - < instance.json
```

### Direct Python Usage

```python
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.policy import WitnessPolicy
from witness_m3.simulator import run_episode

cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
res = run_episode(cfg, seed=101, policy=WitnessPolicy())
print(res.metrics["metrics"])
```
