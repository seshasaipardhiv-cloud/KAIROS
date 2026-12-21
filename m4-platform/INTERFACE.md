# INTERFACE — `m4-platform`

## Purpose

Member 4 owns **contracts tooling, offline toolchain verification, statistical evaluation harness, experiment suites, Canvas 2D zero-network UI, WASM/worker engine bridge, replay & docs generation, and twist drill tooling**.

All runtime paths are **100% offline** (no network, CDN, tiles, external fonts, or LLM calls) and **grid/dt agnostic** (always read from config, never hardcoded).

## Inputs Consumed (Contracts v0.1)

| Artifact | Format | Provenance / Notes |
| --- | --- | --- |
| `contracts/CONTRACT_v0.1.md` | Markdown | Frozen contract source of truth |
| `Landscape.npz` + `landscape_meta.json` | NPZ + JSON | Validated against schema; per-layer `tag in {observed, derived, forecast, simulated}` |
| `Weather.npz` | NPZ | Time series per `dt_min`; `wind_to_deg` convention |
| `Scenario.json` | JSON | Grid config, seed (`uint64`), ignitions, unit specs |
| `SimState` | NPZ / JSON | Per-tick grid state |
| `Actions` | JSON list | Per-tick dispatcher actions |
| `Trace.npz` + `meta.json` | NPZ + JSON | `state_t`, `arrival_min`, `units`, `run_hash` |
| `Observation.json` | JSON | Sparse/masked sensor observation (`mask == 0` is NEVER no-fire) |
| `ArrivalFields.npz` | NPZ | `p20_min`, `p50_min`, `p80_min`, `burn_prob`, optional `path_betweenness` |
| `Metrics.json` | JSON | Run-level metrics + `run_hash` |
| `engine.wasm` *(future from M2)* | WASM | Optional drop-in behind `ui/src/worker.ts` / `ui/src/engine_bridge.ts` |

## Outputs Produced

- `witness_platform/contracts/schemas/*.schema.json` — Draft-2020-12 JSON Schemas
- `witness_platform/generated/` — Generated contract types for Python, Rust, Julia, TypeScript
- `tools/witness_validate.py` (`witness-validate` CLI) — Contract validator (JSON, NPZ, Arrow/Parquet, `run_hash`)
- `tools/mock_runs.py` — Deterministic mock `Landscape.npz`, `Weather.npz`, `Scenario.json`, `Trace.npz`, `Metrics.json`, `Observation.json`, `ArrivalFields.npz`
- `results/` — `summary.csv`, `deltas.csv`, `eval_summary.json`, `forest_plot.png`, `results.md`, `experiments.json`
- `ui/dist/app.js` — Zero-network bundled Canvas 2D UI + worker/WASM bridge
- `dist/replay.html` — Single-file self-contained offline replay HTML embedding `results/*.json` + mock trace + UI bundle
- `docs/TOOLCHAIN_SPIKE.md`, `docs/METHODOLOGY.md`, `docs/ASSUMPTIONS.md`, `docs/JUDGES_GUIDE.md`
- `tools/twist_drill.py` + `tools/airplane_mode_gate.py`

## How to Run (Offline)

On Linux/macOS (or Windows with GNU `make`):

```bash
make -C m4-platform test
make -C m4-platform conformance
make -C m4-platform offline-build
make -C m4-platform mock
make -C m4-platform eval
make -C m4-platform experiments
make -C m4-platform ui
make -C m4-platform replay
make -C m4-platform docs
make -C m4-platform twist
```

On Windows without `make` (run from `m4-platform/`):

```powershell
python -m pytest -q
python tools/witness_validate.py --help
python tools/mock_runs.py --out work/mock_runs
python tools/run_eval.py --runs work/mock_runs --out results
python tools/run_experiments.py --out results
node ui/build.mjs
python tools/build_replay.py --results results --mock work/mock_runs --ui ui/dist/app.js --out dist/replay.html
python tools/generate_docs.py --results results --out docs
python tools/claims_check.py --root .
python tools/twist_drill.py --out work/twist
```

## Provenance Tags

Every data layer and rendered UI overlay carries one of: `observed`, `derived`, `forecast`, `simulated`. Mock outputs are explicitly tagged `simulated`.
