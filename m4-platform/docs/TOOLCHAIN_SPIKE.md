# Offline Toolchain Spike Report (`m4-platform`)

> **Date:** 2026-12-19  
> **Host measured:** Windows (AMD64), zero network access assumed at runtime.  
> **Policy:** No invented benchmarks or target claims; only measured local availability is recorded.

## Measured Environment

| Tool | Status | Measured Version / Path |
| --- | --- | --- |
| Python | Available | `3.11.9` (`C:\Users\sesha\AppData\Local\Programs\Python\Python311\python.exe`) |
| `numpy` | Available | `2.4.6` |
| `scipy` | Available | `1.17.1` |
| `matplotlib` | Available | `3.11.2` |
| `jsonschema` | Available | `4.26.0` |
| `pyarrow` | Available | `25.0.1` |
| `pandas` | Available | `3.0.6` |
| `pytest` | Available | `9.1.1` |
| `PyYAML` | Available | `6.0.3` |
| Node.js | Available | `v26.4.0` (`C:\Program Files\nodejs\node.exe`) |
| npm | Available | `11.17.0` |
| `cargo` / `rustc` | **MISSING** | Not installed on this host |
| `julia` | **MISSING** | Not installed on this host |
| `zig` | **MISSING** | Not installed on this host |
| `mojo` | **MISSING** | Not installed on this host |
| `make` | **MISSING** | Not installed on this host (use direct Python/Node commands on Windows) |
| `tsc` / `esbuild` | **MISSING** | Not installed globally; Node `v26.4.0` handles TS execution/stripping offline |

## Go / No-Go per Language

| Language | Decision | Rationale | Exact Offline Build / Test Command |
| --- | --- | --- | --- |
| **Python 3.11** | **GO** | Full scientific stack already installed offline (`numpy`, `scipy`, `matplotlib`, `jsonschema`, `pyarrow`, `pandas`, `pytest`). | `python -m pytest -q` |
| **TypeScript (Canvas 2D UI + Worker)** | **GO** | Zero-runtime-dependency offline build via `node ui/build.mjs` using installed Node `v26.4.0`. No npm downloads or CDN required. | `node ui/build.mjs` |
| **Rust / WASM (`engine.wasm`)** | **CONDITIONAL / NO-GO on this host** | `cargo`/`rustc` missing locally. Contract types are code-generated (`witness_platform/generated/contract_types.rs`) and UI includes `engine_bridge.ts` + mock JS engine so M4 stays unblocked until M2 installs Rust + vendored crates. | `cargo build --offline --release --target wasm32-unknown-unknown` *(once toolchain & vendor crates exist)* |
| **Julia** | **NO-GO on this host** | `julia` and local Julia depot are missing. Generated types provided at `witness_platform/generated/contract_types.jl`. | `julia --project=. -e 'using Pkg; Pkg.offline(true); Pkg.test()'` *(once Julia + depot exist)* |
| **Mojo / Zig** | **NO-GO** | Neither compiler is installed; adds toolchain risk with no offline store on this host. | N/A |

## Offline Vendoring Gaps (`[VERIFY]`)

Because this host does not have `cargo`, `julia`, `zig`, `mojo`, or pre-downloaded wheelhouse/npm caches:
- **Python wheelhouse (`vendor/wheelhouse/`):** Populate once on a networked machine using `python tools/vendor_toolchain.py --download-wheels`, then install strictly offline with `pip install --no-index --find-links vendor/wheelhouse -r requirements.txt`.
- **Rust crates (`vendor/cargo/`):** Run `cargo vendor vendor/cargo` in `m2-physics/` once Rust is installed; add `.cargo/config.toml` pointing `crates-io` to `vendor/cargo`.
- **Julia depot (`vendor/julia/`):** Instantiate once with internet, then run with `JULIA_DEPOT_PATH=$PWD/vendor/julia` and `Pkg.offline(true)`.
- **npm offline store:** Not required for `m4-platform/ui` because it has **zero runtime or build-time npm dependencies**.
