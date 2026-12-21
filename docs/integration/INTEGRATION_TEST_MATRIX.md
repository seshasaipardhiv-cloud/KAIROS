# KAIROS — Integration Test Matrix (Closure Audit)

**Branch:** `kairos/full-project-integration` | **Host:** Windows (`Python 3.11`, `Node 22`, CPU-only `torch 2.14.1+cpu`; no `cargo`, `rustc`, `julia`, `docker`, WSL distros, `duckdb`, or `onnx`).

| Suite / Check | Passed | Failed | Skipped | Collection-Blocked | Environment Blocker / Root Cause |
| --- | ---: | ---: | ---: | ---: | --- |
| `python -m compileall` (all modules) | OK | 0 | 0 | 0 | Clean exit `0` |
| `m1-data/tests/` (non-duckdb) | 30 | 0 | 0 | 3 files | `duckdb` absent locally (`test_conformance.py`, `test_regressions.py`, `test_s5_provenance.py`). Runs in Linux CI (`m1-data/requirements.txt`). |
| `m1-data/ml/tests/` | 25 | 0 | 0 | 0 | Clean exit `0` (`torch.jit.trace` deprecation warnings only). |
| `m2-physics/tests/` (Python reference) | 19 | 0 | 0 | 0 | All RNG golden vectors & physics checks pass. |
| `m2-physics/ml/tests/` | 6 | 0 | 0 | 0 | Clean exit `0`. |
| `m2-physics/rust/{engine,planner,filter}` | 0 *(local)* | 0 | 0 | — | **Environment-blocked locally:** no `cargo`/`rustc`, WSL, or Docker on Windows host. Reproduce on Linux with `make -C m2-physics test conformance`. |
| `m3-decision/tests/` | 60 | 5 | 2 | 0 | **Environment-blocked (`5` `FileNotFoundError`):** `m3-decision/rust/target/release/witness-cut` unbuilt on Windows host. Runs in Linux CI (`.github/workflows/ci.yml` installs Rust & builds `--release`). |
| `m3-decision/ml/tests/` (non-ONNX) | 25 | 0 | 0 | 1 file | `onnx` absent locally (`test_s8_export_parity.py`). Runs in Linux CI (`onnx`, `onnxruntime`, `onnxscript`). |
| `m4-platform/tests/` | 22 | 0 | 0 | 0 | Clean exit `0`. |
| `m4-platform/ui/tests/*.mjs` (`node --test`) | 4 | 0 | 0 | 0 | Offline WASM policy + mock engine + workspace pass. |
| `rigor`, `phase5`, `phase5_1`, `phase5_2`, `tests/integration` | 44 | 0 | 0 | 0 | Includes `1,024` RNG parity, `wildfire_multimodal_instruct` exclusion, BLIND guard, future-leakage block, deterministic E2E. |
| 18-Step E2E Operational Smoke (`scripts/integration/run_e2e_operational_smoke.py`) | 17 PASS + 1 READY | 0 | 0 | 0 | `11.18 s`, deterministic digest `0a4f32f14d483f8f`; Step 18 `READY` = bundle emitted, verified live in browser. |
| `node --check` (`kairos_master.html` inline JS) | OK | 0 | 0 | 0 | Exit `0`. |
| Offline Browser (`kairos_master`, `blackout`, `replay`) | OK | 0 | 0 | 0 | HTTP `200`, `0` console errors, `0` 404s, `0` external requests. |
| Secret / Personal-Path / Conflict-Marker Scan | 0 hits | 0 | 0 | 0 | Clean across all new/modified files. |
| **Pytest + Unittest + Node Totals** | **235** | **5** *(env: Rust bin)* | **2** | **4 files** *(env: duckdb/onnx)* | **Zero genuine Python logic or contract failures.** |

## Exact CI Commands Needed to Close Local Toolchain Gaps
1. **Rust `witness-cut` & M2 crates:** Linux/CI with `dtolnay/rust-toolchain@stable` → `cargo test --offline --locked` in `m2-physics/rust/{engine,planner,filter}` and `cargo test && cargo build --release` in `m3-decision/rust`.
2. **DuckDB:** `pip install -r m1-data/requirements.txt` → `make -C m1-data test conformance`.
3. **ONNX:** `pip install onnx onnxruntime onnxscript` → `make -C m3-decision/ml test conformance`.
