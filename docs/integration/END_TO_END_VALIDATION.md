# KAIROS — End-to-End Validation & Integration Test Report

**Branch:** `kairos/full-project-integration` | **Evidence Scope:** Synthetic smoke workflow + automated unit/regression/contract suites + offline browser audit (**zero real-world operational field validation claimed**).

## 1. 18-Step Synthetic Operational Smoke Test (`scripts/integration/run_e2e_operational_smoke.py`)

- **Artifact:** [`experiments/integration/e2e_operational_smoke.json`](../../experiments/integration/e2e_operational_smoke.json) + [`m4-platform/dist/integration_data.json`](../../m4-platform/dist/integration_data.json) (`5.8 KiB`)
- **Result:** **`18/18` steps** (`17 PASS`, `1 READY` bundle handoff verified live in browser below) in **`11.18 s`** on CPU-only offline execution.
- **Determinism:** Identical digest **`0a4f32f14d483f8f07be4f8e6e34d8bf12825516d1229dc061ec553d3e4a4604`** across repeat runs (verified automatically in `tests/integration/test_unified_integration.py::test_e2e_operational_smoke_deterministic`).
- **Blind Isolation & Real-World Flag:** `blind_data_accessed = false`, `real_world_validation = false`.
- **Key Measured Step Outputs (`E2E_INTEGRATION_R1`, `32×32`, `100 m`, `10 min`, `R1_grass_windy`):**
  - Steps 1–3: `21,436` packets generated, `0` contract errors, `7,937` packets available at `t=140 min` (`13,499` future packets strictly excluded).
  - Steps 4–6: Prior burning mean `0.03727` → obs-assimilated shift `l1 = 0.00114`; expected `+30m = 64.667` cells, `+60m = 123.083` cells (`monotonic_n6_ge_n3 = true`).
  - Step 7: Loaded trained `experiments/phase5/models/convlstm_4head.pt` on CPU (`in=20, enc=24, hid=32`), `dl_expected_new_60m = 218.509`, `physics_t2c = 123.083`, `hybrid (0.9 phys + 0.1 dl) = 132.626`.
  - Steps 8–12: `p20 <= p50 <= p80` (`569` reached cells, mean spread `26.41 min`); `513` reachable cells for sample ground unit (`10.0 min` safety margin); `P3_RiskAware_CVaR_VOI` `J = 956.637`, `6` active units, `1` scout (`4` cells observed), **`0` safety violations, `0` assignment conflicts**.
  - Steps 13–15: At `t=170 min`, `1,939` newly arrived delayed packets assimilated (`11,560` future excluded), `replan_triggers = ["wind_shift_gt_30deg"]`, replanned `J = 944.637` (`delta_J_net_voi_vs_t1 = 11.5`, `0` safety violations).
  - Steps 16–17: **`1,024/1,024`** SplitMix64 RNG golden vectors verified; M2 `Trace.npz`, M3 `Trace.npz`, and M3 `Metrics.json` all pass `m4-platform/tools/witness_validate.py`.

## 2. Full Integration Test Campaign Results

| Suite | Passed | Failed | Skipped / Blocked | Notes |
| --- | ---: | ---: | ---: | --- |
| `python -m compileall` (all modules) | OK | 0 | 0 | Clean exit `0` |
| `m1-data/tests/` (non-duckdb) | 30 | 0 | 3 files blocked | `test_conformance.py`, `test_regressions.py`, `test_s5_provenance.py` need `duckdb` (absent locally) |
| `m1-data/ml/tests/` | 25 | 0 | 0 | Exit `0` (deprecation warnings from `torch.jit.trace` only) |
| `m2-physics/tests/` | 19 | 0 | 0 | Exit `0` (all golden vectors & physics checks pass) |
| `m2-physics/ml/tests/` | 6 | 0 | 0 | Exit `0` |
| `m3-decision/tests/` | 60 | 5 | 2 skipped | All 5 failures are strictly `FileNotFoundError` for unbuilt `m3-decision/rust/target/release/witness-cut` (no Cargo/Rust on this Windows host) |
| `m3-decision/ml/tests/` (non-ONNX) | 25 | 0 | 1 file blocked | `test_s8_export_parity.py` needs `onnx` (absent locally) |
| `m4-platform/tests/` | 22 | 0 | 0 | Exit `0` |
| `m4-platform/ui/tests/*.mjs` (`node --test`) | 4 | 0 | 0 | Offline WASM policy + mock engine + workspace tests pass |
| `rigor`, `kairos_phase5`, `kairos_phase5_1`, `kairos_phase5_2`, `tests/integration` | 44 | 0 | 0 | Includes RNG 1,024 parity, `wildfire_multimodal_instruct` exclusion, BLIND guard, future-leakage block, deterministic E2E |
| **Total** | **235** | **5** *(missing Rust bin)* | **2 skipped, 4 blocked files** *(duckdb/onnx)* | **Zero Python logic or contract failures** |

## 3. Offline Dashboard, Syntax & Security Verification
- **`node --check`** on inline `<script>` from `m4-platform/dist/kairos_master.html`: **exit `0`**.
- **Secret, personal-path & conflict-marker scan** across `docs/integration/`, `scripts/integration/`, `tests/integration/`, `experiments/integration/`, `kairos_master.html`, `integration_data.json`, both V2 registries, and `README.md`: **`0` hits**.
- **Offline Browser Audit (`http://127.0.0.1:8080/kairos_master.html`, `blackout.html`, `replay.html`):** Verified **`0` console errors, `0` failed requests, `0` 404s, `0` external requests**. HTTP `200` confirmed for `kairos_master.html`, `phase5_master_data.json`, `phase5_1_data.json`, `phase5_2_data.json`, `integration_data.json`, `blackout.html`, `blackout_data.json`, and `replay.html`. All 3 new integration tables (M2 Track B S8, M3 ML T0 regen, 18-step E2E smoke) rendered cleanly with zero `NaN`/`undefined`/`Error` strings.
