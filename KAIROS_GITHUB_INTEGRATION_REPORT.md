# KAIROS GitHub Integration Report

> **Integration branch:** `kairos/integration`
> **Base:** `origin/main` (`27dd0bd`)
> **Merge HEAD:** `d31baa91e025ac37aa68297723f7f99e6b3e2ea3` (plus local integration bug fixes and documentation updates)
> **Date:** 2026-12-19
> **Push status:** Not staged, not committed beyond the 6 local `--no-ff` merge commits, not pushed.

## 1. Integrated Remote Branches & Tags

All six completed remote branches were merged cleanly (`--no-ff --no-edit`) onto `kairos/integration` with **0 git merge conflicts**.

| Order | Remote Branch | Remote Commit | Merge Commit on `kairos/integration` | Preserved Tag(s) |
| :---: | --- | --- | --- | --- |
| 1 | `origin/m1/data-pipeline` | `31d505e` | `b098b8f` | `m1-v0.1` (`2bcaef6`), `m1-v0.2` (`b6cc24a`), `m1-v1.0` (`4d0156f`) |
| 2 | `origin/m1/ml2-models` | `714771e` | `b4fe2a2` | `m1-ml2-v1.0` (`714771e`) |
| 3 | `origin/m2/physics-world-model` | `05d4e53` | `d125cd4` | `m2-spec-v0.1` (`c7093b5`) |
| 4 | `origin/m3/witness-core` | `96d4e24` | `1ece6b6` | `m3-v0.1` (`dbfcc2c`), `m3-v0.2` (`f07f1df`), `m3-v0.3` (`eb6ef6f`) |
| 5 | `origin/m4/platform-foundation` | `d5b1fe7` | `667bd2d` | `m4-v0.1` (`19145af`), `m4-v0.2` (`1cdf063`), `m4-v1.0` (`ed37b3a`) |
| 6 | `origin/m3/ml-dispatcher` | `8d3eff9` | `d31baa9` | `m3-ml2-v1.0` (`8d3eff9`) |

- **Open PR #1:** `m4/platform-foundation` -> `main` remains **OPEN** and untouched on GitHub (CI 5/5 green on `d5b1fe7`).
- **Conflict check:** `origin/m3/ml-dispatcher` keeps all files under `m3-decision/ml/`, so merging after `origin/m3/witness-core` produced **0 overlapping files** and **0 conflicts**.

## 2. Preserved Backups & Checkpoints

- **Scratch backup:** `<ARTIFACT_DIR>\scratch\kairos_backup` (`470` files, `18` `.pt` weights, `sha256_manifest.json` 63,218 bytes).
- **Git stash (preserved, not dropped):** `stash@{0}: On m1/ml2-models: pre-kairos-integration-backup`.
- **M1/M2 `.pt` & artifact checksums:** `18/18` `.pt` weights verified; `ok=51, fail=0` across `m1-data/ml/artifacts` and `m2-physics/ml/artifacts`.
- **M3 `.pt` checkpoints recovered offline:** All 5 PyTorch `.pt` files (`alphafire.pt`, `world_model.pt`, `alphafire_adversarial.pt`, `mappo.pt`, `distilled_policy.pt`) regenerated reproducibly into git-ignored `m3-decision/ml/work/weights/` with exact `config_hash` match (`2582cb71c36f56e0...`), `reload_max_abs_diff = 0.0`, and held-out eval recorded in [KAIROS_MODEL_AVAILABILITY.md](KAIROS_MODEL_AVAILABILITY.md). Historical `m3-decision/ml/artifacts/MANIFEST.json` preserved untouched; 5 `.onnx` files cannot be regenerated locally because `onnx` is not installed offline.
- **Pre-existing user work:** `m4-platform/work/` preserved untouched.

## 3. Integration Bugs Fixed

1. **M2 `Trace.npz` -> M4 `witness-validate` (`validators.py`):**
   - Replaced unconditional `.item()` with `_decode_trace_meta_entry()` supporting `bytes`, `bytearray`, `memoryview`, `str`, `np.str_`, `np.bytes_`, 0-d/1-element NumPy arrays, and 1D `uint8` byte buffers, with strict UTF-8 decoding, JSON object validation, and clean error reporting in `validate_file()`.
   - Added `test_trace_meta_parsing_representations_and_malformed` in `m4-platform/tests/test_contracts.py`.
   - Verified all 3 M2 fixtures (`calm-circle`, `north-wind`, `barrier-spotting`) validate `rc=0`.
2. **M2 / M3 RNG contract mismatch (`m3-decision/witness_m3/contract_v01.py`):**
   - Updated `splitmix64_noise_stub()` (retaining legacy symbol name for backward compatibility) to implement the approved sequential SplitMix64 mixing from `m2-physics/spec/rng.md` v0.1.
   - Added `test_rng_matches_m2_golden_vectors` verifying **1,024 / 1,024** rows of `m2-physics/spec/rng_vectors.json` plus `splitmix64_noise_stub(42, 1, 2, 3) == 7251016025068861108`.
3. **Windows `Trace.npz` cleanup (`m3-decision/tests/test_contract_v01_adapter.py`):**
   - Wrapped `np.load(t_path, allow_pickle=False)` in a `with` context manager, eliminating `PermissionError: [WinError 32]`.
4. **Portable documentation (`m4-platform/docs/TOOLCHAIN_SPIKE.md`):**
   - Replaced personal Python executable path with `<PYTHON_HOME>\python.exe`.

## 4. Test Suite Execution Results (Post-Fix)

| Suite | Command Scope | Result | Exit | Notes |
| --- | --- | --- | :---: | --- |
| `m1-data` (full) | `pytest` | 3 collection errors | `2` | Env blocker: `ModuleNotFoundError: No module named 'duckdb'` (`test_conformance.py`, `test_regressions.py`, `test_s5_provenance.py`). |
| `m1-data` (unblocked) | `pytest` ignoring 3 `duckdb` files & `ml` | **30 passed** (3.33s) | `0` | Clean. |
| `m1-data/ml` | `pytest` | **25 passed** (8.63s) | `0` | 12 `torch.jit` deprecation warnings. |
| `m2-physics` | `unittest discover -s tests` | **19 passed** (0.039s) | `0` | Pure stdlib; **1,024/1,024** RNG vectors match. |
| `m2-physics/ml` | `pytest` | **6 passed** (1.56s) | `0` | Clean. |
| `m3-decision` (core) | `pytest -q tests` | **57 passed**, 2 skipped, 3 failed (15.18s) | `1` | Only 3 failures: unbuilt `witness-cut` Rust binary (`cargo` unavailable). Windows `WinError 32` fixed; 1,024/1,024 RNG vectors pass. |
| `m3-decision/ml` (full) | `pytest tests` | 1 collection error | `2` | Env blocker: `ModuleNotFoundError: No module named 'onnx'` (`tests/test_s8_export_parity.py`). |
| `m3-decision/ml` (unblocked) | `pytest --ignore=tests/test_s8_export_parity.py tests` | **16 passed** (3.47s) | `0` | Also `tools/verify_no_network.py`: `rc=0 OK`. |
| `m4-platform` | `pytest` | **22 passed** (9.03s) | `0` | Includes new metadata representation & malformed-JSON regression tests. |

- **Totals across unblocked suites:** **`175 passed`**, `2 skipped`, `3 env-blocked failures` (`cargo`/`witness-cut`), `4 env-blocked collection errors` (`3 duckdb` + `1 onnx`), **`0` implementation failures**.
- **Environment toolchains unavailable offline (not installed):** `duckdb`, `onnx`, `onnxscript`, `cargo`, `rustc`, `julia`, `zig`, `mojo`, `make`, `tsc`, `esbuild`.
- **Other Python checked (read-only):** Python `3.12` on host also lacks `duckdb`, `onnx`, `onnxscript`, `torch`, `pytest`.

## 5. End-to-End Integration & Safety Verification

- **M2 ref engine -> M4 `witness-validate`:** `calm-circle`, `north-wind`, `barrier-spotting` `Trace.npz` all **`rc=0 OK`**.
- **M3 real episode -> M4 `witness-validate`:** `Trace.npz`, `Metrics.json`, `Landscape.npz`, `Weather.npz`, `Scenario.json` all **`rc=0 OK`**.
- **M1/M2 TorchScript CPU load:** `DataDefectModel`, `FireMAE v2`, `FireNP`, `EikonalOperatorV2`, `PosteriorGenerator` load cleanly on CPU.
- **M3 offline check:** `m3-decision/ml/tools/verify_no_network.py` **`rc=0 OK`**.
- **`py_compile`:** `200` files, `0` errors.
- **Secret scan:** `406` files, `0` secret hits.
- **Note on historical remote manifest:** `m3-decision/ml/artifacts/*/train_manifest.json` from tag `m3-ml2-v1.0` retains the original author's build path string for `onnx_path` (left untouched to preserve the tagged manifest).
