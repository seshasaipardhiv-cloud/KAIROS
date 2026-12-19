# KAIROS_INTEGRATION_REPORT.md

> **Branch:** `kairos/integration` | **HEAD:** `d31baa91e025ac37aa68297723f7f99e6b3e2ea3` (based on `origin/main` `27dd0bd`) | **Preserved tags:** all 12 milestone tags intact (incl. `m1-ml2-v1.0` → `714771e`)
> **Remote synchronization:** All 6 completed remote branches merged locally with `--no-ff --no-edit` (**0 conflicts**); local M1 audit, `FireMAE v2`, `m2-physics/ml/`, root reports, and `m4-platform/work/` restored (**18/18 `.pt` checksums verified**). **No push performed.** See [KAIROS_GITHUB_INTEGRATION_REPORT.md](KAIROS_GITHUB_INTEGRATION_REPORT.md) for full details.

## 1. GitHub Remote Branch & PR State

| Branch | Latest Commit | Tags | Integration State |
| --- | --- | --- | --- |
| `origin/main` | `27dd0bd` | — | Frozen `CONTRACT_v0.1.md` + scaffold |
| `origin/m1/data-pipeline` | `31d505e` | `m1-v0.1`, `m1-v0.2`, `m1-v1.0` | **Ahead of local base** (`b305134`); 0 overlap with `m1/ml2-models` |
| `origin/m1/ml2-models` | `714771e` | `m1-ml2-v1.0` | Local working tree holds uncommitted audit + `FireMAE v2` + `m2-physics/ml/` |
| `origin/m2/physics-world-model` | `05d4e53` | `m2-spec-v0.1` | Authoritative `spec/physics.md`, `spec/rng.md`, Python engine, 10/10 audit; **0 overlap** with local `m2-physics/ml/` |
| `origin/m3/witness-core` | `96d4e24` | `m3-v0.1..v0.3` | Complete Rust/Kani/Julia/Python core + `contract_v01.py` |
| `origin/m3/ml-dispatcher` | `8d3eff9` | `m3-ml2-v1.0` | Complete Models 8–11 + survival table (`AlphaFire`, `WorldModel`, `Adversarial` `SURVIVE`) |
| `origin/m4/platform-foundation` | `d5b1fe7` | `m4-v0.1`, `m4-v0.2`, `m4-v1.0` | **PR #1 OPEN** (CI 5/5 green) |

## 2. Member 3 Integration & Contract Compatibility

- **Verified directly on merged `kairos/integration`:**
  - `m3-decision/witness_m3/contract_v01.py` exports `Trace.npz`, `Landscape.npz`, `Weather.npz`, `Scenario.json`, and `Metrics.json` that **all pass `m4-platform/tools/witness_validate.py` (`rc=0`)**.
  - Merging `origin/m3/ml-dispatcher` after `origin/m3/witness-core` produced **0 overlapping files and 0 conflicts** (all M3 ML code resides under `m3-decision/ml/`).
  - **Verified interop fixes (all green):**
    1. **M3 RNG contract mismatch FIXED:** `splitmix64_noise_stub()` updated to sequential SplitMix64 per `m2-physics/spec/rng.md` v0.1 (`noise(42, 1, 2, 3) == 7251016025068861108`, **1,024 / 1,024** `rng_vectors.json` match).
    2. **M2 `Trace.npz` → M4 `witness_validate.py` FIXED:** `_decode_trace_meta_entry()` handles raw UTF-8 `bytes`, `bytearray`, `memoryview`, `str`, NumPy scalars, and 0-d/1-el/`uint8` arrays; all 3 M2 fixtures (`calm-circle`, `north-wind`, `barrier-spotting`) now validate `rc=0`.
    3. **Windows `WinError 32` cleanup FIXED:** `m3-decision/tests/test_contract_v01_adapter.py` now uses `with np.load(...) as loaded:`.
    4. **M3 `.pt` checkpoints recovered offline:** All 5 `.pt` checkpoints regenerated in `m3-decision/ml/work/weights/` (`config_hash` exact match, `reload_max_abs_diff = 0.0`); see [KAIROS_MODEL_AVAILABILITY.md](KAIROS_MODEL_AVAILABILITY.md).
  - **Local M1→M2 pipeline check (prior to merge):** `M1(DataDefectModel + FireMAE v2 + FireNP) → M2(mtt_dijkstra + EikonalOperator + PosteriorGenerator + SMC) → Contract v0.1 ArrivalFields.npz` passed cleanly offline (`arr_dij=48.38m`, `arr_op=47.74m`, `SMC IoU=0.978`, `MAE=0.023`, `cov90=0.977`).

## 3. Member 3 Survival Summary (Read Directly from `origin/m3/ml-dispatcher`)

- **SURVIVE:** `Model 8: AlphaFire` (`mean_J=0.2736` vs `tuned_heuristic=22.7541`), `Model 9: World Model` (`0.5025` vs `22.7541`), `Model 10: Adversarial` (`48.1414` vs `47.9281`), zero safety-gate violations (`simulated-trained`).
- **KILL/MARGINAL:** `Model 11: MAPPO` (`27.966`), `S7: Distilled Policy` (`26.3265`).
