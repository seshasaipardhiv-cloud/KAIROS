# KAIROS — M3 Contribution Traceability (`m3/witness-core` & `m3/ml-dispatcher`)

**Integration Branch:** `kairos/full-project-integration` (`HEAD` base `7885e7d`)
**Verified Ancestors:** `5cbf66e` (`origin/m3/witness-core`), `e21d7f5` (`origin/m3/ml-dispatcher`), `8d3eff9` (tag `m3-ml2-v1.0`).

## 1. Ancestry & File-Level Verification

| Source Branch | Commit SHA | Merge Commit | Primary Scope Verified Present |
| --- | --- | --- | --- |
| `origin/m3/witness-core` | `5cbf66e` | `665d575` | Third-pass audit `B-01..B-37` (`36` files, `+2475/-669`): `rust/cut/src/{lib,main,state_model}.rs`, `julia/oracle/src/oracle.jl`, `witness_m3/{assignment,baselines,config,contract,contract_v01,cut_bridge,metrics,observe,pathing,policy,safety,units}.py`, `tests/test_audit_regressions.py` |
| `origin/m3/ml-dispatcher` | `e21d7f5` | `d15e456` | Edge-case audit `#1–#23` (`57` files, `+1157/-429`): `ml/src/witness_ml/{adversarial,alphafire,baselines,config,contract,distill,export_onnx,mappo,representation,repro,safety,world_model}.py`, `ml/tools/train_all.py`, `ml/tests/test_regressions.py`, regenerated `ml/artifacts/*` |

## 2. Reconciled M3 Survival Status (No Silent Overwrites)

Both historical (`8d3eff9`, tag `m3-ml2-v1.0`) and regenerated T0 (`e21d7f5`, full `18/18` horizon, `max_move_cells_per_step=10.0`, config hash `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`) records are preserved separately in [`KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`](../../KAIROS_UNIFIED_MODEL_REGISTRY_V2.json):

| Model | `8d3eff9` (Historical Tag `m3-ml2-v1.0`) | `e21d7f5` (Active Regenerated T0, `18/18` Steps) | Operational Interpretation |
| --- | --- | --- | --- |
| **Model 8: AlphaFire** | `J=0.2736` (`SURVIVE`) | `J=66.289` vs `101.2908` (`CVaR=197.0823`, **`SURVIVE`**) | Beats tuned heuristic; `44` OOD fallbacks safely revert to heuristic |
| **Model 9: World Model** | `J=0.5025` (`SURVIVE`) | `J=53.8089` vs `101.2908` (`CVaR=160.642`, **`SURVIVE`**) | Best learned `e21d7f5` policy; open-loop MSE drifts h2–h5 (needs `DriftMonitor`) |
| **Model 10: Adversarial** | `J=48.1414` (`SURVIVE`) | `J=66.4675` vs `58.7294` (`CVaR=197.3707`, **`KILL/MARGINAL`**) | **Flipped.** Trails uniform-trained AlphaFire (`robustness_gain_J=-7.7381`) |
| **Model 11: MAPPO (cmp)** | `J=27.966` (`KILL/MARGINAL`) | `J=61.5411` vs `101.2908` (`CVaR=183.536`, **`SURVIVE`**) | **Flipped.** Comparison baseline (`comparison_baseline_not_novelty`) |
| **S7: Distilled Policy** | `J=26.3265` (`KILL/MARGINAL`) | `J=66.438` vs `66.289` (`CVaR=197.0823`, **`SURVIVE`**) | **Flipped.** Fast `p50=2.157ms` student with `69` search/OOD fallbacks |

- **No contradictory active statuses:** `preserved_v1_models` explicitly labels `8d3eff9` as historical; `m3_ml_e21d7f5_regenerated_t0` holds the active T0 audit record.
- **RNG Parity:** `m3-decision/witness_m3/contract_v01.py::splitmix64_noise_stub` matches `m2-physics/py/rng.py::noise` on **`1,024/1,024`** golden vectors (e.g., `(42, 1, 2, 3) → 7251016025068861108`).
- **Remaining Local Blockers:** `witness-cut` Rust binary is unbuilt on this Windows host (no `cargo`/`rustc`), causing `5` `FileNotFoundError` failures in `m3-decision/tests/test_audit_regressions.py`; `onnx` is absent locally, blocking collection of `m3-decision/ml/tests/test_s8_export_parity.py`. Both run in Linux CI (`.github/workflows/ci.yml`).
