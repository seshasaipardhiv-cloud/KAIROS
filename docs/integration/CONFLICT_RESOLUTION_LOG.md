# KAIROS — Conflict Resolution & Reconciliation Log

## 1. Git Merge Conflicts (Automatic & Non-Trivial)

| Merge Step | Source Branch | Conflict Status | Resolution |
| --- | --- | --- | --- |
| `e85978a` | `origin/m2/physics-world-model` (`0b62d78`) | **Auto-merged** (`.gitignore`) | Retained both `data/real_progression/` (Phase 5.2) and M2's `**/target/`, `/m2-physics/.cargo-home/`. Verified directly after merge. |
| `665d575` | `origin/m3/witness-core` (`5cbf66e`) | **Clean merge (`0` conflicts)** | M3 modified validation helpers in `m3-decision/witness_m3/contract_v01.py` without touching the authoritative SplitMix64 RNG body in `splitmix64_noise_stub`. Verified against all `1,024` golden vectors in `m2-physics/spec/rng_vectors.json`. |
| `d15e456` | `origin/m3/ml-dispatcher` (`e21d7f5`) | **Clean merge (`0` conflicts)** | Integrated regenerated T0 artifacts and `test_regressions.py` alongside preserved historical metadata in `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`. |

## 2. Scientific & Registry Discrepancies Reconciled

1. **M3 ML Survival Verdict Shifts (`8d3eff9` vs `e21d7f5`):**
   - Historical `8d3eff9` (tag `m3-ml2-v1.0`) reported `Model 10 Adversarial = SURVIVE`, `Model 11 MAPPO = KILL/MARGINAL`, `S7 Distilled = KILL/MARGINAL` against `baseline J = 22.7541`.
   - Regenerated `e21d7f5` (full 18/18 horizon, strict audit fixes `#1–#23`, no teleportation, `max_move_cells_per_step=10.0`) reported `tuned_heuristic J = 101.2908`, `full_rollout J = 23.0057`, `AlphaFire = 66.289 (SURVIVE)`, `World Model = 53.8089 (SURVIVE)`, **`Model 10 Adversarial = 66.4675 vs 58.7294 (KILL/MARGINAL)`**, **`Model 11 MAPPO = 61.5411 (SURVIVE)`**, **`S7 Distilled = 66.438 (SURVIVE)`**.
   - **Resolution:** Preserved **both** blocks separately inside `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json` (`preserved_v1_models` + `m3_ml_e21d7f5_regenerated_t0`) rather than silently overwriting historical metrics.
2. **Authoritative M2 Python vs New M2 Rust Components (`0b62d78`):**
   - `m2-physics/py/` and `m2-physics/ml/` had **0 lines changed** between `4c31cca` and `HEAD`, so Phase 5/5.1/5.2 baselines are 100% unchanged.
   - New Rust crates (`m2-physics/rust/{engine,planner,filter}`) are registered separately under `newly_integrated_m2_rust_and_track_b`, keeping Track B's **negative finding** (arrival MAE worse in `8/8` settings: `6.685` vs `5.990 min`; `ESS < 0.1` in `77/96` runs) prominent.
3. **E2E Smoke Script Integration Fixes (found & resolved during execution):**
   - `PlanSnapshot` / `evaluate_replan_triggers` keyword signatures (`wind_speed_mps`, keyword-only args, `(should_replan, reasons)` tuple) aligned directly to `m3-decision/witness_m3/replan.py`.
   - `ConvLSTM4Head` loader updated from `cell.conv.weight` (`enc_ch=24`) to `frame_enc.0.weight` (`in_ch=20, enc_ch=24, hid_ch=32`) with `predict_torch_temporal()` train-only normalization, loading the actual trained `convlstm_4head.pt` checkpoint on CPU (`dl_expected_new_60m=218.509`, hybrid `0.9*phys + 0.1*dl = 132.626`).
4. **Windows Host Toolchain Limitations (Not Hidden):**
   - `cargo`/`rustc` and `julia` are absent on this Windows laptop (`witness-cut` binary unbuilt → 5 `FileNotFoundError`s in `m3-decision/tests/test_audit_regressions.py`; M2 Rust crates verified on Linux/CI).
   - `duckdb` is absent locally (3 collection errors in `m1-data/tests/`; non-duckdb suite passes `30/30`).
