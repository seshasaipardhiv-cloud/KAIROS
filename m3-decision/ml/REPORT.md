# m3-decision/ml Report (`m3-ml2`)

Status: **Complete (S1–S8 implemented, second deep audit fixes applied across stubs/OOD/MAPPO/world-model/safety/ONNX/scanners, retrained on T0 CPU over full 18/18 horizon)**.
Tag: **`simulated-trained`** (all models trained strictly against standalone `StubWildfireEngine` / `stub_arrival.py` until Part C integration).

## Survival Table (Tier `T0`, Device `cpu`, Eval Steps `18/18`, Config Hash `70989b6d49a5`)

Frozen criteria: [KILL_CRITERIA.md](KILL_CRITERIA.md) (committed prior to training in `2ac968d`).
Non-ML baselines on held-out eval seeds `9000..9005` (full 18-step horizon, no teleportation, monotonic `burned_ha`, Horn 3×3 terrain, barrier-aware Dijkstra `ArrivalFields`):
- `tuned_heuristic`: `mean_J=100.0208`, `CVaR_0.25(J)=242.5296`, `p95=0.9ms`, `gate_violations=0`
- `full_rollout`: `mean_J=56.6552`, `CVaR_0.25(J)=160.0228`, `p95=20.003ms`, `gate_violations=0`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Model 8: AlphaFire** | `tuned_heuristic` | `75.6831` | `100.0208` | `210.708` | `0` | **SURVIVE** |
| **Model 9: World Model** | `heuristic+persist` | `257.9428` | `100.0208` | `393.6227` | `0` | **KILL/MARGINAL** |
| **Model 10: Adversarial** | `uniform_alphafire` | `262.3982` | `279.0724` | `425.4925` | `0` | **SURVIVE** |
| **Model 11: MAPPO (cmp)** | `tuned_heuristic` | `59.7454` | `100.0208` | `168.3308` | `0` | **SURVIVE** |
| **S7: Distilled Policy** | `alphafire_teacher` | `75.6831` | `75.6831` | `210.708` | `0` | **SURVIVE** |

> **Honest findings (ML Rule v2 #2):**
> - **Model 8 (AlphaFire):** With `OODDetector` now fitted across the full 18-step training horizon, `ood_fallbacks=0` (down from `44`). Search budget scaling is monotonically better (`4->61.2842`, `8->58.387`, `12->53.9872`, `20->51.1299`); scenario-indexed data scaling improves from `4->48.4984` to `16->29.6049`. `p50=83.841ms`, `p95=671.205ms`. Note: search is explicitly labeled 1-ply progressive-widening PUCT with heuristic rollout continuation (matching `rollout_depth` value target horizon).
> - **Model 9 (World Model):** Beats persistence at horizon 1 (`0.041639` vs `0.061104`). Once the OOD misfire stopped masking its actions and off-policy random probes were enabled, open-loop horizon 2–5 MSE still diverged (`0.064 -> 0.337 -> 1.550 -> 6.290`) and CEM MPC scored `257.9428` vs `heuristic=100.0208` — honestly classified **KILL/MARGINAL** (fast-proposal only with `DriftMonitor` re-sync).
> - **Model 10 (Adversarial):** After shifting `stress_multi_ignition` #3 off the road (so all 3 ignitions burn) and aligning `ood_detector` usage, adversarial fine-tuning improved held-out stress `mean_J` by **`+16.6742`** (`262.3982` vs `279.0724`; `worst_J=425.4925` vs `416.3466`), though both slightly trailed `heuristic_stress_mean_J=255.8678`.
> - **Model 11 (MAPPO):** Comparison baseline (`comparison_baseline_not_novelty`). Multi-epoch minibatch PPO (`ppo_epochs=4`, `minibatch_size=32`) now engages clipping (`mean_clip_frac=0.003125`, `return_std_across_updates=1.597423`, `p95=11.409ms`). Scaling curve without full budget shows instability (`[61.1719, 188.2067, 184.1595, 188.2067]`).
> - **S7 (Distilled Policy):** Achieved `p50=1.913ms` vs teacher `83.841ms` (`p95=410.618ms` vs `671.205ms`, `regret_vs_alphafire=0.0`, `fallback_events=25`). Without fallback (`confidence_threshold=0.0`), the 2,017-param student collapses toward `all-hold` (`188.2067`) at larger buffer sizes, demonstrating that the low-confidence search fallback is essential.

## Deep Audit Fixes Applied (Superseding `e21d7f5`)

- **OOD & shared manifest:** Fitted `OODDetector` across the full 18-step training horizon (fixing `burned_frac` `std=1e-4` false triggers); added `min_std=1e-3`; saved `ood_detector` in `artifacts/MANIFEST.json` and passed it consistently across Models 8–11 and S7.
- **Physics, RNG & arrival stub:** Fixed `aspect_rad` to Horn 3×3 (`0=N` clockwise), used `ros_mult`, slope/aspect alignment, and configurable `burnout_steps`/`fuel_burn_rate`/`moist_decay`; fixed `stream_id = 501 + r * cols + c` (no collisions on `cols > 31`); kept `BURNING -> CONTAINED` cells in `burned_ha`/`assets_lost`; guarded `t_contain_min` against never-lit fires; added `build_trace_arrays()` (`units (T, U, 5)`); upgraded `stub_arrival.py` to barrier-aware 8-connected Dijkstra with `trust`-widened quantiles.
- **Safety, contract & config:** Fixed `build_candidate_segments` dropping `hold` when `max_candidates == 2` and a unit is far; checked `max_move_cells_per_step` across ALL cells in multi-cell actions; allowed `move` onto roads; prevented auto-spawned units on water/invalid cells; enforced strict `validate_scenario` (non-bool ints, non-empty strings, duplicate ignition check) and 64-hex `run_hash` in `validate_metrics`; added full positive/divisibility/key checks in `config.py`.
- **Models & training:** Enabled multi-epoch minibatch PPO in `mappo.py`; aligned `collect_warmstart_samples` value horizon to `rollout_depth` and derived `max_front` from `net.cand_start`; added off-policy safe random probes in `world_model.py`; moved `stress_multi_ignition` #3 off the road and rejected adversarial/split seed collisions in `adversarial.py`; indexed all scaling curves by `scenario_idx`; enforced `per_model_budget_s` stop-rule check; added `batch_size <= 0` and empty-trajectory guards.
- **Export, plots, repro & scanners:** Exercised masked `0`/`1` tensors and 4 distinct batch rows in `export_onnx.py`; verified symbolic dynamic batch dim `0`; wrapped long matplotlib titles in `artifacts.py` and omitted missing `ablation.csv` references; set `CUBLAS_WORKSPACE_CONFIG`, `-dirty` git SHA suffix, and atomic checkpoint saves in `repro.py`; hardened `verify_no_network.py` (dynamic imports + shell network calls) and `check_claims.py` (scans `PRIOR_ART.md` outside verbatim italicized titles and adds absolute-safety/readiness overclaim patterns).

## Scope / Plan Alignment Notes

- This module implements an ML v2 ablation track strictly inside `m3-decision/ml/`. Core non-ML WITNESS Layers 2–6 (16-dir Rothermel CA + physics audit, EnSF posterior filter, planar dual-graph min-cut + Byram gate, regret-based scouting/dual prices, regime atlas + counterfactual unit credit) belong in `m2-physics` and core `m3-decision` outside `ml/`.
- Existing tag `m3-ml2-v1.0` remains untouched at `8d3eff9`; this commit supersedes `e21d7f5` on `m3/ml-dispatcher`.
- `.github/workflows/ci.yml` still runs only the placeholder `m3-decision/tests/test_smoke.py` (out of scope for `m3-decision/ml`).
- `tract` CLI, GNU `make`, and root `.gitignore` (`*.pt`/`*.onnx`) remain environment/monorepo notes (`QUESTIONS.md` Q1–Q2); PyTorch 2.10 `dynamo=False` emits a `DeprecationWarning` only.
