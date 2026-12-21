# m3-decision/ml Report (`m3-ml2`)

Status: **Complete (S1–S8 implemented, strict edge-case audit fixes #1–#23 applied, retrained on T0 CPU over full 18/18 horizon, dynamic-batch ONNX parity verified)**.
Tag: **`simulated-trained`** (all models trained strictly against standalone `StubWildfireEngine` / `stub_arrival.py` until Part C integration).

## Survival Table (Tier `T0`, Device `cpu`, Eval Steps `18/18`, Config Hash `625d5302716e`)

Frozen criteria: [KILL_CRITERIA.md](KILL_CRITERIA.md) (committed prior to training in `2ac968d`).
Non-ML baselines on held-out eval seeds `9000..9005` (full 18-step horizon, no teleportation, `max_move_cells_per_step=10.0`):
- `tuned_heuristic`: `mean_J=101.2908`, `CVaR_0.25(J)=248.4314`, `p50=0.744ms`, `p95=3.827ms`, `gate_violations=0`
- `full_rollout`: `mean_J=23.0057`, `CVaR_0.25(J)=68.4828`, `p50=8.476ms`, `p95=61.576ms`, `gate_violations=0`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Params | FLOPs | ONNX CPU max diff (B=1,4) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Model 8: AlphaFire** | `tuned_heuristic` | `66.289` | `101.2908` | `197.0823` | `12554` | `540992` | `9.24e-07` | `0` | **SURVIVE** |
| **Model 9: World Model** | `heuristic+persist` | `53.8089` | `101.2908` | `160.642` | `4045` | `7744` | `7.15e-07` | `0` | **SURVIVE** |
| **Model 10: Adversarial** | `uniform_alphafire` | `66.4675` | `58.7294` | `197.3707` | `12554` | `540992` | `2.38e-06` | `0` | **KILL/MARGINAL** |
| **Model 11: MAPPO (cmp)** | `tuned_heuristic` | `61.5411` | `101.2908` | `183.536` | `12290` | `540480` | `1.49e-07` | `0` | **SURVIVE** |
| **S7: Distilled Policy** | `alphafire_teacher` | `66.438` | `66.289` | `197.0823` | `2017` | `36992` | `1.19e-07` | `0` | **SURVIVE** |

> **Honest notes on negative/marginal findings (ML Rule v2 #2):**
> - **Model 10 (Adversarial):** Fine-tuning on the minimax-regret batch scored `stress_mean_J=66.4675` (`worst_J=197.3707`) vs uniform-trained AlphaFire `58.7294` (`worst_J=174.1563`), giving `robustness_gain_J=-7.7381` (though both substantially outperform `heuristic_stress_mean_J=177.5454`). Classified **KILL/MARGINAL** honestly in both `artifacts/survival_table.md` and `artifacts/MANIFEST.json`.
> - **Model 9 (World Model):** Beats persistence at horizon 1 (`0.037386` vs `0.061113`), while open-loop latent rollout MSE grows rapidly over horizons 2–5 (`0.082754`, `0.363765`, `1.351679`, `4.430988` vs persistence `0.015081`, `0.003422`, `0.029717`, `0.009369`). Re-syncing via `DriftMonitor` is therefore required in closed-loop use.
> - **Model 8 (AlphaFire):** Triggered `44` OOD fallbacks across the 18-step evaluation because `OODDetector` was fitted on ticks `0..2` of the training split; those steps safely fell back to `tuned_heuristic_actions`.
> - **Model 11 (MAPPO):** Strictly labeled a comparison baseline (`comparison_baseline_not_novelty`). `return_std_across_updates=0.874567`, `mean_clip_frac=0.0`, `p95_latency_ms=22.17ms`.
> - **S7 (Distilled Policy):** Achieved `p50_latency_ms=2.157ms` vs teacher `50.892ms` (`p95=233.762ms` vs `283.32ms`, `regret_vs_alphafire=0.149`, `fallback_events=69`).

## Completed Stages (S1–S8)

- **S1** — `KILL_CRITERIA.md` & `PRIOR_ART.md` (6 directly opened arXiv abstracts, zero invented citations) committed first (`2ac968d`), followed by stubs, safety gates, OOD detector, and non-ML baselines (`a34ac0e`).
- **S2** — `representation.py`: token representation (fire-front, variable units, candidate cut-segments + `ArrivalFields` `p20/p50/p80/burn_prob`) + explicit permutation-invariant `SetTransformerEncoder` with `-1e9` padding mask.
- **S3** — `alphafire.py`: policy-value net with monotonic non-decreasing quantile CVaR head (`q0 + cumsum(softplus(deltas))`), progressive-widening PUCT MCTS, safety action masking, warm start from `full_rollout`, expert iteration, resume-safe checkpoints (including CUDA RNG key), OOD fallback.
- **S4** — `world_model.py`: residual latent dynamics world model, vectorized per-step sequence CEM latent MPC planner, open-loop horizon MSE vs persistence baseline, `DriftMonitor` with real-engine re-sync.
- **S5** — `adversarial.py`: contract-validated minimax-regret scenario designer with enriched 12-dim descriptor (including `wind_shift_step` and secondary ignition stats) + hand-crafted stress suite.
- **S6** — `mappo.py`: action-masked multi-agent PPO comparison baseline with GAE, safe 1-sample/0-unit handling, and honest instability logging.
- **S7** — `distill.py`: lightweight student policy distilled from AlphaFire search with low-confidence fallback to search and OOD fallback to heuristic.
- **S8** — `export_onnx.py` & `artifacts.py`: dynamic-batch (`B=1`, `B=4`) ONNX export + `onnx.checker` + `onnxruntime` CPU parity tests (`max_abs_diff <= 2.38e-6 <= 1e-4`), SHA-256 `MANIFEST.json` (`10/10` local weights verified), and full Rule #10 bundles with predicted-vs-observed `calibration.png` for all 5 models under `artifacts/`.

## Strict Edge-Case Audit Fixes Applied (`#1–#23`)

- **Artifact/manifest consistency (#1, #23):** Regenerated all `artifacts/` in a single fresh T0 run (`train_all.py` wall time `2m24s`); relative `onnx_path` across all 5 `train_manifest.json` files; `survival_table.md` matches `MANIFEST.json` row-for-row; Model 10 scaling curve now measures held-out stress `mean_J` across 4 data sizes (`[4, 8, 12, 16]`).
- **Crash & edge-case guards (#2, #3, #4, #8, #12, #15):** Fixed MAPPO 1-sample `std(unbiased=False)` NaN and 0-unit empty buffer; handled `1x1`/`2x2` grids in `make_stub_scenario`; raised `ValueError` in `build_tokens` on `len(units) > max_units` or out-of-range `active_unit_idx`; validated `cvar_from_quantiles` `0 < alpha <= 1` and non-empty array; rejected `n_candidates <= 0` / `n_select <= 0` in `generate_adversarial_scenarios`.
- **Contract, physics & safety strictness (#5, #6, #7, #13, #14):** Strict non-bool int/number checks, non-empty `cells` for spatial actions, `amount > 0` for `drop`/`direct_attack`, non-negative finite metrics, monotonic `p20_min <= p50_min <= p80_min`; shared `min_water_required()` between `safety.py` and `stub_engine.py`; clamped unit movement to `max_move_cells_per_step` (no remote execution / teleportation) with reachable `move` staging waypoints; rejected `engine.step()` past `horizon`.
- **Model, export, FLOPs, config & calibration upgrades (#9, #10, #11, #16, #17, #18, #19, #20, #21, #22):** Added dynamic batch `dynamic_axes` (`B=1` & `B=4` parity verified); externalized `stress_count`, `max_front_tokens`, `j_scale`, `max_move_cells_per_step`, `n_select`, and `eval_steps` into `t0_cpu.yaml`/`t1_gpu.yaml`; enforced monotonic quantiles in `AlphaFireNet`; replaced diagnostic curves with true predicted-vs-observed `calibration.png` curves for all 5 models; added self-attention matmul FLOPs (`estimate_model_flops`) and CUDA RNG checkpoint fields; vectorized per-step horizon sequence CEM in `world_model.py`; strengthened `SetAttentionBlock` mask penalty to `-1e9`.

## Verification

- `python -m compileall -q src tools tests`: OK
- `python -m unittest discover -s tests -p "test_*.py" -v`: **`26/26` OK** (`8.607s`, includes `tests/test_regressions.py` + `test_conformance.py` + `test_s8_export_parity.py`)
- `python tools/check_claims.py`: OK (11 markdown files; zero forbidden claims)
- `python tools/verify_no_network.py`: OK (`src/`, `tools/`, `tests/`)
- `work/weights/` SHA-256 vs `artifacts/MANIFEST.json`: **`10/10` matched**

## Environment / Out-of-Scope Notes

- `tract` CLI is not installed on Windows; `onnxruntime` CPU executes verified `.onnx` exports (`QUESTIONS.md` Q1).
- Root `.gitignore` excludes `*.pt`/`*.onnx`, so reproducible weights are generated by `tools/train_all.py` with SHA-256 checksums in `artifacts/MANIFEST.json` (`QUESTIONS.md` Q2).
- `torch.onnx.export(..., dynamo=False)` emits a PyTorch 2.10 `DeprecationWarning` only; dynamic-batch parity passes (`max_abs_diff <= 2.38e-6`).
- GNU `make` is not installed on Windows; Linux/CI `Makefile` targets mirror the exact PowerShell `python -m unittest` commands verified locally.
- Existing git tag `m3-ml2-v1.0` still points to `8d3eff9` (not force-moved); this commit supersedes it on `m3/ml-dispatcher`.
