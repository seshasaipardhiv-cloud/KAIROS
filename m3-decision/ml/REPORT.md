# m3-decision/ml Report (`m3-ml2-v1.0`)

Status: **Complete (S1–S8 implemented, trained on T0 CPU, ONNX parity verified, audited twice)**.
Tag: **`simulated-trained`** (all models trained strictly against standalone `StubWildfireEngine` / `stub_arrival.py` until Part C integration).

## Survival Table (Run on commit `9e5f55f`, Tier `T0`, Device `cpu`, Config Hash `2582cb71c36f`)

Frozen criteria: [KILL_CRITERIA.md](KILL_CRITERIA.md) (committed prior to training in `2ac968d`).
Non-ML baselines on held-out eval seeds `9000..9005`:
- `tuned_heuristic`: `mean_J=22.7541`, `CVaR_0.25(J)=67.3085`, `p95=1.832ms`, `gate_violations=0`
- `full_rollout`: `mean_J=0.2736`, `CVaR_0.25(J)=0.2862`, `p95=73.546ms`, `gate_violations=0`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | ONNX CPU max diff | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Model 8: AlphaFire** | `tuned_heuristic` | `0.2736` | `22.7541` | `0.2862` | `1.91e-6` | `0` | **SURVIVE** |
| **Model 9: World Model** | `heuristic+persist` | `0.5025` | `22.7541` | `0.8244` | `4.77e-7` | `0` | **SURVIVE** |
| **Model 10: Adversarial** | `uniform_alphafire` | `48.1414` | `47.9281` | `134.1846` | `1.19e-6` | `0` | **MARGINAL** *(see note)* |
| **Model 11: MAPPO (cmp)** | `tuned_heuristic` | `27.966` | `22.7541` | `82.939` | `9.50e-8` | `0` | **KILL/MARGINAL** |
| **S7: Distilled Policy** | `alphafire_teacher` | `26.3265` | `0.2736` | `77.9919` | `4.77e-7` | `0` | **KILL/MARGINAL** |

> **Model 10 note (honest reporting):** On commit `9e5f55f`, `train_all.py` initially emitted `SURVIVE` because `worst_J` tied exactly (`134.1846 == 134.1846`) with `mean_J` slightly worse by `+0.2133` (`robustness_gain_J=-0.2133`), though both beat `heuristic_stress_mean_J=200.2761` strongly. The survival check in `train_all.py` was tightened to strict `<` on `worst_J`, so Model 10 is honestly classified **MARGINAL** on that run (both metrics remain in `artifacts/model_10_adversarial/metrics.json`).

> **Model 11 & S7 negative results:** MAPPO is explicitly a comparison baseline (not novelty) and trailed `tuned_heuristic` (`27.966` vs `22.7541`). Distilled Policy achieved **`p50=1.865ms`** vs teacher **`162.966ms`** (`p95=153.359ms` vs `821.26ms`, 22 low-confidence/OOD fallbacks), but suffered `regret=26.0529` because the 2,017-param student underfit the multi-unit search distribution on 16 T0 scenarios.

## Completed Stages (S1–S8)

- **S1** — `KILL_CRITERIA.md` & `PRIOR_ART.md` (6 directly opened arXiv abstracts, zero invented citations) committed first (`2ac968d`), followed by stubs, safety gates, OOD detector, and non-ML baselines (`a34ac0e`).
- **S2** — `representation.py`: token representation (fire-front, variable units, candidate cut-segments + `ArrivalFields` `p20/p50/p80/burn_prob`) + explicit permutation-invariant `SetTransformerEncoder`.
- **S3** — `alphafire.py`: policy-value net with quantile CVaR head, progressive-widening PUCT MCTS, safety action masking, warm start from `full_rollout`, expert iteration, resume-safe checkpoints, OOD fallback.
- **S4** — `world_model.py`: residual latent dynamics world model, CEM latent MPC planner, open-loop horizon MSE vs persistence baseline, `DriftMonitor` with real-engine re-sync.
- **S5** — `adversarial.py`: contract-validated minimax-regret scenario designer with pairwise diversity regularization + hand-crafted stress suite (severe wind shift, fewer units, multi-ignition).
- **S6** — `mappo.py`: action-masked multi-agent PPO comparison baseline with GAE and honest instability logging (`return_std_across_updates`, `mean_clip_frac`).
- **S7** — `distill.py`: lightweight student policy distilled from AlphaFire search with low-confidence fallback to search and OOD fallback to heuristic.
- **S8** — `export_onnx.py` & `artifacts.py`: ONNX export + `onnx.checker` + `onnxruntime` CPU parity tests (`max_abs_diff <= 1e-4`), SHA-256 `MANIFEST.json`, and full Rule #10 bundles (`model_card.md`, `train_manifest.json`, `metrics.json`, `calibration.png`, `ablation.csv`, `scaling_curve.json`, `scaling_curve.png`) for all 5 models under `artifacts/`.

## Two-Pass Audit Fixes (`9e5f55f` + final check)

- Added `stress_seed_start` disjointness validation in `config.py`.
- Fixed stub ignition placement off full-row roads in `stub_engine.py`.
- Blocked duplicate `unit_id` actions and aligned water-drop threshold check in `safety.py`.
- Derived `max_front_tokens` dynamically from `net.cand_start` across `alphafire.py`, `mappo.py`, and `distill.py`; guarded empty `step_records` in `mappo.py`.
- Exported and parity-verified `alphafire_adversarial.onnx` independently in `train_all.py`.
- Tightened Model 10 `worst_J` check from `<=` to `<` in `train_all.py` and switched `export_onnx.py` to relative `onnx_path`.
- Excluded verbatim published paper titles in `PRIOR_ART.md` from `check_claims.py` (while scanning all other docs + generated model cards).

## Environment / Remaining Notes

- `tract` CLI is not installed on Windows; `onnxruntime` CPU executes verified `.onnx` exports (`QUESTIONS.md` Q1).
- Root `.gitignore` excludes `*.pt`/`*.onnx`, so reproducible weights are generated by `tools/train_all.py` with SHA-256 checksums in `artifacts/MANIFEST.json` (`QUESTIONS.md` Q2).
- `torch.onnx.export(..., dynamo=False)` emits a PyTorch 2.10 DeprecationWarning only; parity passes (`max_abs_diff <= 1.91e-6`).
- GNU `make` is not installed on Windows; Linux/CI `Makefile` targets mirror the exact PowerShell `python -m unittest` commands verified locally.
