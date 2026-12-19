# Kill Criteria (Written BEFORE Training — ML Rule v2 #1)

> **Status:** FROZEN prior to training models 8–11 and distillation.
> **Provenance tag for all models trained on the stub engine:** `simulated-trained`.
> **Rule:** Any model that misses its minimum margin is kept in the survival table and reported honestly as `FAIL / KILLED` or `MARGINAL` (never hidden or silently tuned on held-out eval seeds).

## Shared Evaluation Protocol & Hard Gates

- **Splits:** Strictly scenario-disjoint and seed-disjoint:
  - T0 (`configs/t0_cpu.yaml`): train seeds `1000..1015`, val seeds `5000..5003`, eval seeds `9000..9005`, stress seeds `15000+`.
  - T1 (`configs/t1_gpu.yaml`): train seeds `1000..1063`, val seeds `5000..5015`, eval seeds `9000..9023`, stress seeds `15000+`.
- **Objective `J` (lower is better):** Weighted sum of `burned_ha`, `assets_lost`, `water_units`, `line_cells`, and `travel_km` matching `CONTRACT_v0.1.md` §11.
- **Hard invariant (all models):** `gate_violations == 0` on every evaluated action and scenario. Any single safety-gate violation triggers an immediate `FAIL`.
- **OOD fallback invariant:** When OOD detector flags an input, dispatch falls back cleanly to `tuned_heuristic_planner` (0 crashes, 0 gate violations).
- **Compute budget (T0 CPU laptop):** <= 300 s total wall time across S1–S8 training + evaluation on 12 CPU threads; <= 100 MB peak serialized model weights per model.
- **Stop rule:** Stop training a model immediately if (a) loss diverges (`NaN`/`Inf`), (b) wall time exceeds 2x its per-model tier budget (90 s on T0), (c) any chosen action violates a safety gate, or (d) after full scheduled iterations it fails the minimum margin vs baseline.

## Per-Model Baselines, Exact Metrics & Minimum Margins

| Model | Baseline Compared Against | Exact Metrics | Minimum Margin to SURVIVE |
| --- | --- | --- | --- |
| **Model 8: AlphaFire** (quantile CVaR policy-value + MCTS PW) | `tuned_heuristic_planner` (and reported vs `full_rollout_planner`) | Held-out mean `J`, tail `CVaR_0.25(J)`, equal-budget `J`, equal-latency `J`, `gate_violations` | `mean J <= heuristic J * 0.99` **OR** `CVaR_0.25(J) <= heuristic CVaR_0.25(J) * 0.98`, **and** `gate_violations == 0`, **and** ONNX parity `max_abs_diff <= 1e-4` |
| **Model 9: World Model** (latent dynamics + CEM MPC) | `tuned_heuristic_planner` (and multi-step rollout MSE vs persistence baseline) | Rollout latent/summary MSE at horizons `1..H`, held-out mean `J`, drift trigger recall, `gate_violations` | `horizon-1 MSE < persistence MSE * 0.80` **and** `MPC mean J <= heuristic J * 1.02` (fast-proposal viability), **and** `gate_violations == 0` |
| **Model 10: Adversarial Scenario Designer** (minimax regret + novelty) | Uniformly sampled training scenarios (`uniform_policy`) | Held-out stress-suite mean `J` & worst-case `J` (wind shift, fewer units, multi-ignition), scenario diversity score, contract pass rate | `100%` contract-valid scenarios **and** stress-suite `mean J <= uniform_policy mean J` (positive robustness gain >= `0.0` or lower worst-case `J`), **and** diversity > 0 |
| **Model 11: MAPPO** (comparison baseline, NOT novelty) | `tuned_heuristic_planner` (and AlphaFire) | Held-out mean `J`, reward variance across updates (instability metric), `gate_violations` | Comparison baseline only: always reported honestly (pass criterion for code health is `gate_violations == 0` and finite updates; survival vs heuristic uses `mean J <= heuristic J`) |
| **Distilled Fast Policy** (S7) | `alphafire_search` (teacher) & `tuned_heuristic_planner` | Per-step latency (ms), regret vs AlphaFire (`J_distill - J_teacher`), fallback rate, `gate_violations` | `p95 latency < teacher p95 latency` **and** `mean regret <= 0.10 * |teacher mean J|` (with low-confidence fallback active), **and** `gate_violations == 0` |
