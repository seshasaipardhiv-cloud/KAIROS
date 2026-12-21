# Survival Table (`m3-decision/ml`)

Tier: `T0` | Device: `cpu` | Eval steps: `18`/18 | Git SHA: `8d3eff9` | Config hash: `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20` | Tag: `simulated-trained`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Model 8: AlphaFire | tuned_heuristic | 66.289 | 101.2908 | 197.0823 | 0 | **SURVIVE** |
| Model 9: World Model | heuristic+persist | 53.8089 | 101.2908 | 160.642 | 0 | **SURVIVE** |
| Model 10: Adversarial | uniform_alphafire | 66.4675 | 58.7294 | 197.3707 | 0 | **KILL/MARGINAL** |
| Model 11: MAPPO (cmp) | tuned_heuristic | 61.5411 | 101.2908 | 183.536 | 0 | **SURVIVE** |
| S7: Distilled Policy | alphafire_teacher | 66.438 | 66.289 | 197.0823 | 0 | **SURVIVE** |

Reference non-ML baselines on held-out eval seeds: `tuned_heuristic` mean_J=`101.2908` (CVaR=`248.4314`, p95=`3.827ms`), `full_rollout` mean_J=`23.0057` (CVaR=`68.4828`, p95=`61.576ms`).

Negative/marginal results are reported directly per ML Rule v2 #2.
