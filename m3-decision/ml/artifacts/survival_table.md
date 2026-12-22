# Survival Table (`m3-decision/ml`)

Tier: `T0` | Device: `cpu` | Eval steps: `18`/18 | Git SHA: `e21d7f5-dirty` | Config hash: `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80` | Tag: `simulated-trained`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Model 8: AlphaFire | tuned_heuristic | 75.6831 | 100.0208 | 210.708 | 0 | **SURVIVE** |
| Model 9: World Model | heuristic+persist | 257.9428 | 100.0208 | 393.6227 | 0 | **KILL/MARGINAL** |
| Model 10: Adversarial | uniform_alphafire | 262.3982 | 279.0724 | 425.4925 | 0 | **SURVIVE** |
| Model 11: MAPPO (cmp) | tuned_heuristic | 59.7454 | 100.0208 | 168.3308 | 0 | **SURVIVE** |
| S7: Distilled Policy | alphafire_teacher | 75.6831 | 75.6831 | 210.708 | 0 | **SURVIVE** |

Reference non-ML baselines on held-out eval seeds: `tuned_heuristic` mean_J=`100.0208` (CVaR=`242.5296`, p95=`0.9ms`), `full_rollout` mean_J=`56.6552` (CVaR=`160.0228`, p95=`20.003ms`).

Negative/marginal results are reported directly per ML Rule v2 #2.
