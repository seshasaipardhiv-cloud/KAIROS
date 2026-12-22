# Survival Table (`m3-decision/ml`)

Tier: `T0` | Device: `cpu` | Eval steps: `18`/18 | Git SHA: `7cb21a7-dirty` | Config hash: `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80` | Tag: `simulated-trained`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Model 8: AlphaFire | tuned_heuristic | 62.2248 | 100.1912 | 176.7189 | 0 | **SURVIVE** |
| Model 9: World Model | heuristic+persist | 259.7781 | 100.1912 | 404.8933 | 0 | **KILL/MARGINAL** |
| Model 10: Adversarial | uniform_alphafire | 248.5691 | 275.6969 | 425.3361 | 0 | **SURVIVE** |
| Model 11: MAPPO (cmp) | tuned_heuristic | 61.072 | 100.1912 | 172.9358 | 0 | **SURVIVE** |
| S7: Distilled Policy | alphafire_teacher | 67.1374 | 62.2248 | 191.4565 | 0 | **SURVIVE** |

Reference non-ML baselines on held-out eval seeds: `tuned_heuristic` mean_J=`100.1912` (CVaR=`242.5296`, p95=`0.726ms`), `full_rollout` mean_J=`56.6552` (CVaR=`160.0228`, p95=`16.572ms`).

Negative/marginal results are reported directly per ML Rule v2 #2.
