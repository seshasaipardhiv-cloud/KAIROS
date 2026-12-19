# Survival Table (`m3-ml2-v1.0`)

Tier: `T0` | Device: `cpu` | Git SHA: `9e5f55f` | Config hash: `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f` | Tag: `simulated-trained`

| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Model 8: AlphaFire | tuned_heuristic | 0.2736 | 22.7541 | 0.2862 | 0 | **SURVIVE** |
| Model 9: World Model | heuristic+persist | 0.5025 | 22.7541 | 0.8244 | 0 | **SURVIVE** |
| Model 10: Adversarial | uniform_alphafire | 48.1414 | 47.9281 | 134.1846 | 0 | **SURVIVE** |
| Model 11: MAPPO (cmp) | tuned_heuristic | 27.966 | 22.7541 | 82.939 | 0 | **KILL/MARGINAL** |
| S7: Distilled Policy | alphafire_teacher | 26.3265 | 0.2736 | 77.9919 | 0 | **KILL/MARGINAL** |

Reference non-ML baselines on held-out eval seeds: `tuned_heuristic` mean_J=`22.7541` (CVaR=`67.3085`, p95=`1.832ms`), `full_rollout` mean_J=`0.2736` (CVaR=`0.2862`, p95=`73.546ms`).

Negative/marginal results are reported directly per ML Rule v2 #2.
