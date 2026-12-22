# S5 Experiments Summary (SIMULATED MOCK DATA)

> **Provenance:** `simulated`

## Nine-Rung Ablation Ladder

| Rung | Strategy | Description | Mean J | Step Δ J |
| ---: | --- | --- | ---: | ---: |
| 1 | `B0` | Do-nothing / passive baseline | 2265.665 | 0.000 |
| 2 | `B1` | Static pre-positioned dispatch | 2200.510 | -65.155 |
| 3 | `B2` | Nearest-front heuristic | 2043.494 | -157.016 |
| 4 | `O1` | + deterministic spread forecast | 1836.940 | -206.554 |
| 5 | `O2` | + posterior arrival fields | 1689.186 | -147.753 |
| 6 | `O3` | + risk-aware resource allocation | 1444.389 | -244.798 |
| 7 | `O4` | + observation scheduling (VOI) | 1359.772 | -84.617 |
| 8 | `O5` | + trust-weighted suppression | 1115.584 | -244.188 |
| 9 | `O-full` | Full closed-loop WITNESS policy | 1026.868 | -88.715 |

## Robustness Suite (O-full vs B0)

| Condition | Baseline J | O-full J | Mean Δ J | 95% CI |
| --- | ---: | ---: | ---: | --- |
| `wind_shift` | 2236.445 | 956.668 | -1279.777 | [-1441.009, -1136.336] |
| `fewer_units` | 2454.430 | 1232.415 | -1222.015 | [-1439.114, -988.439] |
| `multi_ignition` | 2812.964 | 1829.088 | -983.876 | [-1062.435, -920.238] |
| `drought` | 2652.240 | 1550.789 | -1101.451 | [-1382.347, -853.475] |
| `blocked_roads` | 2385.769 | 1387.570 | -998.199 | [-1250.835, -798.018] |
| `night_moisture` | 1507.922 | 178.372 | -1329.550 | [-1498.490, -1140.169] |
| `spotting_on` | 2789.473 | 1146.668 | -1642.805 | [-1946.598, -1320.694] |
| `spotting_off` | 2426.625 | 958.783 | -1467.843 | [-1566.155, -1363.731] |

## Leave-One-Unit-Out Credit (Mock Weight Proxy)

> Note: `method=mock_weight_proxy` applies synthetic per-unit effectiveness weights pending M2/M3 integration.

| Unit | Role | Mean Credit (J) | 95% CI |
| ---: | --- | ---: | --- |
| 0 | crew | 398.063 | [258.034, 531.350] |
| 1 | crew | 475.732 | [341.138, 638.813] |
| 2 | crew | 547.948 | [421.914, 682.458] |
| 3 | air | 642.730 | [495.110, 811.738] |

## Optimism Gap (Mock Delay Proxy)

> Definition: J(O-full, obs_delay_min=10) - J(O-full, obs_delay_min=0) at equal base effect_size [mock proxy; lower J is better]
- Zero-delay mean J: `1174.578`
- Delayed-observation mean J: `1362.092`
- Mean optimism gap: `187.514` (95% CI `[102.501, 279.778]`)

## Robustness Map Cells: `27` combinations (`n_scenarios=3`, `seeds=[101, 102]`)
