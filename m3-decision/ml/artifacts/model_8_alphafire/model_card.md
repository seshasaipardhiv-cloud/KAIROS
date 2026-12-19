# Model Card: Model 8: AlphaFire (Set Transformer + Quantile CVaR + MCTS PW)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `9e5f55f`
- **Config hash:** `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f`
- **Params:** `12554` | **Forward FLOPs:** `467264` | **Wall time (s):** `20.294`
- **ONNX parity max abs diff:** `1.6093254089355469e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `0.2862` |
| `eq_latency_mean_J` | `0.2736` |
| `full_rollout_mean_J` | `0.2736` |
| `gate_violations` | `0` |
| `heuristic_cvar_025_J` | `67.3085` |
| `heuristic_mean_J` | `22.7541` |
| `mean_J` | `0.2736` |
| `ood_fallbacks` | `0` |
| `p50_latency_ms` | `162.966` |
| `p95_latency_ms` | `821.26` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | cvar_025_J | gate_violations |
| --- | --- | --- | --- |
| tuned_heuristic_baseline | 22.7541 | 67.3085 | 0 |
| full_rollout_baseline | 0.2736 | 0.2862 | 0 |
| alphafire_1_sim_no_search | 5.4163 | 15.711 | 0 |
| alphafire_eq_budget | 0.2736 | 0.2862 | 0 |
| alphafire_eq_latency | 0.2736 | 0.2862 | 0 |

## Artifacts

- `train_manifest.json`
- `metrics.json`
- `calibration.png`
- `ablation.csv`
- `scaling_curve.json` & `scaling_curve.png`

## Limitations & Assumptions

- Trained strictly on the deterministic stub wildfire engine (`tag=simulated-trained`).
- Performance on real-world wildfire physics (`m2-physics` integration / real events) is unverified.
- Offline prototype; no absolute operational bounds claimed.
