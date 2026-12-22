# Model Card: Model 8: AlphaFire (Set Transformer + Quantile CVaR + MCTS PW)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `e21d7f5-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `12554` | **Forward FLOPs:** `540992` | **Wall time (s):** `5.746`
- **ONNX parity max abs diff:** `2.384185791015625e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `210.708` |
| `eq_latency_mean_J` | `75.7121` |
| `full_rollout_mean_J` | `56.6552` |
| `gate_violations` | `0` |
| `heuristic_cvar_025_J` | `242.5296` |
| `heuristic_mean_J` | `100.0208` |
| `mean_J` | `75.6831` |
| `ood_fallbacks` | `0` |
| `p50_latency_ms` | `83.841` |
| `p95_latency_ms` | `671.205` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | cvar_025_J | gate_violations |
| --- | --- | --- | --- |
| tuned_heuristic_baseline | 100.0208 | 242.5296 | 0 |
| full_rollout_baseline | 56.6552 | 160.0228 | 0 |
| alphafire_1_sim_no_search | 76.4832 | 212.9671 | 0 |
| alphafire_eq_budget | 75.6831 | 210.708 | 0 |
| alphafire_eq_latency | 75.7121 | 210.6539 | 0 |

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
