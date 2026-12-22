# Model Card: Model 8: AlphaFire (Set Transformer + Quantile CVaR + MCTS PW)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `7cb21a7-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `12554` | **Forward FLOPs:** `540992` | **Wall time (s):** `4.847`
- **ONNX parity max abs diff:** `1.430511474609375e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `176.7189` |
| `eq_latency_mean_J` | `59.1062` |
| `full_rollout_mean_J` | `56.6552` |
| `gate_violations` | `0` |
| `heuristic_cvar_025_J` | `242.5296` |
| `heuristic_mean_J` | `100.1912` |
| `mean_J` | `62.2248` |
| `ood_fallbacks` | `0` |
| `p50_latency_ms` | `52.68` |
| `p95_latency_ms` | `154.484` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | cvar_025_J | gate_violations |
| --- | --- | --- | --- |
| tuned_heuristic_baseline | 100.1912 | 242.5296 | 4 |
| full_rollout_baseline | 56.6552 | 160.0228 | 0 |
| alphafire_1_sim_no_search | 60.9744 | 172.9803 | 0 |
| alphafire_eq_budget | 62.2248 | 176.7189 | 0 |
| alphafire_eq_latency | 59.1062 | 167.3631 | 0 |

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
