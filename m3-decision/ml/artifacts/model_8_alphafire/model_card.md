# Model Card: Model 8: AlphaFire (Set Transformer + Quantile CVaR + MCTS PW)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `8d3eff9`
- **Config hash:** `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`
- **Params:** `12554` | **Forward FLOPs:** `540992` | **Wall time (s):** `13.184`
- **ONNX parity max abs diff:** `9.238719940185547e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `197.0823` |
| `eq_latency_mean_J` | `75.6552` |
| `full_rollout_mean_J` | `23.0057` |
| `gate_violations` | `0` |
| `heuristic_cvar_025_J` | `248.4314` |
| `heuristic_mean_J` | `101.2908` |
| `mean_J` | `66.289` |
| `ood_fallbacks` | `44` |
| `p50_latency_ms` | `50.892` |
| `p95_latency_ms` | `283.32` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | cvar_025_J | gate_violations |
| --- | --- | --- | --- |
| tuned_heuristic_baseline | 101.2908 | 248.4314 | 0 |
| full_rollout_baseline | 23.0057 | 68.4828 | 0 |
| alphafire_1_sim_no_search | 79.3197 | 224.8151 | 0 |
| alphafire_eq_budget | 66.289 | 197.0823 | 0 |
| alphafire_eq_latency | 75.6552 | 225.1808 | 0 |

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
