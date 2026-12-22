# Model Card: Model 9: Latent World Model + CEM MPC

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `e21d7f5-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `4045` | **Forward FLOPs:** `7744` | **Wall time (s):** `1.038`
- **ONNX parity max abs diff:** `9.5367431640625e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `393.6227` |
| `drift_resync_triggered` | `True` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `100.0208` |
| `horizon_1_mse` | `0.041639` |
| `mean_J` | `257.9428` |
| `p95_latency_ms` | `19.608` |
| `persistence_h1_mse` | `0.061104` |
| `survives_kill_criteria` | `False` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | h1_mse | mean_J |
| --- | --- | --- |
| persistence_h1 | 0.061104 | 100.0208 |
| world_model_cem_mpc | 0.041639 | 257.9428 |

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

## Notes

Open-loop multi-step rollout MSE vs persistence is stored in metrics.json['rollout_errors'].
