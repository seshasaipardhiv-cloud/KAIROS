# Model Card: Model 9: Latent World Model + CEM MPC

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `8d3eff9`
- **Config hash:** `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`
- **Params:** `4045` | **Forward FLOPs:** `7744` | **Wall time (s):** `1.208`
- **ONNX parity max abs diff:** `7.152557373046875e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `160.642` |
| `drift_resync_triggered` | `True` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `101.2908` |
| `horizon_1_mse` | `0.037386` |
| `mean_J` | `53.8089` |
| `p95_latency_ms` | `28.63` |
| `persistence_h1_mse` | `0.061113` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | h1_mse | mean_J |
| --- | --- | --- |
| persistence_h1 | 0.061113 | 101.2908 |
| world_model_cem_mpc | 0.037386 | 53.8089 |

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
