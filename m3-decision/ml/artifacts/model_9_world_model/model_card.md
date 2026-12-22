# Model Card: Model 9: Latent World Model + CEM MPC

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `7cb21a7-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `4109` | **Forward FLOPs:** `7872` | **Wall time (s):** `0.881`
- **ONNX parity max abs diff:** `5.960464477539062e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `404.8933` |
| `drift_resync_triggered` | `True` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `100.1912` |
| `horizon_1_mse` | `0.054276` |
| `mean_J` | `259.7781` |
| `p95_latency_ms` | `15.332` |
| `persistence_h1_mse` | `0.050687` |
| `survives_kill_criteria` | `False` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | h1_mse | mean_J |
| --- | --- | --- |
| persistence_h1 | 0.050687 | 100.1912 |
| world_model_cem_mpc | 0.054276 | 259.7781 |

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
