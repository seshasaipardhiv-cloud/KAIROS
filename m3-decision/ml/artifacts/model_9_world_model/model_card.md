# Model Card: Model 9: Latent World Model + CEM MPC

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `9e5f55f`
- **Config hash:** `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f`
- **Params:** `4045` | **Forward FLOPs:** `7744` | **Wall time (s):** `2.662`
- **ONNX parity max abs diff:** `3.5762786865234375e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `0.8244` |
| `drift_resync_triggered` | `True` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `22.7541` |
| `horizon_1_mse` | `0.034284` |
| `mean_J` | `0.5025` |
| `p95_latency_ms` | `409.545` |
| `persistence_h1_mse` | `0.050697` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | h1_mse | mean_J |
| --- | --- | --- |
| persistence_h1 | 0.050697 | 22.7541 |
| world_model_cem_mpc | 0.034284 | 0.5025 |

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
