# Model Card: Distilled Fast Policy (AlphaFire Student + Search Fallback)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `9e5f55f`
- **Config hash:** `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f`
- **Params:** `2017` | **Forward FLOPs:** `36992` | **Wall time (s):** `0.687`
- **ONNX parity max abs diff:** `4.76837158203125e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `77.9919` |
| `fallback_events` | `22` |
| `gate_violations` | `0` |
| `mean_J` | `26.3265` |
| `p50_latency_ms` | `1.865` |
| `p95_latency_ms` | `153.359` |
| `regret_vs_alphafire` | `26.0529` |
| `survives_kill_criteria` | `False` |
| `tag` | `simulated-trained` |
| `teacher_mean_J` | `0.2736` |
| `teacher_p95_latency_ms` | `821.26` |

## Ablation Table

| variant | mean_J | p95_latency_ms |
| --- | --- | --- |
| alphafire_teacher | 0.2736 | 821.26 |
| distilled_with_fallback | 26.3265 | 153.359 |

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
