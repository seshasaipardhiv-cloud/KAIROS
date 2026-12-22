# Model Card: Distilled Fast Policy (AlphaFire Student + Search Fallback)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `e21d7f5-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `2017` | **Forward FLOPs:** `36992` | **Wall time (s):** `0.58`
- **ONNX parity max abs diff:** `9.5367431640625e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `210.708` |
| `fallback_events` | `25` |
| `final_kl_loss` | `0.742911` |
| `gate_violations` | `0` |
| `mean_J` | `75.6831` |
| `p50_latency_ms` | `1.913` |
| `p95_latency_ms` | `410.618` |
| `regret_vs_alphafire` | `0.0` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |
| `teacher_mean_J` | `75.6831` |
| `teacher_p95_latency_ms` | `671.205` |

## Ablation Table

| variant | mean_J | p95_latency_ms |
| --- | --- | --- |
| alphafire_teacher | 75.6831 | 671.205 |
| distilled_with_fallback | 75.6831 | 410.618 |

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

Calibrates the low-confidence search fallback threshold against the AlphaFire teacher policy on held-out val samples.
