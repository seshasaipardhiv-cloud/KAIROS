# Model Card: Distilled Fast Policy (AlphaFire Student + Search Fallback)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `7cb21a7-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `2017` | **Forward FLOPs:** `36992` | **Wall time (s):** `0.435`
- **ONNX parity max abs diff:** `2.384185791015625e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `191.4565` |
| `fallback_events` | `12` |
| `final_kl_loss` | `0.691029` |
| `gate_violations` | `0` |
| `mean_J` | `67.1374` |
| `p50_latency_ms` | `1.849` |
| `p95_latency_ms` | `85.819` |
| `regret_vs_alphafire` | `4.9126` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |
| `teacher_mean_J` | `62.2248` |
| `teacher_p95_latency_ms` | `154.484` |

## Ablation Table

| variant | mean_J | p95_latency_ms |
| --- | --- | --- |
| alphafire_teacher | 62.2248 | 154.484 |
| distilled_with_fallback | 67.1374 | 85.819 |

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
