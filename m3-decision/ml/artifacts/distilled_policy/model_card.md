# Model Card: Distilled Fast Policy (AlphaFire Student + Search Fallback)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `8d3eff9`
- **Config hash:** `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`
- **Params:** `2017` | **Forward FLOPs:** `36992` | **Wall time (s):** `1.203`
- **ONNX parity max abs diff:** `1.1920928955078125e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `197.0823` |
| `fallback_events` | `69` |
| `final_kl_loss` | `0.581469` |
| `gate_violations` | `0` |
| `mean_J` | `66.438` |
| `p50_latency_ms` | `2.157` |
| `p95_latency_ms` | `233.762` |
| `regret_vs_alphafire` | `0.149` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |
| `teacher_mean_J` | `66.289` |
| `teacher_p95_latency_ms` | `283.32` |

## Ablation Table

| variant | mean_J | p95_latency_ms |
| --- | --- | --- |
| alphafire_teacher | 66.289 | 283.32 |
| distilled_with_fallback | 66.438 | 233.762 |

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
