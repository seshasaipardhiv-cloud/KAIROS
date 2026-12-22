# Model Card: Model 11: MAPPO (Comparison Baseline, NOT Novelty)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `e21d7f5-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `12290` | **Forward FLOPs:** `540480` | **Wall time (s):** `3.434`
- **ONNX parity max abs diff:** `4.76837158203125e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `168.3308` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `100.0208` |
| `label` | `comparison_baseline_not_novelty` |
| `mean_J` | `59.7454` |
| `mean_clip_frac` | `0.003125` |
| `p95_latency_ms` | `11.409` |
| `return_std_across_updates` | `1.597423` |
| `survives_vs_heuristic` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | return_std |
| --- | --- | --- |
| tuned_heuristic_baseline | 100.0208 | 0.0 |
| mappo_comparison | 59.7454 | 1.597423 |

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

Labeled strictly as a comparison baseline (not novelty). Update instability is reported directly via return_std_across_updates, mean_clip_frac, and update_returns in metrics.json.
