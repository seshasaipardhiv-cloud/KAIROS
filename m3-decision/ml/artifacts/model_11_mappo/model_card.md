# Model Card: Model 11: MAPPO (Comparison Baseline, NOT Novelty)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `7cb21a7-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `12290` | **Forward FLOPs:** `540480` | **Wall time (s):** `3.031`
- **ONNX parity max abs diff:** `9.5367431640625e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `172.9358` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `100.1912` |
| `label` | `comparison_baseline_not_novelty` |
| `mean_J` | `61.072` |
| `mean_clip_frac` | `0.063225` |
| `p95_latency_ms` | `6.224` |
| `return_std_across_updates` | `1.141022` |
| `survives_vs_heuristic` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | return_std |
| --- | --- | --- |
| tuned_heuristic_baseline | 100.1912 | 0.0 |
| mappo_comparison | 61.072 | 1.141022 |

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
