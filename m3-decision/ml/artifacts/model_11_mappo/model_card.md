# Model Card: Model 11: MAPPO (Comparison Baseline, NOT Novelty)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `9e5f55f`
- **Config hash:** `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f`
- **Params:** `12290` | **Forward FLOPs:** `466752` | **Wall time (s):** `3.311`
- **ONNX parity max abs diff:** `1.1920928955078125e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `82.939` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `22.7541` |
| `label` | `comparison_baseline_not_novelty` |
| `mean_J` | `27.966` |
| `mean_clip_frac` | `0.0` |
| `p95_latency_ms` | `14.396` |
| `return_std_across_updates` | `1.119327` |
| `survives_vs_heuristic` | `False` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | return_std |
| --- | --- | --- |
| tuned_heuristic_baseline | 22.7541 | 0.0 |
| mappo_comparison | 27.966 | 1.119327 |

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

Labeled strictly as a comparison baseline (not novelty). Update instability is reported directly via return_std_across_updates and mean_clip_frac.
