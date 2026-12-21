# Model Card: Model 11: MAPPO (Comparison Baseline, NOT Novelty)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `8d3eff9`
- **Config hash:** `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`
- **Params:** `12290` | **Forward FLOPs:** `540480` | **Wall time (s):** `6.569`
- **ONNX parity max abs diff:** `1.4901161193847656e-07` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `cvar_025_J` | `183.536` |
| `gate_violations` | `0` |
| `heuristic_mean_J` | `101.2908` |
| `label` | `comparison_baseline_not_novelty` |
| `mean_J` | `61.5411` |
| `mean_clip_frac` | `0.0` |
| `p95_latency_ms` | `22.17` |
| `return_std_across_updates` | `0.874567` |
| `survives_vs_heuristic` | `True` |
| `tag` | `simulated-trained` |

## Ablation Table

| variant | mean_J | return_std |
| --- | --- | --- |
| tuned_heuristic_baseline | 101.2908 | 0.0 |
| mappo_comparison | 61.5411 | 0.874567 |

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
