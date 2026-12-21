# Model Card: Model 10: Adversarial Scenario Designer (Minimax Regret + Diversity)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `8d3eff9`
- **Config hash:** `625d5302716e381c5aa0e16d500df222e52f48a6ce65e3bc1bad38c5cb641c20`
- **Params:** `12554` | **Forward FLOPs:** `540992` | **Wall time (s):** `11.655`
- **ONNX parity max abs diff:** `2.384185791015625e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `adversarial_policy_stress_mean_J` | `66.4675` |
| `adversarial_stress_worst_J` | `197.3707` |
| `contract_valid_rate` | `1.0` |
| `diversity_score` | `0.649126` |
| `gate_violations` | `0` |
| `heuristic_stress_mean_J` | `177.5454` |
| `robustness_gain_J` | `-7.7381` |
| `survives_kill_criteria` | `False` |
| `tag` | `simulated-trained` |
| `uniform_policy_stress_mean_J` | `58.7294` |
| `uniform_stress_worst_J` | `174.1563` |

## Ablation Table

| variant | stress_mean_J | stress_worst_J |
| --- | --- | --- |
| heuristic_stress | 177.5454 | 279.8919 |
| uniform_trained_alphafire | 58.7294 | 174.1563 |
| adversarial_finetuned_alphafire | 66.4675 | 197.3707 |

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

Selected scenario minimax regrets and diversity score are recorded in metrics.json['selected_regrets'] and metrics.json['diversity_score'].
