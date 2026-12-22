# Model Card: Model 10: Adversarial Scenario Designer (Minimax Regret + Diversity)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `e21d7f5-dirty`
- **Config hash:** `70989b6d49a5e376bb686acb3bca1878f5f8b78ee29f59c30053fe8f631ace80`
- **Params:** `12554` | **Forward FLOPs:** `540992` | **Wall time (s):** `8.867`
- **ONNX parity max abs diff:** `2.384185791015625e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `adversarial_policy_stress_mean_J` | `262.3982` |
| `adversarial_stress_worst_J` | `425.4925` |
| `contract_valid_rate` | `1.0` |
| `diversity_score` | `0.649126` |
| `gate_violations` | `0` |
| `heuristic_stress_mean_J` | `255.8678` |
| `robustness_gain_J` | `16.6742` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |
| `uniform_policy_stress_mean_J` | `279.0724` |
| `uniform_stress_worst_J` | `416.3466` |

## Ablation Table

| variant | stress_mean_J | stress_worst_J |
| --- | --- | --- |
| heuristic_stress | 255.8678 | 383.0456 |
| uniform_trained_alphafire | 279.0724 | 416.3466 |
| adversarial_finetuned_alphafire | 262.3982 | 425.4925 |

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
