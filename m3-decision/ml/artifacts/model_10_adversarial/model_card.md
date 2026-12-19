# Model Card: Model 10: Adversarial Scenario Designer (Minimax Regret + Diversity)

- **Provenance tag:** `simulated-trained`
- **Compute tier:** `T0` (`device=cpu`)
- **Git SHA:** `9e5f55f`
- **Config hash:** `2582cb71c36f56e0651ffd16ed521b508b5053ac3d24a7a09e13d0eee1073a7f`
- **Params:** `12554` | **Forward FLOPs:** `467264` | **Wall time (s):** `11.763`
- **ONNX parity max abs diff:** `1.1920928955078125e-06` (`runtime=onnxruntime_cpu`)
- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)
- **OOD fallback:** Deterministic `tuned_heuristic_actions`

## Metrics

| Metric | Value |
| --- | --- |
| `adversarial_policy_stress_mean_J` | `48.1414` |
| `adversarial_stress_worst_J` | `134.1846` |
| `contract_valid_rate` | `1.0` |
| `diversity_score` | `0.339935` |
| `gate_violations` | `0` |
| `heuristic_stress_mean_J` | `200.2761` |
| `robustness_gain_J` | `-0.2133` |
| `survives_kill_criteria` | `True` |
| `tag` | `simulated-trained` |
| `uniform_policy_stress_mean_J` | `47.9281` |
| `uniform_stress_worst_J` | `134.1846` |

## Ablation Table

| variant | stress_mean_J | stress_worst_J |
| --- | --- | --- |
| heuristic_stress | 200.2761 | 209.0907 |
| uniform_trained_alphafire | 47.9281 | 134.1846 |
| adversarial_finetuned_alphafire | 48.1414 | 134.1846 |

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
