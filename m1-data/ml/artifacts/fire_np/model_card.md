# Model Card — `FireNP`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `26882`
- **Wall Time (s):** `4.482`
- **Kill-Criteria Verdict:** **`KEPT`** — K=16 MAE 0.161 vs const 0.287 vs GBM 0.163; cov90=0.874.
- **Export Parity:** TorchScript diff `0.00e+00` (ok=True); ONNX exported=False (onnx/onnxscript not installed in offline environment; TorchScript parity verified instead.)

## Intended Use

Attentive conditional neural process for zero-gradient ROS multiplier adaptation.

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 26882,
  "wall_time_s": 4.482,
  "by_context_k": {
    "4": {
      "fire_np_mae": 0.1726,
      "constant_mae": 0.2861,
      "gbm_mae": 0.2096,
      "coverage_90": 0.8108
    },
    "8": {
      "fire_np_mae": 0.1629,
      "constant_mae": 0.2885,
      "gbm_mae": 0.1964,
      "coverage_90": 0.8481
    },
    "16": {
      "fire_np_mae": 0.1613,
      "constant_mae": 0.2872,
      "gbm_mae": 0.1625,
      "coverage_90": 0.8742
    },
    "32": {
      "fire_np_mae": 0.1313,
      "constant_mae": 0.2749,
      "gbm_mae": 0.1026,
      "coverage_90": 0.9187
    }
  },
  "bias_robustness_mae": {
    "x0.6": 0.2096,
    "x1.5": 0.2621
  },
  "verdict": "KEPT",
  "tag": "simulated-trained"
}
```
