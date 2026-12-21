# Model Card — `RegimeEncoder`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `19832`
- **Wall Time (s):** `1.554`
- **Kill-Criteria Verdict:** **`PARTIAL`** — seed ARI 0.227 vs km 0.737; true ARI 0.272 vs km 0.610; aug ARI 0.934 vs km 0.470; probe acc 0.975 vs km-OHE 0.650 vs raw-LR 0.975; shift acc 0.650 vs raw-LR 0.825.
- **Export Parity (TorchScript):** size `108818` B, latency `1.705` ms, `peak_python_bytes` `1972` B *(Python heap allocations only, not total process or PyTorch tensor memory)*, max_abs_diff `0.00e+00` (ok=True), edge_ok=True
- **torch.export Feasibility:** ok=True (torch.export.export succeeded on CPU; in-memory graph check only, no `.pt2` artifact saved)
- **ONNX Export:** exported=False (onnx/onnxscript not installed in offline environment (onnxruntime only); TorchScript CPU parity verified.)

## Intended Use

Contrastive weather-window encoder for RegimeTable clustering (note: fair audit shows strength is augmentation invariance, not superior raw-regime clustering).

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 19832,
  "wall_time_s": 1.554,
  "ari_seed_to_seed_ml": 0.227,
  "ari_seed_to_seed_kmeans": 0.7367,
  "ari_clean_vs_aug_ml": 0.9338,
  "ari_clean_vs_aug_kmeans": 0.4704,
  "ari_vs_true_ml": 0.2723,
  "ari_vs_true_kmeans": 0.6104,
  "linear_probe_acc_ml": 0.975,
  "linear_probe_acc_kmeans_ohe": 0.65,
  "linear_probe_acc_raw_logreg": 0.975,
  "shifted_acc_ml": 0.65,
  "shifted_acc_raw_logreg": 0.825,
  "policy_loss_fixed": 0.475,
  "policy_loss_ml": 0.01,
  "policy_loss_raw_logreg": 0.02,
  "measured_policy_gain_vs_fixed": 0.465,
  "probe_ece": 0.35068,
  "probe_brier": 0.13387,
  "confusion_matrix": [
    [
      9,
      1,
      0,
      0
    ],
    [
      0,
      10,
      0,
      0
    ],
    [
      0,
      0,
      10,
      0
    ],
    [
      0,
      0,
      0,
      10
    ]
  ],
  "verdict": "PARTIAL",
  "tag": "simulated-trained"
}
```
