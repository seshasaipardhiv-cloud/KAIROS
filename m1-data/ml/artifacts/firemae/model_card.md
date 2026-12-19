# Model Card — `FireMAE`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `307072`
- **Wall Time (s):** `3.379`
- **Kill-Criteria Verdict:** **`DROPPED`** — recon MSE 0.2223 vs mean-patch 0.1858; downstream wins=0/3 at n_labeled=32.
- **Export Parity:** TorchScript diff `2.38e-07` (ok=True); ONNX exported=False (onnx/onnxscript not installed in offline environment; TorchScript parity verified instead.)

## Intended Use

Spatiotemporal masked autoencoder backbone for wildfire tensors.

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 307072,
  "wall_time_s": 3.379,
  "masked_mse": 0.22227,
  "mean_patch_baseline_mse": 0.18575,
  "burned_area_mae_baseline": 4.1134,
  "burned_area_mae_frozen": 4.2015,
  "burned_area_mae_finetuned": 7.7409,
  "arrival_mae_baseline": 0.6466,
  "arrival_mae_frozen": 0.6955,
  "regime_acc_baseline": 0.5,
  "regime_acc_frozen": 0.375,
  "verdict": "DROPPED",
  "tag": "simulated-trained"
}
```
