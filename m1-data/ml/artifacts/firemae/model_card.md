# Model Card — `FireMAE`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `307072`
- **Wall Time (s):** `2.784`
- **Kill-Criteria Verdict:** **`DROPPED`** — masked-encoder recon MSE 0.2093 vs train-mean 0.1991; downstream wins=0/3 at n_labeled=32.
- **Export Parity (TorchScript):** size `1292237` B, latency `6.895` ms, `peak_python_bytes` `1223` B *(Python heap allocations only, not total process or PyTorch tensor memory)*, max_abs_diff `2.38e-07` (ok=True), edge_ok=True
- **torch.export Feasibility:** ok=True (torch.export.export succeeded on CPU; in-memory graph check only, no `.pt2` artifact saved)
- **ONNX Export:** exported=False (onnx/onnxscript not installed in offline environment (onnxruntime only); TorchScript CPU parity verified.)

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
  "wall_time_s": 2.784,
  "masked_mse": 0.20925,
  "train_mean_baseline_mse": 0.19913,
  "burned_area_mae_baseline": 4.1134,
  "burned_area_mae_frozen": 4.108,
  "burned_area_mae_finetuned": 7.8607,
  "arrival_mae_baseline": 0.6466,
  "arrival_mae_frozen": 0.6781,
  "regime_acc_baseline": 0.5,
  "regime_acc_frozen": 0.5,
  "downstream_wins": 0,
  "mask_leakage_fix": "masked tokens zeroed strictly before encoder self-attention",
  "verdict": "DROPPED",
  "tag": "simulated-trained"
}
```
