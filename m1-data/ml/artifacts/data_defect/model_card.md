# Model Card — `DataDefectModel`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `119580`
- **Wall Time (s):** `1.858`
- **Kill-Criteria Verdict:** **`KEPT`** — macro-F1 0.716 vs rule baseline 0.184; inpaint MAE 0.1956 vs bilinear 0.1650.
- **Export Parity:** TorchScript diff `0.00e+00` (ok=True); ONNX exported=False (onnx/onnxscript not installed in offline environment; TorchScript parity verified instead.)

## Intended Use

Detects synthetic corruptions and inpaints raster gaps to modulate trust (K3 non-deleting).

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 119580,
  "wall_time_s": 1.858,
  "macro_f1_ml": 0.7157,
  "macro_f1_rule_baseline": 0.1837,
  "per_kind_f1": {
    "clean": 0.5556,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.4545,
    "spatial_shift": 1.0,
    "res_mismatch": 0.0,
    "wind_flip": 1.0
  },
  "per_kind_precision": {
    "clean": 0.5,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.3571,
    "spatial_shift": 1.0,
    "res_mismatch": 0.0,
    "wind_flip": 1.0
  },
  "per_kind_recall": {
    "clean": 0.625,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.625,
    "spatial_shift": 1.0,
    "res_mismatch": 0.0,
    "wind_flip": 1.0
  },
  "inpaint_mae_ml": 0.19557,
  "inpaint_mae_bilinear_baseline": 0.16504,
  "unseen_defect_detect_rate": 0.0,
  "verdict": "KEPT",
  "tag": "simulated-trained"
}
```
