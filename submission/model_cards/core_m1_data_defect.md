# Model Card — `DataDefectModel`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `119580`
- **Wall Time (s):** `0.809`
- **Kill-Criteria Verdict:** **`PARTIAL`** — raster-only clf macro-F1 0.681 vs raster rule 0.643 (clean F1=0.000, res_mismatch F1=1.000; oracle diag=0.810); pixel det F1=0.844 ECE=0.055; inpaint MAE 0.1261 vs bilinear 0.1390 (inp_ok=True); unseen@3.0=1.000 (sev_1.0=0.150).
- **Export Parity (TorchScript):** size `551985` B, latency `3.987` ms, `peak_python_bytes` `1972` B *(Python heap allocations only, not total process or PyTorch tensor memory)*, max_abs_diff `0.00e+00` (ok=True), edge_ok=True
- **torch.export Feasibility:** ok=True (torch.export.export succeeded on CPU; in-memory graph check only, no `.pt2` artifact saved)
- **ONNX Export:** exported=False (onnx/onnxscript not installed in offline environment (onnxruntime only); TorchScript CPU parity verified.)

## Intended Use

Detects synthetic corruptions and inpaints raster gaps to modulate trust (K3 non-deleting). Primary rule baseline is strictly raster-only; wind metadata oracle is logged separately.

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 119580,
  "wall_time_s": 0.809,
  "component_verdicts": {
    "classification": "DROPPED",
    "inpainting": "KEPT",
    "unseen_detection": "KEPT",
    "res_mismatch": "KEPT"
  },
  "macro_f1_ml": 0.681,
  "macro_f1_raster_rule_baseline": 0.6429,
  "metadata_oracle_diagnostic": {
    "note": "NOT a fair baseline: receives ground-truth wind_meta_flipped boolean unavailable to ML raster input.",
    "macro_f1_oracle": 0.8095,
    "per_kind_f1_oracle": {
      "clean": 0.6667,
      "unit_swap": 1.0,
      "sentinel_run": 1.0,
      "duplicate_row": 1.0,
      "spatial_shift": 0.0,
      "res_mismatch": 1.0,
      "wind_flip": 1.0
    }
  },
  "pixel_detection_f1": 0.8443,
  "detection_ece": 0.0554,
  "detection_brier": 0.10566,
  "per_kind_f1_ml": {
    "clean": 0.0,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.3,
    "spatial_shift": 1.0,
    "res_mismatch": 1.0,
    "wind_flip": 0.4667
  },
  "per_kind_f1_raster_rule": {
    "clean": 0.5,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 1.0,
    "spatial_shift": 0.0,
    "res_mismatch": 1.0,
    "wind_flip": 0.0
  },
  "per_kind_precision": {
    "clean": 0.0,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.3,
    "spatial_shift": 1.0,
    "res_mismatch": 1.0,
    "wind_flip": 0.35
  },
  "per_kind_recall": {
    "clean": 0.0,
    "unit_swap": 1.0,
    "sentinel_run": 1.0,
    "duplicate_row": 0.3,
    "spatial_shift": 1.0,
    "res_mismatch": 1.0,
    "wind_flip": 0.7
  },
  "confusion_matrix": [
    [
      0,
      0,
      0,
      4,
      0,
      0,
      6
    ],
    [
      0,
      10,
      0,
      0,
      0,
      0,
      0
    ],
    [
      0,
      0,
      10,
      0,
      0,
      0,
      0
    ],
    [
      0,
      0,
      0,
      3,
      0,
      0,
      7
    ],
    [
      0,
      0,
      0,
      0,
      10,
      0,
      0
    ],
    [
      0,
      0,
      0,
      0,
      0,
      10,
      0
    ],
    [
      0,
      0,
      0,
      3,
      0,
      0,
      7
    ]
  ],
  "inpaint_mae_ml": 0.12611,
  "inpaint_mae_bilinear_baseline": 0.13897,
  "unseen_defect_detect_by_severity": {
    "sev_1.0": 0.15,
    "sev_3.0": 1.0,
    "sev_6.0": 1.0
  },
  "verdict": "PARTIAL",
  "tag": "simulated-trained"
}
```
