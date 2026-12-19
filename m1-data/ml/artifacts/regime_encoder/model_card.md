# Model Card — `RegimeEncoder`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `19832`
- **Wall Time (s):** `2.355`
- **Kill-Criteria Verdict:** **`KEPT`** — ARI 1.000 vs k-means 0.737; linear probe acc 1.000 vs k-means 0.425.
- **Export Parity:** TorchScript diff `0.00e+00` (ok=True); ONNX exported=False (onnx/onnxscript not installed in offline environment; TorchScript parity verified instead.)

## Intended Use

Contrastive weather-window encoder for RegimeTable clustering.

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 19832,
  "wall_time_s": 2.355,
  "ari_ml": 1.0,
  "ari_kmeans_baseline": 0.7367,
  "linear_probe_acc_ml": 1.0,
  "linear_probe_acc_kmeans_baseline": 0.425,
  "stub_policy_gain": 0.18,
  "verdict": "KEPT",
  "tag": "simulated-trained"
}
```
