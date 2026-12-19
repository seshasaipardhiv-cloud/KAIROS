# Model Card — `FireMAE v2` (Recovery Experiment)

- **Status:** Isolated recovery experiment under `experiments/firemae_recovery/` (original `FireMAE` checkpoint preserved untouched).
- **Provenance Tag:** `simulated-trained`
- **Selected Config (VAL ONLY):** `norm_mr60_p3x8_med_obs0_e40`
- **Parameters:** `559392`
- **Verdict:** **`KEPT`**
- **Export Parity:** TorchScript max_abs_diff `2.38e-07` (ok=True); `onnx_exported: false` (missing `onnx`/`onnxscript` offline).

## Test Results (3 Independent Seeds)

- 6-physical-ch MSE: **`0.02312 ± 0.00038`** vs TrainMean `0.23177` vs VisibleMean `0.03105` vs Orig FireMAE `0.20832`
- 7-cont-ch MSE (incl. random cloud mask `obs_mask`): **`0.05667 ± 0.00075`** vs TrainMean `0.22550` vs VisibleMean `0.05503` vs Orig FireMAE `0.21044`
- Downstream wins at `n_labeled=32` by seed: `[2, 2, 2]` (out of 3 tasks)
