# Model Card — `FireMAE v2` (Promoted Recovery Model)

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Version:** `2.0.0` (supersedes original `artifacts/firemae/`, which remains preserved as **`DROPPED`**)
- **Selected Config (val-only):** `norm_mr60_p3x8_med_obs0_e40`
- **Parameters:** `559392`
- **Normalization:** Train-only `chan_mean` / `chan_std` embedded in `weights.pt` and `model.pt`
- **Export Parity:** TorchScript `max_abs_diff=2.38e-07` (ok=True); `onnx_exported: false` (missing `onnx`/`onnxscript` offline)
- **Kill-Criteria Verdict:** **`KEPT`**

## Evidence (3 Training Seeds on 48 Shared Held-Out Scenarios)

- 6-physical-ch MSE: **`0.02312 ± 0.00038`** (RMSE `0.15205`) vs TrainMean `0.23177` vs VisibleMean `0.03105` vs Orig FireMAE `0.20832`
- 7-cont-ch MSE (incl. random `obs_mask`): `0.05667 ± 0.00075` vs VisibleMean `0.05503`
- Downstream frozen probe wins: `n=32`: `[2, 2, 2]`, `n=128`: `[3, 3, 3]`

## Important Statistical Caveat

- Seeds `101, 202, 303` are independent **training initializations** evaluated on the **same 48 held-out test scenarios and fixed mask** (`seed=4242`). Reported `±` std captures training-seed variance, not test-dataset sampling variance.
- No real wildfire event validation exists yet.

