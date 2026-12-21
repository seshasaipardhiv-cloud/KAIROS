# Model 7 — `PosteriorGenerator` + Defensive SMC

- **Provenance:** `simulated-trained` (`160` train / `32` test disjoint scenarios)
- **Parameters:** `15653`
- **Verdict:** **`KEPT`**
- **Exact-posterior toy check:** mu err `0.01275`, var err `0.00209`
- **Defensive SMC vs Plain PF (N=24):** IoU `0.8119` vs `0.1885`; MAE `0.0675` vs `0.4284`; cov90 `0.8989`
- **Unobserved-cell invariant:** Observation guidance & likelihood evaluate strictly where `obs_mask == 1`.
- **Export:** TorchScript diff `0.00e+00`; `onnx_exported: false`
