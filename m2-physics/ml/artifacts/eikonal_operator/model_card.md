# Model 5 — `EikonalOperator` (Neural Anisotropic Eikonal Operator)

- **Provenance:** `simulated-trained` (`160` train / `32` val / `32` test disjoint scenarios)
- **Parameters:** `186081`
- **Verdict:** **`PARTIAL`**
- **Test MAE:** `8.853` min (RMSE `12.766`) vs const baseline `35.131` min
- **Batched CPU Throughput:** operator `3276.3` fields/s vs Dijkstra `154.4` fields/s (**`21.22×`**)
- **Export:** TorchScript diff `0.00e+00`; `onnx_exported: false`
