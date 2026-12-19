# Model 5 v2 — `EikonalOperatorV2` (Physics-Residual U-Net)

- **Provenance:** `simulated-trained` (`480` train / `64` val / `32` locked test; v1 preserved untouched)
- **Parameters:** `267577`
- **Verdict:** **`PARTIAL`** (target `<= 2.5` min MAE)
- **Test MAE:** **`3.657` min** (`RMSE 5.809`) vs v1 `8.853` vs aniso prior `5.769` vs const `35.065`
- **Breakdown:** no-barrier `2.995` min | with-barrier `3.717` min
- **Batched CPU speedup vs Dijkstra:** **`32.05×`** (`5915.3` vs `184.6` fields/s)
