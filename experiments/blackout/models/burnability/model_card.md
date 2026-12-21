# Model Card — Blackout Burnability Model

- Type: LightGBM (`model_lgb.pkl`), trained on 4,096 unique terrain cells (`simulated`).
- Validation: 5-fold contiguous spatial-block CV — OOF ROC-AUC `1.0`, Brier `0.0`.
- Caveat: `burnable == (land_cover != 'rock')` aligns `1.0` on CAL01; no-landcover ablation ROC-AUC `0.48085`.
