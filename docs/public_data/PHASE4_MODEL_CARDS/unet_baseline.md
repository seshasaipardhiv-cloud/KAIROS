# Model Card — `unet_baseline` (Phase 4)

- **Provenance:** Trained from scratch (`pretrained_weights=False`, CPU `torch 2.14.1+cpu`, 3 seeds `[42, 101, 202]`).
- **Multispectral stem:** Dedicated `SpectralStem` (`1x1` spectral mixer + patchify conv + `LayerNorm2d`) preserving all physical bands (never drops bands).
- **Sen2Fire (`scene1+2=78` train / `scene3=25` val / `scene4=24` test, `128x128`, 13ch active-fire mask, `CC BY 4.0`):**
  - Params: `484,177` | Mean train time: `55.78s` | Latency: `7.36 ms/patch`
  - Test PR-AUC: **`0.16798 ± 0.12802`** (const prev=`0.05659`)
  - Test ROC-AUC: `0.66128` | F1 (val th): `0.15254` | IoU: `0.09599` | Brier: `0.21462`
- **EO4Wildfires (`206` train / `55` val / `66` test events, `64x64`, 12ch S1+S2 burned-area mask, `CC BY-SA 4.0`):**
  - Mapped key: `early_concat` | Test Clean PR-AUC: `0.72554 ± 0.00425` | Event Macro F1: `0.69471`
- **Limitations:** Trained on bounded real-data subsets (`127/2,466` Sen2Fire patches; `327/31,730` EO4W events) without pretrained weights; **NOT** dynamic fire-spread forecasting.
