# Model Card — `swin_tiny_seg` (Phase 4)

- **Provenance:** Trained from scratch (`pretrained_weights=False`, CPU `torch 2.14.1+cpu`, 3 seeds `[42, 101, 202]`).
- **Multispectral stem:** Dedicated `SpectralStem` (`1x1` spectral mixer + patchify conv + `LayerNorm2d`) preserving all physical bands (never drops bands).
- **Sen2Fire (`scene1+2=78` train / `scene3=25` val / `scene4=24` test, `128x128`, 13ch active-fire mask, `CC BY 4.0`):**
  - Params: `1,048,989` | Mean train time: `72.64s` | Latency: `16.55 ms/patch`
  - Test PR-AUC: **`0.08376 ± 0.0316`** (const prev=`0.05659`)
  - Test ROC-AUC: `0.55546` | F1 (val th): `0.08239` | IoU: `0.04355` | Brier: `0.09621`
- **EO4Wildfires (`206` train / `55` val / `66` test events, `64x64`, 12ch S1+S2 burned-area mask, `CC BY-SA 4.0`):**
  - Mapped key: `swin_tiny_seg` | Test Clean PR-AUC: `0.72319 ± 0.01112` | Event Macro F1: `0.69773`
- **Limitations:** Trained on bounded real-data subsets (`127/2,466` Sen2Fire patches; `327/31,730` EO4W events) without pretrained weights; **NOT** dynamic fire-spread forecasting.
