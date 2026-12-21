# Model Card — `segformer_mit_b0` (Phase 4)

- **Provenance:** Trained from scratch (`pretrained_weights=False`, CPU `torch 2.14.1+cpu`, 3 seeds `[42, 101, 202]`).
- **Multispectral stem:** Dedicated `SpectralStem` (`1x1` spectral mixer + patchify conv + `LayerNorm2d`) preserving all physical bands (never drops bands).
- **Sen2Fire (`scene1+2=78` train / `scene3=25` val / `scene4=24` test, `128x128`, 13ch active-fire mask, `CC BY 4.0`):**
  - Params: `824,161` | Mean train time: `78.98s` | Latency: `13.64 ms/patch`
  - Test PR-AUC: **`0.23084 ± 0.09021`** (const prev=`0.05659`)
  - Test ROC-AUC: `0.74237` | F1 (val th): `0.33826` | IoU: `0.21107` | Brier: `0.08373`
- **EO4Wildfires (`206` train / `55` val / `66` test events, `64x64`, 12ch S1+S2 burned-area mask, `CC BY-SA 4.0`):**
  - Mapped key: `segformer_mit_b0` | Test Clean PR-AUC: `0.72661 ± 0.00472` | Event Macro F1: `0.70041`
- **Limitations:** Trained on bounded real-data subsets (`127/2,466` Sen2Fire patches; `327/31,730` EO4W events) without pretrained weights; **NOT** dynamic fire-spread forecasting.
