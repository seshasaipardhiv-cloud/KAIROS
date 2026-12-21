# Model Card — `MultimodalFusionNet` (Phase 4)

- **Provenance:** Separate S2 optical (`6ch`) and S1 SAR (`6ch`) encoders with explicit binary modality masks (`40/327` real events miss S1!), optional modality dropout (`p=0.25`), and optional 1D-CNN NASA POWER `9x31` weather FiLM conditioning.
- **Data:** `EO4Wildfires` (`CC BY-SA 4.0`), `206` train / `55` val / `66` test real event-disjoint cubes (`64x64`, CPU, 20 epochs, 3 seeds `[42, 101, 202]`).
- **Results (EO4W Test Clean / Optical Dropped / SAR Dropped PR-AUC):**
  - **`cross_attention`** (`255,457` params): **`0.74426 ± 0.00376`** / `0.68109` / `0.70436` (`F1=0.72079`)
  - **`late_fusion`** (`235,586` params): `0.73962 ± 0.00614` / `0.68956` / `0.6886` (`F1=0.7171`)
  - **`cross_attn_wx_film`** (`270,881` params): `0.73167 ± 0.00402` / `0.68911` / `0.7056`
  - **`cross_attn_moddrop`** (`255,457` params): `0.72719 ± 0.00347` / **`0.70186`** / `0.70557`
  - **`gated_fusion`** (`287,521` params): `0.72033 ± 0.01912` (negative vs early_concat)
- **Limitations:** Static post-fire `burned_mask` (NOT active-fire or dynamic spread forecasting). `1.03%` of full 31,730-event archive.
