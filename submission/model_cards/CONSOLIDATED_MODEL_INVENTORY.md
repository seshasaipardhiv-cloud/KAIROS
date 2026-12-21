# KAIROS — Consolidated Model Inventory

All models across core simulation modules (`M1–M3`) and real-public-data experiments (`Phase 3 & Phase 4`). Every metric originates from verified repository JSON files.

| ID / Model | Architecture | Params | Data Type | Implemented | Trained | Evaluated | Checkpoint | Environment | Verdict |
|---|---|---:|---|:---:|:---:|:---:|:---:|---|:---:|
| **M1: FireMAE v1** | Spatiotemporal MAE | `307,072` | Simulated | Yes | Yes | Yes | `.pt` + TS | CPU | **`DROPPED`** |
| **M1: FireMAE v2** | Masked 3D MAE (promoted) | `559,392` | Simulated | Yes | Yes | Yes | `.pt` | CPU | **`KEPT`** |
| **M1: DataDefectModel** | Multi-head U-Net | `119,580` | Simulated | Yes | Yes | Yes | `.pt` + TS | CPU | **`PARTIAL`** |
| **M1: RegimeEncoder** | 1D Dilated-Conv InfoNCE | `19,832` | Simulated | Yes | Yes | Yes | `.pt` + TS | CPU | **`PARTIAL`** |
| **M1: FireNP** | Attentive Neural Process | `26,882` | Simulated | Yes | Yes | Yes | `.pt` + TS | CPU | **`KEPT`** |
| **M2: DiffEikonal** | Soft-min Autograd Physics | — | Physics | Yes | N/A | Yes | Code | CPU | **`VALIDATED`** |
| **M2: EikonalOperator v1/v2** | Residual U-Net Operator | `186K / 268K` | Simulated | Yes | Yes | Yes | `.pt` + TS | CPU | **`PARTIAL`** |
| **M2: PosteriorGen + SMC** | Rectified Flow + SMC | `15,653` | Simulated | Yes | Yes | Yes | `.pt` | CPU | **`KEPT`** |
| **M3: Model 8 AlphaFire** | Policy-Value Net | `12,554` | Simulated | Yes | Yes | Yes | `.pt` (git-ignored) | CPU | **`SURVIVE`** |
| **M3: Model 9 WorldModel** | Latent Dynamics | `4,045` | Simulated | Yes | Yes | Yes | `.pt` (git-ignored) | CPU | **`SURVIVE`** |
| **M3: Model 10 Adversarial** | Robust Policy Net | `12,554` | Simulated | Yes | Yes | Yes | `.pt` (git-ignored) | CPU | **`SURVIVE`** |
| **M3: Model 11 MAPPO** | Multi-Agent PPO | `12,290` | Simulated | Yes | Yes | Yes | `.pt` (git-ignored) | CPU | **`KILL/MARGINAL`** |
| **M3: S7 Distilled Policy** | Distilled MLP | `2,017` | Simulated | Yes | Yes | Yes | `.pt` (git-ignored) | CPU | **`KILL/MARGINAL`** |
| **P4: UNetBaseline** | Phase 3 Compact U-Net | `484,177` | Real (`Sen2Fire`) | Yes | Yes | Yes | `phase4_sen2fire/` | CPU | Baseline |
| **P4: SegFormerMiT** | MiT-B0 + Mix-FFN + All-MLP | `824,161` | Real (`Sen2Fire`/`EO4W`) | Yes | Yes | Yes | `phase4_sen2fire/`, `eo4w/` | CPU | **Best Sen2Fire (`0.231`)** |
| **P4: SwinSegNet** | W-MSA/SW-MSA + FPN | `1,048,989` | Real (`Sen2Fire`/`EO4W`) | Yes | Yes | Yes | `phase4_sen2fire/`, `eo4w/` | CPU | Negative vs UNet (P2) |
| **P4: ConvNeXtSeg** | `7×7` DWConv + FPN | `1,005,945` | Real (`Sen2Fire`/`EO4W`) | Yes | Yes | Yes | `phase4_sen2fire/`, `eo4w/` | CPU | Negative vs UNet (P2) |
| **P4: MultimodalFusionNet** | Dual-enc + 6 modes + wx FiLM | `118K–288K` | Real (`EO4W`, 327 ev) | Yes | Yes | Yes | `phase4_eo4w_fusion/` | CPU | **Best EO4W (`0.744`)** |
| **P3: P5 FPA-FOD v2** | LightGBM + XGBoost (non-DL) | GBDT | Real (`FPA-FOD`, 33.6k) | Yes | Yes | Yes | `p5_fpa_fod_v2/` | CPU | Diagnostic Baseline |
| **P3: P6 Weather v2** | GP (`RBF+White`) + LGB | Non-DL | Real (24 st, 41.5k pairs) | Yes | Yes | Yes | `p6_n3_weather_v2/` | CPU | Validated Det. Pilot |
| **P4: GEFS v12 5-mem** | NWP Ensemble Verification | N/A | Real (361 cases) | Yes | N/A | Yes | `phase4_gefs_multidate/` | CPU (`eccodes`) | Underdispersed Warn |

*Checkpoint SHA-256 hashes for all `89` local checkpoint files live in [../manifests/checkpoint_manifest.csv](../manifests/checkpoint_manifest.csv).*
