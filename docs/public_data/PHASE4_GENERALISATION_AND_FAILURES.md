# KAIROS Phase 4 — Generalisation, Hypothesis Evaluation (`H1`–`H6`), and Failure Analysis

## 1. Formal Hypothesis Summary (`H1`–`H6`)

| ID | Hypothesis | Dataset & Baseline | Observed Effect Size & Uncertainty | Honest Verdict |
|---|---|---|---|---|
| **H1** | Multispectral S2 (12ch) outperforms RGB (3ch) | Sen2Fire `scene4` (127 patches, 2 seeds) | On `SegFormerMiT`: `ROC` `0.578 → 0.752` (`+0.174`), `F1` `0.115 → 0.174`, `PR-AUC` `0.135 → 0.139`. On `UNet`: `PR-AUC` `0.061 → 0.053` (flat/negative). | **`PARTIAL / ARCH-DEPENDENT`** (strong ROC/F1 gain on SegFormer, flat on U-Net) |
| **H2** | Sentinel-1 SAR complements optical & works under optical occlusion | EO4Wildfires (327 events, 66 test, 3 seeds) | Clean `PR-AUC`: `optical_only` `0.717` vs `cross_attn` `0.744` (`+0.028`). Under complete optical occlusion (`mask_opt=0`), SAR-enabled models retain **`0.681–0.709`** vs `0.498` random. | **`SUPPORTED`** |
| **H3** | Cross-attention / gated fusion outperforms early concatenation | EO4Wildfires (66 test events, 3 seeds) | **`cross_attention`** `0.7443 ± 0.0038` vs `early_concat` `0.7255 ± 0.0043` (**`+0.0187`**, all 3 seeds win; event-boot 95% CIs overlap slightly). **`gated_fusion`** `0.7203 ± 0.0191` **loses** to `early_concat`. | **`PARTIAL`** (cross-attention consistent win; gated fusion **negative**) |
| **H4** | Sentinel-5P aerosol improves active-fire detection beyond Phase 3 | Sen2Fire `scene4` (127 patches, 3 seeds vs 2 seeds) | On `SegFormerMiT`: `12ch → 13ch` lifts `PR-AUC` **`0.139 → 0.231` (`+66%`)**, **`F1` `0.174 → 0.338` (`+94%`)**. On `UNet`: `0.053 → 0.168`. Wide patch-level CIs (`n=5` pos test patches). | **`DIRECTIONALLY SUPPORTED`** (strong mean lift; needs larger test set for narrow CIs) |
| **H5** | Explicit missing-modality handling + modality dropout improves robustness | EO4Wildfires (40/327 real missing S1 + controlled drop tests) | `cross_attn_moddrop` trades `-0.0171` clean PR (`0.744 → 0.727`) for **`+0.0208` optical-dropped recovery (`0.681 → 0.702`)**. All 327 events safely mask missing S1 without crashing or faking zeros. | **`SUPPORTED`** (clean-vs-robustness trade-off quantified) |
| **H6** | Stronger transformer/ConvNeXt encoders beat U-Net baseline | Sen2Fire (127) & EO4W (327) | **Sen2Fire:** `SegFormerMiT` **`0.231 / F1 0.338`** clearly beats `UNet` `0.168 / 0.153`; `Swin` (`0.084`) & `ConvNeXt` (`0.140`) **lose**. **EO4W:** `SegFormerMiT` (`0.727`, top `evF1=0.700`) beats `early_concat` (`0.726`), trails compact `cross_attention` (`0.744`). | **`MIXED / ARCH-SPECIFIC`** (`SegFormerMiT` wins; scratch `Swin` fails at small n) |

## 2. Observed Failure Modes

1. **Smoke, Haze & Low-Contrast Active Fire (`Sen2Fire`, see `failure_cases_scene4.png`):**
   - RGB-only models systematically miss fire pixels obscured by smoke plumes (`unet_rgb` `F1=0.016`, `segformer_rgb` `ROC=0.578`).
   - Adding SWIR/NIR + S5P aerosol recovers substantial precision/recall, though thin smoke halos still generate false positives along active fire flanks.
2. **Sparse-Class Seed Sensitivity (`Sen2Fire`):**
   - With only `8` positive training patches and `5` positive test patches, `UNet` `F1` swung from `0.431` (`s=42`) to `0.007` (`s=202`) — a **60× variance**! `SegFormerMiT` narrowed the spread (`0.154–0.466`), and `swin_tiny_seg` collapsed on `s=202` (`ROC=0.360`).
3. **Threshold Misalignment Across Geographic Scenes:**
   - Thresholds selected on `scene3` (`pos_frac=1.87%`) transfer imperfectly to `scene4` (`pos_frac=5.66%`), occasionally producing extreme FPR (`convnext s=101`: `FPR=0.374`, `swin s=42`: `FPR=0.345`) or near-zero recall (`unet s=202`: `F1=0.007`).
4. **Probability Calibration Gap:**
   - `pos_weight` Dice+BCE training causes overconfident raw probabilities on `Sen2Fire` (`Brier=0.084–0.215` vs prevalence `0.054`). Post-hoc temperature scaling on `scene3` validation is required before feeding scores into downstream posterior likelihoods.
5. **Missing Sentinel-1 Overpasses (`EO4Wildfires`, `12.2%` of real events):**
   - `40/327` real events genuinely lack Sentinel-1 SAR. Without explicit `mask_aux`, models degrade sharply; with modality dropout (`cross_attn_moddrop`), optical-occluded PR-AUC recovers by `+0.021`.
6. **Underdispersed Raw NWP Ensembles (`GEFS v12` vs 24 US Airport Stations):**
   - Across `361` verified cases (`Jan 15`, `Jul 15`, `Oct 15` × `f006/f024`), raw 5-member GEFS v12 exhibits severe **U-shaped rank histograms** and **`spread/skill = 0.13–0.35`** — blindly trusting raw 0.5° ensemble spread would drastically underestimate local wildfire weather uncertainty.
7. **Geographic Distribution Shift (`P5_fpa_fod_v2` preserved from Phase 3):**
   - Holding out `Mountain_West + Southwest` completely dropped LGB `log1p_R²` from `0.112 → 0.032` and collapsed XGBoost to `-0.188`.

## 3. Claim Boundaries

- **Observation extraction ≠ spread forecasting:** Neither `Sen2Fire` active-fire masks nor `EO4Wildfires` static burn scars validate dynamic arrival-time propagation.
- **No physics bypass:** KAIROS's audited physics engine (`m2-physics/py/engine.py`), posterior SMC filter, and rigor gap-gates (`N1–N5`) remain completely intact and unmodified.
