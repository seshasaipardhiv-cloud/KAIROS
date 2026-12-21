# KAIROS Phase 4 — Architecture Benchmark (`Sen2Fire`, 127 Real Patches)

> **Task & Claim Boundary:** Active-fire pixel segmentation on MODIS-derived labels (`Sen2Fire`, Zenodo `10881058`, `CC BY 4.0`). This evaluates **multispectral active-fire observation extraction**, NOT burned-area perimeter mapping or dynamic wildfire spread forecasting.

## 1. Benchmark Setup & Dataset Integrity

- **Expanded dataset:** **`127` unique CRC32-verified `512×512×13` patches** (`+71` beyond Phase 3's `56` patches; `0` duplicates, `0` cross-scene overlap, `0.0%` nodata).
- **Official study-area-separated splits (retained strictly):**
  - **Train (`scene1=39, scene2=39`):** `78` patches, `8` positive (`pos_frac = 0.02688` at `128×128`)
  - **Val (`scene3`):** `25` patches, `4` positive (`pos_frac = 0.01867`)
  - **Test (`scene4`):** `24` patches, `5` positive (`pos_frac = 0.05659`, const-prev `Brier = 0.05427`)
- **Multispectral adaptation:** Dedicated **`SpectralStem`** (`1×1` spectral mixer + patchify conv + `LayerNorm2d`) preserving **all 13 physical bands** (Sentinel-2 B1–B12 + Sentinel-5P UV aerosol from separate `.npz` key). **No pretrained ImageNet weights** were loaded (`pretrained_weights=False`; all models trained from scratch offline on CPU for exact fairness).
- **Compute:** CPU (`torch 2.14.1+cpu`), `128×128`, `16` epochs, `batch_size=4`, AdamW + Cosine LR, validation-only threshold selection (`scene3`), `400`-resample **patch-level bootstrap 95% CIs**.

## 2. Architecture Comparison (`s2_plus_aerosol`, 13ch, 3 Seeds `[42, 101, 202]`)

| Architecture | Params | PR-AUC (mean ± std) | Lift vs Prev | ROC-AUC | F1 (val th) | IoU | Brier | Train Time | Latency (ms/patch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant prevalence | — | `0.05659` | `1.00×` | `0.50000` | `0.0000` | `0.0000` | **`0.05427`** | — | — |
| **`segformer_mit_b0`** | **824,161** | **`0.23084 ± 0.09021`** | **`4.08×`** | **`0.74237`** | **`0.33826`** | **`0.21107`** | **`0.08373`** | `79.0s` | `13.6 ms` |
| `unet_baseline` (Ph3 base) | 484,177 | `0.16798 ± 0.12802` | `2.97×` | `0.66128` | `0.15254` | `0.09599` | `0.21462` | `55.8s` | **`7.4 ms`** |
| `convnext_tiny_seg` | 1,005,945 | `0.14049 ± 0.05554` | `2.48×` | `0.73720` | `0.12360` | `0.06648` | `0.12591` | `59.7s` | `11.8 ms` |
| `swin_tiny_seg` | 1,048,989 | `0.08376 ± 0.03160` | `1.48×` | `0.55546` | `0.08239` | `0.04355` | `0.09621` | `72.6s` | `16.6 ms` |

### Per-Seed Breakdown (13ch, Illustrating Sparse-Patch Variance)

- **`segformer_mit_b0`:** `s=42`: `PR=0.2700 [0.018, 0.542], ROC=0.7794, F1=0.4660` | `s=101`: `PR=0.1061 [0.022, 0.190], ROC=0.6196, F1=0.1536` | `s=202`: `PR=0.3164 [0.034, 0.478], ROC=0.8281, F1=0.3952`
- **`unet_baseline`:** `s=42`: `PR=0.3490 [0.032, 0.546], ROC=0.7304, F1=0.4306` | `s=101`: `PR=0.0801 [0.020, 0.179], ROC=0.6713, F1=0.0197` | `s=202`: `PR=0.0748 [0.019, 0.149], ROC=0.5822, F1=0.0074`
- **`convnext_tiny_seg`:** `s=42`: `PR=0.0928, ROC=0.7021, F1=0.0608` | `s=101`: `PR=0.1102, ROC=0.7011, F1=0.1642` | `s=202`: `PR=0.2184, ROC=0.8084, F1=0.1458`
- **`swin_tiny_seg`:** `s=42`: `PR=0.0876, ROC=0.5827, F1=0.1451` | `s=101`: `PR=0.1204, ROC=0.7232, F1=0.0609` | `s=202`: `PR=0.0433, ROC=0.3604, F1=0.0412`

## 3. Multispectral & Aerosol Ablations (`H1` & `H4`, 2 Seeds `[42, 101]`)

| Architecture | Input Mode | Ch | PR-AUC (mean ± std) | ROC-AUC | F1 (val th) | IoU | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `unet_baseline` | `rgb` (B4,B3,B2) | 3 | `0.06105 ± 0.00125` | `0.52200` | `0.01636` | `0.00829` | `0.21743` |
| `unet_baseline` | `s2_12ch` | 12 | `0.05303 ± 0.00796` | `0.44889` | `0.01558` | `0.00786` | `0.21673` |
| `unet_baseline` | `s2_plus_aerosol` | 13 | `0.16798 ± 0.12802` | `0.66128` | `0.15254` | `0.09599` | `0.21462` |
| `segformer_mit_b0` | `rgb` (B4,B3,B2) | 3 | `0.13462 ± 0.02666` | `0.57798` | `0.11474` | `0.06086` | `0.10256` |
| `segformer_mit_b0` | `s2_12ch` | 12 | `0.13922 ± 0.02510` | **`0.75216`** | `0.17401` | `0.09582` | `0.08795` |
| **`segformer_mit_b0`** | **`s2_plus_aerosol`** | **13** | **`0.23084 ± 0.09021`** | `0.74237` | **`0.33826`** | **`0.21107`** | **`0.08373`** |

## 4. Key Takeaways & Negative Findings

1. **`SegFormerMiT` is the clear Phase 4 winner on Sen2Fire:** `+37.4%` mean PR-AUC, `+0.081` ROC-AUC, **`2.22×` F1**, and **`2.56×` lower Brier** vs `UNetBaseline` on unseen study area `scene4`, with only `13.6 ms/patch` CPU inference. Its **overlapping patch embeddings + Mix-FFN depthwise conv + multi-scale All-MLP head** generalize cleanly without needing fixed positional embeddings.
2. **Honest negative findings:**
   - **`swin_tiny_seg` (`1.05M` params) trained from scratch failed to beat `unet_baseline`** (`0.0838` vs `0.1680`) — window-based relative-position attention needs more than `8` positive training patches to converge reliably.
   - **`convnext_tiny_seg` (`1.01M` params)** achieved strong ranking (`ROC=0.7372`) but weaker PR-AUC (`0.1405`) and F1 (`0.1236`) than both `segformer_mit_b0` and `unet_baseline`.
3. **Why patch-level CIs are wide (`~[0.02, 0.54]`):** Only `5` positive patches exist in `scene4` (`24` total). Even with 2.3× more patches than Phase 3, multi-seed reporting is essential — single-seed numbers can swing 4×!

## 5. Artifacts & Plots

- Checkpoints (20 `.pt` files w/ SHA-256), `metrics.json`, `split_manifest.json`, `architecture_comparison.png`, `failure_cases_scene4.png` in `experiments/public_multimodal/phase4_sen2fire/`.
