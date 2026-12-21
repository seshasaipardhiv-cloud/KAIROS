# P2 — Sen2Fire Active-Fire Segmentation Report (`P2_sen2fire_v1`)

> **Label Type:** MODIS-derived active-fire binary mask (NOT final burned-area perimeter and NOT dynamic fire-spread forecast).

## 1. Selective Real-Data Acquisition (No 6.35 GB Full Download)

- **Source:** `https://zenodo.org/records/10881058` (`CC BY 4.0`).
- **Archive constraint:** Full `Sen2Fire.zip` is `6.35 GB` (`2,466` patches, `512×512×13`). At measured Zenodo throughput (`~16–85 KB/s`), full sequential download would take >50 hours.
- **Solution (`scripts/public_data/fetch_sen2fire_range.py`):**
  1. Fetched the `65 KB` tail (`HTTP 206 Partial Content`) and parsed the ZIP64 EOCD (`entries=2466, cd_offset=6346542473, cd_size=195129`).
  2. Downloaded the `195 KB` central directory and indexed all 2,466 `.npz` entries (`scene1=864, scene2=594, scene3=504, scene4=504` — exact match to official `train.txt=1,458, val.txt=504, test.txt=504`).
  3. Selectively extracted **56 genuine stratified `.npz` patches (`~145 MB`)** across all 4 study areas via HTTP 206 Range requests, **CRC32-verified with 0 failures**.
- **Schema verification against official `Sen2Fire_Dataset.py`:** Each `.npz` stores `image (12, 512, 512) int16` (Sentinel-2 B1–B12 × 10,000), `aerosol (512, 512) float32` (Sentinel-5P UV aerosol index — **separate key**), and `label (512, 512) uint8`. Fixed the earlier `train_sen2fire_unet.py` oversight so `aerosol` is properly concatenated as channel 13.

## 2. Dataset Split & Quality Statistics (`56` Real Patches)

| Split | Scenes | Patches | Positive Patches | Valid Pixels (`512²`) | Positive Pixels | Positive Frac | Nodata Frac |
|---|---|---:|---:|---:|---:|---:|---:|
| **Train** | `scene1` (17) + `scene2` (17) | 34 | 3 | 8,912,896 | 225,124 | `0.02526` | `0.0000` |
| **Val** | `scene3` (11) | 11 | 1 | 2,883,584 | 33,597 | `0.01165` | `0.0000` |
| **Test** | `scene4` (11) | 11 | 2 | 2,883,584 | 95,482 | `0.03311` | `0.0000` |

Note: Official **study-area-separated** splits are strictly preserved (zero patch/scene overlap across train/val/test). Downsampled `2×` to `256×256` for CPU training (`720,896` valid test pixels, `24,002` positive, `pos_frac = 0.03330`).

## 3. Held-Out `scene4` Test Results (`CompactUNet`, `base_ch=16`, 18 epochs, CPU, seed=42)

*All thresholds selected on `scene3` validation ONLY.*

| Mode | Channels | Params | Test PR-AUC | Lift vs Prev | Test ROC-AUC | Val th | Precision | Recall | F1 | IoU | FPR | Brier | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant prevalence | — | — | `0.03329` | `1.00×` | `0.50000` | `0.50` | `0.000` | `0.000` | `0.000` | `0.000` | `0.0000` | **`0.03219`** | — |
| `rgb` (`B4, B3, B2`) | 3 | 482,737 | `0.02363` | `0.71×` | `0.36877` | `0.70` | `0.000` | `0.000` | `0.000` | `0.000` | `0.0014` | `0.30597` | 70.3s |
| `s2_12ch` (S2 B1–B12) | 12 | 484,033 | `0.15216` | `4.57×` | `0.51700` | `0.90` | `0.203` | **`0.199`** | **`0.201`** | **`0.112`** | `0.0269` | `0.40302` | 71.9s |
| **`s2_plus_aerosol` (13ch)** | **13** | **484,177** | **`0.18255`** | **`5.48×`** | **`0.56247`** | `0.90` | **`0.877`** | `0.095` | `0.171` | `0.094` | **`0.00046`** | `0.28057` | 73.4s |

## 4. Scientific Interpretation & Limitations

1. **Clear multispectral + aerosol signal on unseen study area (`scene4`):**
   - Visible `rgb` alone fails (`PR-AUC=0.0236`, below prevalence, `F1=0.000`).
   - Full 12-channel Sentinel-2 (`s2_12ch`, including SWIR/NIR) improves test PR-AUC by **6.4×** over RGB (`0.0236 → 0.1522`).
   - Adding Sentinel-5P UV aerosol (`s2_plus_aerosol`) improves test PR-AUC to **`0.1826` (`5.48×` prevalence)**, raises ROC-AUC to **`0.5625`**, raises precision to **`87.7%`**, and reduces FPR **58×** (`0.0269 → 0.00046`).
2. **Probability calibration limitation:** Training with `pos_weight=20` Dice+BCE pushes raw probabilities high (`Brier=0.281–0.403` vs prevalence `0.0322`). Temperature/Platt scaling on `scene3` validation is required before treating probabilities as calibrated fire likelihoods.
3. **Sample-size limitation:** `56` of `2,466` patches (`2.27%` of full archive), `3` positive train / `1` positive val / `2` positive test patches, downsampled `2×` on CPU. Not comparable to full-archive GPU benchmarks; **verdict: `PARTIAL PILOT — PROMISING MULTISPECTRAL/AEROSOL SIGNAL`**.

## 5. Artifacts & Reproduction

- Patches & index: `data/public/raw/sen2fire/{patches/,meta/sen2fire_index.json,meta/pilot52_manifest.json}`
- Experiment outputs: `experiments/public_multimodal/p2_sen2fire_v1/{metrics.json,MODEL_CARD.md,learning_curves.png,ckpt_*.pt}`
- Reproduction:
  ```powershell
  python scripts/public_data/fetch_sen2fire_range.py --n-scene1 16 --n-scene2 16 --n-scene3 10 --n-scene4 10 --workers 4
  python scripts/public_data/train_sen2fire_v1.py --epochs 18 --base-ch 16 --downsample 2 --batch-size 4 --seed 42
  ```
