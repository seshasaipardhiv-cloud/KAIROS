# P1 — EO4Wildfires Multimodal Burned-Area Segmentation Pilot (`P1_eo4wildfires_v1`)

> **Label Type:** EFFIS final `burned_mask` (post-fire static burn scar). This is **NOT** active-fire detection and does **NOT** validate dynamic fire-spread forecasting.

## 1. Selective Acquisition Audit

- **Source:** `https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires` (`CC BY-SA 4.0`, Sykas et al., 2024, *Fire* 7(11):374).
- **Archive constraint:** HuggingFace hosts a **single sequential `eo4wildfires.tar.gz` (`25.47 GB`)** plus split CSV manifests (`files_{train,val,test}.csv.gz`). No parquet conversion or per-event URLs exist (`refs/convert/parquet` returns error). At measured host throughput (`~31–40 KB/s`), downloading the full 25.47 GB archive would require **~180–230 hours**.
- **Solution (`scripts/public_data/stream_eo4wildfires_prefix.py`):** Streamed only the first **`12.58 MB`** of `eo4wildfires.tar.gz` through `zlib.decompressobj` + incremental tar header parsing, writing **20 complete, intact NetCDF4/HDF5 (`.nc`) event cubes** directly into their official disjoint splits verified against `files_{train,val,test}.csv.gz`:
  - `train`: `15` events
  - `val`: `3` events
  - `test`: `2` events (`19269.nc` `125×83`, `200016.nc` `33×34`)
  - `unknown`: `0` (all 20 verified against official manifests; `20/20` contain positive burned pixels).
- **Reader:** Opened natively with `h5py` (no `netCDF4` or `xarray` dependency required).

## 2. Critical Label-Semantics Fix Caught During Audit

Inspecting the raw `.nc` arrays revealed that **EO4Wildfires stores `burned_mask` as `1.0 = burned` and `NaN = unburned background`**, matching lines 163–165 of official `eo4wildfires.py`:
```python
burned_mask = _data['burned_mask'].to_numpy()
burned_mask[np.isnan(burned_mask)] = 0
```
An initial run that masked out non-finite `burned_mask` pixels dropped all unburned background pixels and produced a bogus `F1=1.0000`. That bug was caught immediately, fixed to follow official `eo4wildfires.py` semantics (valid pixels defined by finite `S2A`, `NaN` in `burned_mask` mapped to `0.0`), and all 4 modality runs were re-trained cleanly.

Note also: 2 of the 20 cubes (`16453.nc` in train, `193135.nc` in val) have missing Sentinel-1 SAR passes (`s1_fin=0.00`), while Sentinel-2 (`S2A`) is `100%` finite across all 20 cubes.

## 3. Held-Out Test Results (`train=15, val=3, test=2`, `64×64` CPU U-Net, 25 epochs)

| Modality | Channels | Params | Test F1 (val th) | Test IoU | Test Precision | Test Recall | Test PR-AUC | Test ROC-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_only` (Sentinel-2A) | 6 | 117,793 | `0.6966` | `0.5344` | `0.5344` | `1.0000` | `0.54755` | `0.47684` | `0.29248` |
| **`s1_only` (S1 GRD A+D)** | **6** | **117,793** | **`0.7083`** | **`0.5484`** | **`0.5737`** | `0.9254` | **`0.67925`** | **`0.70285`** | **`0.22700`** |
| `s1_s2` (S1 + S2) | 12 | 118,657 | `0.5043` | `0.3372` | `0.5441` | `0.4699` | `0.53677` | `0.56953` | `0.26238` |
| `s1_s2_weather` (S1+S2+NASA) | 21 | 119,953 | `0.3116` | `0.1846` | `0.2995` | `0.3247` | `0.43444` | `0.28705` | `0.48578` |

*(Audit correction: param counts and Brier scores synced directly to verified `experiments/public_multimodal/p1_eo4wildfires_v1/metrics.json` during Phase 4 evidence audit.)*

## 4. Honest Scientific Interpretation

1. **Verdict: `PARTIAL / TINY-PREFIX PILOT` (not full-archive benchmark).** Only `20` of `31,730` events (`0.06%`) were streamed due to the 25.47 GB sequential gzip archive and ~34 KB/s host bandwidth.
2. **Real negative ablation signal:** With only `n=15` training events, `s1_only` (`ROC-AUC=0.703`, `PR-AUC=0.679`) generalizes better than fused `s1_s2` (`0.570`) and `s1_s2_weather` (`0.287`), showing that adding extra input channels (especially 9 spatially-constant 31-day-mean weather channels) **overfits severely** at tiny sample size.
3. **Comparison with published paper:** Not comparable to the paper's full 31,730-event LinkNet/ResNet-34 benchmark (`0.86–0.87 F1`). Test set here has only `2` events.

## 5. Artifacts & Reproduction

- Events: `data/public/raw/eo4wildfires/events/{train,val,test}/*.nc` + `streamed_events_manifest.json`
- Results: `experiments/public_multimodal/p1_eo4wildfires_v1/{metrics.json,MODEL_CARD.md,learning_curves.png,ckpt_*.pt}`
- Reproduction:
  ```powershell
  python scripts/public_data/stream_eo4wildfires_prefix.py --max-mb 12 --max-seconds 480
  python scripts/public_data/train_eo4wildfires_v1.py --size 64 --epochs 25 --base-ch 16 --seed 42
  ```
