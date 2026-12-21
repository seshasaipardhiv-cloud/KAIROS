# Model Card — P1 EO4Wildfires v1 (`P1_eo4wildfires_v1`)

- **Task**: Multimodal burned-area segmentation (Sentinel-1 SAR + Sentinel-2 optical + NASA POWER weather -> EFFIS `burned_mask`). **NOT** active-fire detection or fire-spread forecasting.
- **Data**: Real event-disjoint `.nc` cubes streamed from the official `eo4wildfires.tar.gz` (`CC BY-SA 4.0`) prefix via `zlib` + `tar` + `h5py` and verified against `files_{train,val,test}.csv.gz`. Counts: `{'train': 15, 'val': 3, 'test': 2}`.
- **Baseline (constant prevalence on test)**: pos_frac=`0.53442`, Brier=`0.24882`.

| Modality | Ch | Params | Test F1 (val th) | Test IoU | Test PR-AUC | Test ROC-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s2_only` | 6 | 117,793 | 0.69658 | 0.53442 | 0.54755 | 0.47684 | 0.29248 |
| `s1_only` | 6 | 117,793 | 0.70832 | 0.54838 | 0.67925 | 0.70285 | 0.227 |
| `s1_s2` | 12 | 118,657 | 0.50429 | 0.33716 | 0.53677 | 0.56953 | 0.26238 |
| `s1_s2_weather` | 21 | 119,953 | 0.31164 | 0.18458 | 0.43444 | 0.28705 | 0.48578 |

- **Limitations**: Bounded streamed prefix pilot (`20` events out of `31,730` in full 25.47 GB archive); resized to `64×64` on CPU. Weather tensor averaged over 31 days for this compact baseline.
