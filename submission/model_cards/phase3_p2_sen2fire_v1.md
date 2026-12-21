# Model Card — P2 Sen2Fire v1 (`P2_sen2fire_v1`)

- **Task**: Active-fire pixel segmentation on real Sentinel-2 + Sentinel-5P satellite patches (MODIS-derived active-fire labels). **NOT** burned-area mapping or spread forecasting.
- **Data**: Subset of Zenodo `10881058` (`CC BY 4.0`), selectively extracted via HTTP 206 Range + ZIP64 central directory with CRC32 verification. Official study-area splits preserved (`scene1+scene2` train, `scene3` val, `scene4` test).
- **Patches**: `{'scene1': 17, 'scene2': 17, 'scene3': 11, 'scene4': 11}` (train pos_px=225124, val pos_px=33597, test pos_px=95482).
- **Hardware**: `cpu` (256×256, `base_ch=16`, `18` epochs).

| Mode | Ch | Params | Test PR-AUC | Test ROC-AUC | Test F1 (val th) | Test IoU | Test Brier | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rgb` | 3 | 482,737 | 0.02363 | 0.36877 | 0.0 | 0.0 | 0.305966 | 70.34s |
| `s2_12ch` | 12 | 484,033 | 0.15216 | 0.517 | 0.20079 | 0.1116 | 0.403023 | 71.86s |
| `s2_plus_aerosol` | 13 | 484,177 | 0.18255 | 0.56247 | 0.17128 | 0.09366 | 0.280568 | 73.42s |

- **Constant prevalence baseline (test)**: PR-AUC=`0.03329`, Brier=`0.032186`, pos_frac=`0.033295`.
- **Limitations**: Bounded subset of the 2,466-patch archive due to ~16–33 KB/s Zenodo throughput; downsampled on CPU. Report honestly as a genuine real-satellite pilot, NOT a full-archive SOTA benchmark.
