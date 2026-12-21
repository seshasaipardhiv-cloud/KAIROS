# P6 v2 / N3 — Fixed-Lead Multi-Station Weather Error Evaluation (`P6_n3_weather_v2`)

> **License / Attribution Notice (Corrected from `P6_v1`):**
> This paired dataset is **NOT** wholly public domain.
> - **Observations (`provenance='observed'`):** NOAA ISD Global Hourly CSVs via AWS S3 (`US Government Public Domain`, NOAA NCEI).
> - **Forecasts (`provenance='forecast'`):** Open-Meteo **Previous Runs API** (**`CC BY 4.0`** — attribution **REQUIRED**).
> - **Ensemble verification (`data/public/raw/noaa_gefs/`):** NOAA GEFS v12 GRIB2 via AWS S3 (`US Government Public Domain`, decoded with `eccodes 2.50.1`).

`P6_v1` (`experiments/public_multimodal/p6_n3_weather/`, 4 winter-only stations, stitched `gfs_seamless` initial hours, 2,876 rows) is preserved unchanged.

## 1. Upgrades Over `P6_v1`

1. **True fixed lead times:** Switched to **Open-Meteo Previous Runs API** (`previous_day1 ~24h`, `previous_day2 ~48h`, `previous_day3 ~72h`) instead of stitched initial forecast hours.
2. **Geographic & seasonal expansion:** **`24` US wildfire-prone NOAA ISD stations** across **7 regions** (`Pacific`, `Mountain_West`, `Southwest`, `Plains_SC`, `Southeast`, `Midwest_NE`, `Alaska`), **`41,515` matched hourly pairs** across months **`[1, 7, 9, 10]`** (winter + peak July summer + Sep/Oct fall fire season).
3. **Model & uncertainty upgrades:** Added **`GaussianProcessRegressor` (`RBF + WhiteKernel`)** residual model with predictive mean + std, **24-fold Leave-One-Station-Out (LOSO)** spatial generalization, **PIT/KS tests**, **spread–skill ratios**, **station-bootstrap 95% CIs**, and **temporal + spatial error correlation matrices**.
4. **Real GEFS v12 GRIB2 decoding:** Installed `eccodes-2.50.1` + `cfgrib-0.9.15.1` inside the isolated `.venv-kairos-train/` (system Python untouched) and decoded a real **5-member** GEFS v12 ensemble subset (`gec00`, `gep01`–`gep04`; `gep05` skipped due to empty `.idx`) for `2024-01-15T00Z f006`.

## 2. Fixed-Lead Error Degradation (`24` Stations, `n ≈ 31,000` valid pairs/lead)

| Variable | `day1 (~24h)` RMSE (bias) | `day2 (~48h)` RMSE (bias) | `day3 (~72h)` RMSE (bias) | Growth `d1 → d3` |
|---|---:|---:|---:|---:|
| `temp_c` (°C) | `2.2531` (`+0.081`) | `2.7496` (`+0.598`) | `2.8649` (`+0.615`) | `+27.2%` |
| `rh_pct` (%) | `12.7658` (`-5.385`) | `13.7541` (`-6.469`) | `14.3613` (`-6.309`) | `+12.5%` |
| `wind_speed_ms` (m/s) | `1.8603` (`-0.082`) | `2.0059` (`-0.029`) | `2.0499` (`-0.018`) | `+10.2%` |

## 3. Leave-One-Station-Out (LOSO, `day1 ~24h`, 24 Unseen Stations)

| Variable | Model | RMSE (95% station CI) | MAE | Bias | Cov80 | Cov90 | Cov95 | Width90 | Spread/Skill | PIT KS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `temp_c` | Raw | `2.2531` `[2.042, 2.454]` | `1.710` | `+0.081` | `0.821` | `0.911` | `0.945` | `7.407` | `0.999` | `0.035` |
| `temp_c` | Bias-corr | `2.2683` | `1.725` | `-0.001` | `0.825` | `0.907` | `0.944` | `7.462` | `1.000` | `0.038` |
| **`temp_c`** | **GP residual** | **`2.2360`** `[2.013, 2.451]` | **`1.687`** | `-0.068` | **`0.790`** | `0.876` | `0.922` | `6.697` | `0.910` | `0.040` |
| `temp_c` | LGB residual | `2.4619` `[2.134, 2.755]` | `1.850` | `-0.077` | `0.634` | `0.740` | `0.806` | `5.010` | `0.619` | `0.100` |
| `rh_pct` | Raw | `12.7658` `[11.091, 14.217]` | `9.248` | `-5.385` | `0.804` | `0.877` | `0.918` | `38.076` | `0.907` | `0.228` |
| `rh_pct` | Bias-corr | `11.6779` | `8.494` | `+0.004` | `0.830` | `0.900` | `0.937` | `38.417` | `1.000` | `0.071` |
| **`rh_pct`** | **GP residual** | **`10.2705`** `[9.377, 11.184]` | **`7.698`** | `+0.843` | `0.784` | `0.871` | `0.918` | `30.212` | `0.894` | `0.072` |
| `rh_pct` | LGB residual | `10.7242` `[9.516, 11.790]` | `8.070` | `-0.503` | `0.652` | `0.749` | `0.814` | `22.845` | `0.648` | `0.095` |
| `wind_speed_ms` | Raw | `1.8603` `[1.725, 2.001]` | `1.412` | `-0.082` | `0.834` | `0.914` | `0.952` | `6.114` | `0.999` | `0.040` |
| `wind_speed_ms` | Bias-corr | `1.8654` | `1.416` | `-0.001` | `0.833` | `0.914` | `0.952` | `6.137` | `1.000` | `0.028` |
| `wind_speed_ms` | GP residual | `1.8235` `[1.706, 1.964]` | `1.399` | `-0.012` | **`0.804`** | **`0.899`** | **`0.946`** | `5.808` | **`0.968`** | **`0.016`** |
| **`wind_speed_ms`** | **LGB residual** | **`1.7950`** `[1.661, 1.935]` | **`1.374`** | `-0.135` | `0.757` | `0.864` | `0.919` | `5.038` | `0.853` | `0.039` |

## 4. Temporal Holdout (`Jan + Jul 2024` → `Sep + Oct 2024`, `n ≈ 14,000`)

- `temp_c` RMSE: raw `2.1972`, BC `2.2212`, GP `2.2033` (`cov90=0.923`), **LGB `1.9649`** (but overconfident `cov90=0.785` using in-sample residual std).
- `rh_pct` RMSE: raw `13.6715`, BC `12.3526`, GP `12.3996` (`cov90=0.909`), **LGB `9.6777`** (`cov90=0.761`).
- `wind_speed_ms` RMSE: raw `1.7088`, BC `1.7060`, GP `1.7055` (`cov90=0.956`), **LGB `1.6983`** (`cov90=0.872`).

*Key contrast:* On **seen stations forward in time**, LightGBM learns strong local station biases and wins on RMSE. On **unseen stations (LOSO)**, **GP generalizes better on `temp_c` and `rh_pct` (and stays calibrated across all three variables)** while LGB overfits `temp_c` (`2.462 > 2.253` raw) and severely undercovers because it uses in-sample residual std!

## 5. Error Correlation Structure (`day1 ~24h`)

| Variable | Mean Within-Station Lag-1 Autocorr | Mean Spatial Off-Diag Corr (`276` pairs) | Max Spatial Pair Corr |
|---|---:|---:|---:|
| `temp_c` | **`0.8149`** | `0.0967` | **`0.6181`** |
| `rh_pct` | **`0.8344`** | `0.0737` | **`0.6367`** |
| `wind_speed_ms` | **`0.4296`** | `0.0086` | `0.1752` |

Strong hourly autocorrelation (`0.43–0.83`) and regional spatial correlation (up to `0.64`) confirm that i.i.d. hourly residual sampling severely underestimates multi-hour trajectory uncertainty in fire-spread ensembles.

## 6. Real NOAA GEFS v12 5-Member GRIB2 Decode Verification

Decoded `gec00`, `gep01`–`gep04` (`gep05` skipped due to empty `.idx`) for `2024-01-15T00Z f006` with `eccodes 2.50.1` (`data/public/raw/noaa_gefs/ens_20240115_00z_f006/gefs_6mem_decoded_summary.json`):

| Station | `2t` mean ± std (°C) | `2r` mean ± std (%) | `wind_ms` mean ± std (m/s) |
|---|---:|---:|---:|
| Redding, CA | `5.179 ± 0.718` | `93.36 ± 0.643` | `2.027 ± 0.198` |
| Boise, ID | `-12.087 ± 0.329` | `88.56 ± 1.424` | `3.004 ± 0.229` |
| Flagstaff, AZ | `-2.049 ± 0.107` | `74.50 ± 0.969` | `3.090 ± 0.321` |
| Missoula, MT | `-24.163 ± 0.263` | `90.64 ± 1.156` | `1.077 ± 0.102` |

**Honest distinction:** The 41,515-pair LOSO/temporal evaluation uses **deterministic** Open-Meteo Previous Runs forecasts, NOT a multi-date 31-member GEFS ensemble. Multi-date GEFS ensemble skill-spread evaluation remains future work (now unblocked by verified `eccodes 2.50.1`).

## 7. Artifacts & Reproduction

- Data & manifests: `data/public/processed/weather_pairs/{prevruns_isd_paired_v2_2024.parquet,prevruns_isd_v2_manifest.json}`
- Results: `experiments/public_multimodal/p6_n3_weather_v2/{metrics.json,MODEL_CARD.md,p6_v2_diagnostics.png}`
- Reproduction:
  ```powershell
  python scripts/public_data/download_weather_v2.py --workers 3
  python scripts/public_data/train_weather_n3_v2.py
  .venv-kairos-train\Scripts\python.exe scripts/public_data/decode_gefs_ensemble.py
  ```
