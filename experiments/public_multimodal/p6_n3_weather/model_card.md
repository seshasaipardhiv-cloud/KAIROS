# Model Card: P6 / N3 Weather Forecast-Error Pilot (`p6_n3_gfs_isd_weather_pilot`)

- **Dataset:** Real NOAA ISD Global Hourly station observations (`noaa-global-hourly-pds.s3.amazonaws.com`, `provenance=observed`, Public Domain) paired within `±30 min` to real Open-Meteo archived deterministic GFS operational forecasts (`models=gfs_seamless`, `provenance=forecast`).
- **Paired rows:** `2,876` hourly pairs across `4` US wildfire-region stations (`Redding CA`, `Boise ID`, `Flagstaff AZ`, `Missoula MT`), `2024-01-01` to `2024-02-14` (`1.1–2.4 km` match distance).
- **Split strategy:** Strict forward-in-time (`train < 2024-01-25`, `tune 2024-01-25..02-02`, `test >= 2024-02-03`; note only Redding covers the full `2024-02-03..14` test slice due to `700 KB` byte-range caps on the other 3 stations).
- **Measured held-out test metrics (`n_test = 276`, Redding):**
  - `temp_c`: Raw GFS RMSE `1.440 °C` (bias `+1.007 °C`) → Bias-corrected `1.030 °C` → LightGBM residual `0.914 °C` (`-36.5%` vs raw, `-11.3%` vs BC). Lag-1 error autocorr = `0.698`.
  - `rh_pct`: Raw GFS RMSE `9.209%` (bias `-6.769%`) → Bias-corrected `6.507%` → LightGBM residual `6.274%` (`-31.9%` vs raw, `-3.6%` vs BC). Lag-1 error autocorr = `0.785`.
  - `wind_speed_ms`: Raw GFS RMSE `1.355 m/s` → Bias-corrected `1.355 m/s` → LightGBM residual `1.343 m/s` (`-0.9%` vs raw). Lag-1 error autocorr = `0.471`.
- **PPC 90% coverage:** Narrow uniform i.i.d. `0.554 / 0.678 / 0.656` vs train-calibrated Gaussian residual `0.917 / 0.982 / 0.909`.
- **Limitations (HONEST):**
  - Winter period (Jan–Feb 2024), NOT peak wildfire season.
  - Test slice contains **`1` station** (`redding`); multi-station cross-correlation cannot yet be measured on test (`null`).
  - Does **not** include raw 21-member GEFS ensemble spread or forecast lead-time stratification (2 raw GEFS GRIB2 byte-range slices are downloaded, but `cfgrib`/`eccodes` is unavailable locally).
  - **N3 gap-gate update:** Moves from `BLOCKED (0 real pairs)` to **`INCONCLUSIVE / PARTIAL PILOT`** — genuine paired forecast–observation data now exist and confirm strong temporal error autocorrelation (`0.47–0.78`) and clear bias in GFS `temp_c`/`rh_pct`, but multi-station peak-season GEFS ensemble lead-stratified data are still required before promoting a learned N3 generator into KAIROS.
