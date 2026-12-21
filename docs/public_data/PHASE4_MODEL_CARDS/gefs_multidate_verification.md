# Verification Card — NOAA GEFS v12 Multi-Date 5-Member Ensemble (Phase 4)

- **Source:** `https://noaa-gefs-pds.s3.amazonaws.com/` (US Government Public Domain), decoded with `eccodes 2.50.1` in `.venv-kairos-train/`.
- **Scope:** `361` verified station-date-lead cases across dates `['20240115', '20240715', '20241015']`, leads `[6, 24]h`, members `['gec00', 'gep01', 'gep02', 'gep03', 'gep04']`, vs 24 US NOAA ISD stations.
- **Results (`f006` / `f024`):**
  - `2t`: RMSE `3.1735` / `2.9063 °C`, spread/skill **`0.1279` / `0.272`**, CRPS `2.2448` / `2.0624`
  - `2r`: RMSE `12.621` / `14.9623%`, spread/skill **`0.1917` / `0.1743`**, CRPS `8.5965` / `9.644`
  - `wind_ms`: RMSE `1.8201` / `1.9114 m/s`, spread/skill **`0.2038` / `0.3494`**, CRPS `1.1669` / `1.2449`
- **Finding:** Classic U-shaped underdispersion (`spread/skill = 0.13–0.35`) at 0.5° vs point stations. NOT a full 31-member 365-day operational archive.
