# Model Card — P6 v2 / N3 Fixed-Lead Multi-Station Weather Pilot (`P6_n3_weather_v2`)

- **Forecasts**: Open-Meteo **Previous Runs API** (`CC BY 4.0` — attribution required; NOT wholly public domain), true fixed lead times `day1` (~24h), `day2` (~48h), `day3` (~72h).
- **Observations**: NOAA ISD Global Hourly CSVs from AWS S3 (`US Government Public Domain`), `24` US wildfire-prone stations across `7` regions, `41,515` matched hourly pairs.
- **Months covered**: `[1, 7, 9, 10]`.

### Leave-One-Station-Out (LOSO, `day1 ~24h` lead)
| Var | Raw RMSE | BC RMSE | GP RMSE | LGB RMSE | GP Cov90 | GP Spread/Skill | Lag-1 Corr | Spatial Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `temp_c` | 2.2531 | 2.2683 | 2.236 | 2.4619 | 0.8761 | 0.9104 | 0.8149 | 0.0967 |
| `rh_pct` | 12.7658 | 11.6779 | 10.2705 | 10.7242 | 0.8707 | 0.8942 | 0.8344 | 0.0737 |
| `wind_speed_ms` | 1.8603 | 1.8654 | 1.8235 | 1.795 | 0.8992 | 0.9682 | 0.4296 | 0.0086 |

- **Honest distinction**: This uses **deterministic** fixed-lead forecasts from Open-Meteo Previous Runs API, NOT a 21-member GEFS ensemble.
