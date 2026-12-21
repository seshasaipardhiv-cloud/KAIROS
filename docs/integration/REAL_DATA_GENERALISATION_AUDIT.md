# KAIROS — Real-Data Generalisation Audit (Phase 5.2 Verification)

**Source Artifacts Verified:** [`real_events_catalog.csv`](../../experiments/phase5_2/metrics/real_events_catalog.csv), [`real_event_eval_per_event.csv`](../../experiments/phase5_2/metrics/real_event_eval_per_event.csv), [`real_event_validation.json`](../../experiments/phase5_2/metrics/real_event_validation.json).
**Strict Rule:** Zero tuning on external evaluation sets; all previous reported metrics preserved.

## 1. Data & Evaluation Integrity Checks (All Verified Directly from CSVs)

1. **Event uniqueness & disjoint splits:** Catalog has **`361`** rows / **`361`** unique `event_id`s. `PT-FireSprd v2.0` forward-time splits: `train=80`, `cal=10`, `eval=65`; **`train ∩ cal = 0`**, **`train ∩ eval = 0`**, **`cal ∩ eval = 0`**. Evaluation CSV has **`74`** rows / **`74`** unique `event_id`s.
2. **No future `P_1` bounding-box leakage:** Adaptive `32×32` grids are centered on `P_0`'s centroid with half-width `max(1600 m, 3.0 × sqrt(area_0))`; median `clipped_frac` is low (`0.007` on `pt_eval`, `0.011` on `pt_cal`, `0.044` on `pt_train`, `0.001` on `nwe`).
3. **CRS & native scale:** `PT-FireSprd v2.0` uses `EPSG:32629` (nested `GEOGCS` WKT bug fixed & regression-tested) and `NW Europe` uses `EPSG:4326`; neither is forced onto 100 m / 10 min fake trajectories.
4. **Interval-censored timing:** `PT L2` uses `(sdate, edate)` intervals (`p10/p50/p90 = 60/90/600 min`), `440` uncertain timestamps retained as `None`. `NWE` uses VIIRS `<TimeSpan>` (`100/600/1440 min`).
5. **Weather provenance:** Retrospective Open-Meteo ERA5 reanalysis is explicitly separated from archived operational forecasts (`T1 ERA5` and `T1 persisted t_0 wind` both reported).
6. **Event-level CIs:** All bootstrap 95% CIs resample unique wildfire events, never correlated pixels.

## 2. Root-Cause Diagnosis of Poor Coverage & Persistence Advantage

| Cohort | `n` | Med `Δt` | Med `a0 → a1` (ha) | Med Growth | Med Clip | `B0` IoU | `T1` IoU | `T2b` IoU | `cov90` | **`a1 < q05`** | **`a1 > q95`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pt_eval` (`2023–24`) | 24 | `2.12 h` | `23.2 → 191.8` | **`3.95×`** | `0.007` | `0.0465` | `0.2177` | `0.1997` | **`0.125`** | **`16/24` (67%)** | `1/24` (4%) |
| `pt_cal` (`2022`) | 10 | `4.33 h` | `71.2 → 361.5` | **`5.00×`** | `0.011` | `0.0387` | `0.2166` | `0.2004` | **`0.400`** | **`4/10` (40%)** | `1/10` (10%) |
| `pt_train` (`2015–21`) | 16 | `3.25 h` | `17.0 → 125.5` | **`4.67×`** | `0.044` | `0.0445` | `0.2251` | `0.2006` | **`0.250`** | **`8/16` (50%)** | `0/16` (0%) |
| `nwe` (`ext. test`) | 24 | **`13.10 h`** | `104.1 → 273.8` | **`1.86×`** | `0.001` | **`0.5004`** | `0.4550` | `0.2807` | `0.750` | `5/24` (21%) | `1/24` (4%) |

### Verified Scientific Findings (Model/Prior Limitation — NOT a Data-Contract Bug)
1. **One-sided area over-prediction explains `areaCov90 = 0.125`:** On `pt_eval`, **`16/24` (`67%`)** of true `P_1` areas fall *strictly below* `Ens24`'s `5th` percentile (`q05`) and only `1/24` exceeds `q95`. Across all `PT` cohorts combined, **`28/50` (`56%`)** lie below `q05` vs `2/50` (`4%`) above `q95`. Root cause: generic biome fuel/moisture priors (`154.3%` median ROS error vs L2 `ros_p`), zero slope/DEM, zero fuel-breaks/suppression, and `51.0°` ERA5 heading mismatch.
2. **Observation cadence & growth ratio explain `NWE B0 = 0.5004`:** Over `13.10 h` median intervals (`6.2×` longer than PT's `2.12 h`), NWE fires grew only **`1.86×`** median vs PT's **`3.95×–5.00×`**. Persistence therefore captures a far larger share of `P_1` while uncalibrated spread models overshoot.
3. **Zero-shot ConvLSTM cadence mismatch:** Trained purely on `10 min` synthetic M2 frames, `T3` overshoots multi-hour real polygons (`+291%` to `+432%`), dragging `T4 Hybrid` below physics.
4. **Negative results retained honestly:** Cross-region Ridge transfer fails both ways (`PT → NWE R² = -3.4769`, `NWE → PT R² = -1.8688`); zero evidence of transfer to Western Ghats or non-European biomes.
