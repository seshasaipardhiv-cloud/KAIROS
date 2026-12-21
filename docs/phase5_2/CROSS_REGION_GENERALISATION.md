# KAIROS Phase 5.2 — Cross-Region Generalisation (Mediterranean ↔ Temperate)

**Evidence Class:** **`REAL RECONSTRUCTED PROGRESSION`** (`PT-FireSprd v2.0`) ↔ **`REAL SATELLITE-DERIVED OBSERVATION`** (`NW Europe VIIRS`), paired with retrospective Open-Meteo ERA5 weather.
**Target:** Next-step log area-growth ratio `log(area_1_ha / area_0_ha)` using **only** compatible, non-leaking covariates available at `t_0` (+ interval `dt_h`): `log1p(area_0_ha)`, `log1p(dt_h)`, `ws_0`, `rh_0`, `temp_0`, `precip_0`, `sin_doy`, `cos_doy` (Ridge, `alpha = 5.0`, standardized strictly on train!).

---

## 1. Transfer Experiment Results (Event-Disjoint!)

| Direction | `n_train` | `n_test` | Median Baseline MAE | Ridge MAE | Ridge $R^2$ | Beats Baseline? |
|---|---:|---:|---:|---:|---:|---|
| **PT internal forward-time** (`2015–2022 → 2023–2024`) | `26` | `24` | `1.1896` | **`1.0231`** | **`+0.3668`** | **YES** |
| **PT → NW Europe** *(Mediterranean → Temperate)* | `50` | `24` | **`0.9199`** | `1.7170` | **`-3.4769`** | **NO (negative transfer!)** |
| **NW Europe → PT eval** *(Temperate → Mediterranean)* | `24` | `24` | **`1.3921`** | `2.3949` | **`-1.8688`** | **NO (negative transfer!)** |

---

## 2. Why Cross-Region Transfer Fails Catastrophically

| Regime Dimension | Portugal (`PT-FireSprd v2.0`) | NW Europe (`Zenodo 7019770`) |
|---|---|---|
| **Geographic latitude / climate** | `37.16–42.04°N` (dry-summer Mediterranean) | `49.19–58.57°N` (cool maritime temperate / peat) |
| **Spatial separation** | `~800 km` south (`7.15°` latitude gap) | `~800 km` north |
| **Observation methodology** | Multi-source **reconstructed** (`rep`/`sat`/`airb`/`fops`) | **Observed** VIIRS 375 m overpass cumulative KML |
| **Median interval `Δt`** | `2.12–4.33 h` | `13.1 h` (`6×` longer!) |
| **Median initial area `a0` → `a1`** | `23.2 → 191.7 ha` (**`4.08×` growth**) | `104.1 → 273.8 ha` (**`1.86×` growth**) |
| **Fuels & land cover** | Eucalyptus, pine, dry Mediterranean shrub | Moorland, heather, peat, agricultural grass |

---

## 3. Explicit Non-Transferability Statement (Including Western Ghats)

- **Positive within-Portugal signal (`R² = +0.367`) does NOT transfer to Northwestern Europe (`R² = -3.48`), nor vice versa (`R² = -1.87`).**
- **Neither European dataset supports ANY claim about Western Ghats (India) wildfire conditions** — which involve distinct tropical monsoon/deciduous-bamboo fuels, steep Western Ghats orographic wind regimes, agricultural burning mosaics, and local fire-management dynamics.
- Aggressively normalizing away biome, climate, and observation-cadence differences would mask genuine domain shift and is explicitly rejected.
