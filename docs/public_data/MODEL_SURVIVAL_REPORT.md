# Public-Data Model Survival & Gap-Gate Update (`docs/public_data/MODEL_SURVIVAL_REPORT.md`)

> **Date:** 2026-12-20
> **Historical verdicts preserved untouched:** Original `FireMAE v1` (`DROPPED`), `FireMAE v2` (`KEPT`), `DataDefectModel` (`PARTIAL`), `RegimeEncoder` (`PARTIAL`), `FireNP` (`KEPT`), `DiffEikonal` (`VALIDATED`), `EikonalOperator` v1/v2 (`PARTIAL`), `PosteriorGenerator+SMC` (`KEPT`), M3 models `8–11`/distilled, and prior `docs/rigor/` gap-gate results are **all preserved unchanged**.

## New Public-Data Experimental Models (`experiments/public_multimodal/`)

| Model / Experiment | Dataset (Provenance) | Task | Held-Out Result vs Baseline | Status / Verdict |
| --- | --- | --- | --- | :---: |
| **`P5: LightGBM Regressor`** | `fpa_fod` (`observed`, `4,500` US records) | `log1p_fire_size_acres` | `MAE=1.345` vs const `1.663` (**`-19.1%`**), `R²=+0.218`, 3-seed `1.349 ± 0.005` | **KEPT (pilot baseline)** |
| **`P5: XGBoost Regressor`** | `fpa_fod` (`observed`) | `log1p_fire_size_acres` | `MAE=1.404` vs const `1.663`, `R²=+0.168` | **PARTIAL** (trails LightGBM) |
| **`P5: LightGBM / XGBoost Classifier`** | `fpa_fod` (`observed`, `4.47%` large) | `is_large_fire_300ac` | `PR-AUC=0.291 / 0.306` vs prev `0.045` (**`6.5–6.9×`**), `ROC-AUC=0.832 / 0.816` | **KEPT (pilot baseline)** |
| **`P6: GFS/ISD Residual Pilot (LightGBM)`** | `noaa_isd` + Open-Meteo `gfs_seamless` (`2,876` pairs) | Weather forecast error (`obs - fcst`) | `temp_c` RMSE `1.440→1.030→0.914`; `rh_pct` `9.209→6.507→6.274`; `wind_speed_ms` `1.355→1.355→1.343` (flat!) | **INCONCLUSIVE / PARTIAL PILOT** |

## Updated N1–N4 Gap-Gate Status

| Gate | Previous Status (`docs/rigor/`) | Updated Status | Reason |
| --- | :---: | :---: | --- |
| **N1** (Hybrid spread forecaster) | `BLOCKED` *(real)* | **`BLOCKED`** *(unchanged)* | No time-stamped fire-perimeter progression sequences acquired yet; `EO4Wildfires`/`Sen2Fire`/`FLOGA` are endpoint/active-fire masks, not arrival-time progression. |
| **N2** (Fast posterior sampler) | `KILL` | **`KILL`** *(unchanged)* | Prior benchmark (`warm P95 = 19.97 ms <= 40.0 ms` T0 CPU budget) remains valid. |
| **N3** (Forecast-error ensemble) | `BLOCKED` *(0 real pairs)* | **`INCONCLUSIVE / PARTIAL PILOT`** *(updated)* | **Now backed by `2,876` real paired hourly forecast–obs rows** across `4` US stations showing strong lag-1 temporal error autocorr (`0.47–0.78`) and severe uniform narrow undercoverage (`0.55–0.68`). Needs multi-station **peak wildfire season** + raw **GEFS ensemble spread** (`cfgrib`/`eccodes`) before promoting a learned N3 generator. |
| **N4** (Latent suppression deconfounding) | `BLOCKED` *(real)* | **`BLOCKED`** *(unchanged)* | Zero real suppression/response logs acquired; never invent suppression labels. |

## Integration Isolation

- Zero historical model checkpoints or production/simulation inference paths were altered.
- Physics-only fallback (`m2-physics/py/engine.py`) remains completely independent of public-data models.

---

## Phase 3 Update (Real Satellite Imagery + Unbiased Tabular + Fixed-Lead Multi-Station Weather)

Historical `P5_pilot_v1` (biased Jan–Feb sample, `DOY q90=61`) and `P6_v1` (`4` winter stations, stitched `gfs_seamless`) rows above are preserved unchanged.

| Experiment | Dataset (Provenance / License) | Held-Out Result vs Baseline | Updated Verdict |
| --- | --- | --- | :---: |
| **`P2_sen2fire_v1`** | 56 real `512×512×13` patches (`CC BY 4.0`, HTTP 206 Range + CRC32) | `s2_plus_aerosol` (13ch) PR-AUC=`0.1826` (`5.48×` prev), ROC=`0.562`, Prec=`0.877`, FPR=`0.00046` vs RGB `0.0236` (`F1=0`) | **`PARTIAL PILOT — PROMISING`** |
| **`P1_eo4wildfires_v1`** | 20 real streamed `.nc` events (`CC BY-SA 4.0`, `h5py`) | `s1_only` F1=`0.708`, IoU=`0.548`, PR-AUC=`0.679`, ROC=`0.703`; multimodal fusion overfits at `n=15` | **`PARTIAL — TINY PREFIX`** |
| **`P5_fpa_fod_v2`** | 33,600 unbiased records, 21 yrs (`1992–2024`), 52 states (PD) | Temporal LGB/XGB `log1p_R²=0.112/0.114`, `PR-AUC=0.052/0.056` (`4×` prev), `ROC=0.775/0.752`; geo holdout collapses XGB (`R²=-0.188`) | **`DIAGNOSTIC BASELINE`** |
| **`P6_n3_weather_v2`** | 24 stations, 41,515 fixed-lead pairs (`NOAA ISD` PD + `Open-Meteo` **`CC BY 4.0`**) | LOSO `day1`: `rh_pct` GP RMSE **`10.27`** vs raw `12.77` (`-19.5%`, non-overlapping CI); `wind` GP `cov90=0.899, KS=0.016`; lag-1 `0.43–0.83` | **`VALIDATED DETERMINISTIC PILOT`** |
| **`GEFS_v12_decoder`** | 5 real members (`gec00, gep01–04`, `2024-01-15T00Z f006`, PD) | Decoded cleanly via `eccodes 2.50.1` in `.venv-kairos-train/`; real spread verified | **`DECODE VERIFIED (1 DATE)`** |

- **N3 Gate Update:** Still **not** a full 31-member multi-date GEFS ensemble generator, but now backed by **`41,515` fixed-lead multi-season pairs across 24 US stations**, verified **`eccodes 2.50.1`** GRIB2 decoding, and strong LOSO GP calibration.
- See [PUBLIC_MULTIMODAL_TRAINING_REPORT.md](PUBLIC_MULTIMODAL_TRAINING_REPORT.md) for the consolidated Phase 3 report.
