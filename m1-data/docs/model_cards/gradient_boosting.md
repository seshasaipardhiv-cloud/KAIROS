# Model Card: WITNESS M1 gradient_boosting

- **Provenance tag:** `simulated`
- **Calibration method:** `isotonic` (fit in-fold)
- **Feature count:** 21 (no raw coordinates; no future weather inputs)
- **Offline runtime:** Yes (zero network, CDN, tile, or LLM calls)

## Intended Use & Scope

Produces relative wildfire susceptibility / burn-risk scores aligned to the configured
Landscape grid (`ArrivalFields.npz`-compatible `burn_prob`). Intended for evidence-scoped
decision-support evaluation and ablation studies alongside `m2-physics` and `m3-decision`.
Not intended for autonomous operational dispatch without domain review and real-event validation.

## Measured Metrics

| Metric | Value |
| --- | --- |
| `brier_after_cal` | `0.141127` |
| `brier_before_cal` | `0.138831` |
| `cutoff_step` | `12` |
| `ece_after_cal` | `0.023219` |
| `ece_before_cal` | `0.025953` |
| `n_dev_events` | `3` |
| `n_dev_samples` | `8064` |
| `n_test_events` | `1` |
| `n_test_samples` | `2688` |
| `pr_auc` | `0.875524` |
| `roc_auc` | `0.882652` |
| `weather_step` | `6` |

## Split-Conformal Risk Control (Event-Disjoint)

| Metric | Value |
| --- | --- |
| Target `alpha` | `0.1` |
| Probability threshold | `0.377049` |
| Empirical miss rate | `0.095238` |
| Flagged area fraction | `0.640997` |

Miss rate is reported strictly alongside flagged area fraction. Under distribution shift
between calibration and deployment events, empirical miss rates may exceed `alpha`.

## Features Used

`slope_rad`, `aspect_sin`, `aspect_cos`, `tpi`, `wind_slope_alignment`, `wind_speed_ms`, `vpd_kpa`, `dryness`, `fuel_load_kgm2`, `canopy_cover`, `dist_road_m`, `dist_water_m`, `dist_asset_m`, `fuel_load_ctx3`, `fuel_load_ctx7`, `slope_ctx3`, `slope_ctx7`, `canopy_ctx3`, `canopy_ctx7`, `dryness_ctx3`, `dryness_ctx7`

## Limitations & Assumptions

- `[ASSUMPTION]` Scores trained on synthetic fixtures carry `tag=simulated` and must never be presented as observed wildfire outcomes.
- Probabilities depend on sensor footprint, weather inputs, and local fuel taxonomy (`QUESTIONS.md` Q3).
- Arrival quantiles (`p20_min`, `p50_min`, `p80_min`) are set to `inf` when emitted by M1 static risk models (`QUESTIONS.md` Q5).
- Finite-sample conformal calibration assumes exchangeability and offers no absolute bound under regime shift.

## Notes

Trained and calibrated strictly on offline synthetic dev events (`tag=simulated`). Event `syn_ev_3` was strictly held out prior to model training, calibration, and split-conformal evaluation. Identical whole-event CV folds used for baseline vs GBDT.
