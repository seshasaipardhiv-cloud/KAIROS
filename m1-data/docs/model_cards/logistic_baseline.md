# Model Card: WITNESS M1 logistic_baseline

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
| `brier_after_cal` | `0.149876` |
| `brier_before_cal` | `0.142821` |
| `ece_after_cal` | `0.034783` |
| `ece_before_cal` | `0.025929` |
| `n_events` | `4` |
| `n_samples` | `10752` |
| `pr_auc` | `0.867861` |
| `roc_auc` | `0.877293` |

## Split-Conformal Risk Control (Event-Disjoint)

| Metric | Value |
| --- | --- |
| Target `alpha` | `0.1` |
| Probability threshold | `0.423611` |
| Empirical miss rate | `0.226459` |
| Flagged area fraction | `0.481771` |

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

Trained and evaluated strictly on offline synthetic events (`tag=simulated`). Identical whole-event CV folds used for logistic baseline and gradient boosting comparison.
