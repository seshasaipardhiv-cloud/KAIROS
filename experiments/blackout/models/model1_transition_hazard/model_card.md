# Model Card — Model 1 Fire Transition Hazard

- Selected: `logistic_baseline` (`model_bundle.pkl`), trained on 12,000 deduplicated rows (`historical_transitions.csv`, 120 scenarios).
- Validation: 5-fold GroupKFold by `scenario_id` (excluded from features) — PR-AUC `0.57607`, ROC-AUC `0.83219`, Brier `0.11645`, ECE-10 `0.00713`.
- Inputs: `[fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m, moisture_is_missing]`.
