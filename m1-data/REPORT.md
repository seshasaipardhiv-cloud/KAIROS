# m1-data Report

Status: **Complete (S1–S10 implemented and verified offline)**.

## Completed

- **S1 (`synthetic.py`, `tools/make_synthetic.py`, `terrain.py`)** — Deterministic `make_synthetic(seed, rows, cols, cell_m, ...)` generating contract-valid `Landscape.npz`, `landscape_meta.json`, `Weather.npz`, `weather_meta.json`, and `Scenario.json` (ridges, patchy fuels, roads, water, diurnal weather, wind shift, ignitions). Defect injection flags: `-9999` sentinels, exact & keyed duplicates, unit errors (`km/h`, `F`/`K`, `RH 0-1`, `slope %`), `wind_from_deg`, time gaps (`<=1h`, `1-6h`, `>6h`), mixed CRS/resolution, and missing layers. Byte-identical across identical seeds.
- **S2 (`audit.py`, `tools/run_audit.py`)** — Scans heterogeneous raw directories and writes deterministic `inventory.csv` and SHA-256 `MANIFEST.json`. Verified to detect all 7 injected defect classes.
- **S3 (`loaders/`, `configs/schema_map.yaml`)** — Extension + magic-bytes loader registry for GeoTIFF (pure-Python/NumPy baseline TIFF with GeoTIFF CRS/scale/tiepoint/nodata tags), CSV, NetCDF-3 classic (`scipy.io.netcdf_file`, plus optional NetCDF-4/HDF5), JSON, and NPY/NPZ. Fuzzy + regex schema matcher halts with `SchemaMatchError` below confidence threshold.
- **S4 (`cleaning.py`)** — Sentinels→NaN, exact duplicate drop, keyed conflicting duplicate resolution (plausible range else median, logged), unit inference/conversion, physical clipping (`RH 0-100`, `wind 0-50 m/s`, `slope 0-85 deg`), single `wind_from -> wind_to` conversion (`from north` -> `180°`), circular `(u, v)` direction interpolation, precipitation spreading (never interpolated), gap rules (`<=1h` linear, `1-6h` diurnal, `>6h` `imputed_long`), area-weighted continuous regridding, fractional land-cover composition, circular aspect statistics, and Horn 3×3 slope/aspect recomputation post-regrid.
- **S5 (`provenance.py`)** — DuckDB 2.0.1 database with `layers`, `lineage`, and `cell_lineage` tables (with `CHECK` constraint on provenance tags) plus SQL views `v_cell_lineage` and `v_layer_summary` answering "where did this cell's value come from".
- **S6 (`trust.py`, `report.py`, `docs/TRUST_FORMULA.md`, `tools/run_pipeline.py`)** — Per-cell cross-estimate disagreement trust map in `[0, 1]`, offline self-contained `report.json` + `report.html` (inline CSS/SVG, zero external URLs/CDN), `dataset_traceability.csv`, and end-to-end S1–S6 pipeline CLI. Tagged **`m1-v0.1`**.
- **S7 (`obs/operators.py`, `configs/sensors.yaml`)** — Observation operators for geostationary (~2 km / 15 min), VIIRS-like (~375 m / 6 h), and perimeter products (12 h). Area-conserving aggregation (divisible and non-divisible grids), acquisition quantization + latency, counter-based deterministic noise/cloud masks, threshold, strict rule that masked cells are `NaN` (never no-fire).
- **S8 (`events/loaders.py`, `events/scoring.py`, `tools/run_track_a.py`, `configs/events.yaml`)** — PyroStack, GOFER, Global Fire Atlas, and VIIRS loaders recording `event_id`, `license`, `native_res_m`, and `tag` (offline synthetic stand-ins explicitly marked `tag=simulated`). Track A observation-space scorer applying S7 operator, excluding masked cells, asserting against upsampled labels, reporting PR-AUC, IoU, Dice, Brier, ECE + bins, with event-disjoint and forward-in-time splits. Tagged **`m1-v0.2`**.
- **S9 (`predict/features.py`, `predict/splits.py`, `predict/models.py`)** — 21 leakage-free features (slope, aspect sin/cos, TPI, wind-slope alignment, wind speed, VPD, dryness, fuel load, canopy, distances to road/water/assets, `3x3` and `7x7` context; zero raw coordinates, strict `weather_step <= cutoff_step` assertion). Spatial-block (configurable, e.g. `16x16`), whole-event, and forward-chaining CV splits. Logistic baseline + `HistGradientBoostingClassifier` with strictly in-fold imputers/scalers on identical folds, plus uncalibrated physics-informed fallback hazard index.
- **S10 (`predict/calibration.py`, `tools/run_predict.py`, `tools/check_model_cards.py`)** — In-fold isotonic/Platt calibration, event-disjoint split-conformal risk control reporting both `miss_rate` and `flagged_area_fraction`, script-generated model cards (`docs/model_cards/`), grep-check forbidding `guarantee*` claims, and `ArrivalFields.npz`-compatible risk maps (`RiskArrivalFields.npz` + `risk_meta.json`). Tagged **`m1-v1.0`**.
- **Fixtures & gates (`fixtures/build_fixtures.py`, `tools/verify_no_network.py`)** — Clean and defect-injected standalone fixtures, zero-network AST enforcement, strengthened conformance suite verifying all S1–S10 contracts offline.

## Measured Results (Synthetic Demo, `tag=simulated`)

From `docs/model_cards/` (4 independent synthetic events, whole-event CV, isotonic in-fold calibration, conformal `alpha=0.10` calibrated on 3 events and tested on held-out event 3):
- `logistic_baseline`: `pr_auc=0.867861`, `roc_auc=0.877293`, `brier=0.142821 -> 0.149876`, `ece=0.025929 -> 0.034783`, conformal `miss_rate=0.226459` with `flagged_area_fraction=0.481771`.
- `gradient_boosting`: `pr_auc=0.877041`, `roc_auc=0.8847`, `brier=0.1376 -> 0.138421`, `ece=0.021598 -> 0.011736`, conformal `miss_rate=0.176654` with `flagged_area_fraction=0.52939`.

## Known Gaps / Open Questions

- Real external wildfire datasets (PyroStack, GOFER, Global Fire Atlas, VIIRS) are not bundled offline; synthetic stand-ins explicitly tagged `tag=simulated` are shipped until real subsets & license reviews are staged (`QUESTIONS.md` Q7).
- `.github/workflows/ci.yml` does not yet install `m1-data/requirements.txt` (cannot be edited by M1; tracked in `QUESTIONS.md` Q6).
- `weather_meta.json`, `Scenario.json` sub-keys, `fuel_id` taxonomy, `Observation.json` array encoding, `ArrivalFields.npz` non-engine quantiles, and trust-map formula weights are documented with temporary standalone defaults in `QUESTIONS.md` (Q1–Q5, Q8).
- NetCDF-4/HDF5 writing requires `h5py` or `netCDF4` (not installed locally); NetCDF-3 classic (`CDF\x01`) is active via `scipy.io.netcdf_file`.
- Windows host has no `make` binary installed; Linux/CI `Makefile` targets mirror the exact PowerShell `python -m unittest` commands verified locally.
