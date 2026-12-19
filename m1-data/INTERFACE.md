# m1-data Interface

Module: `m1-data` (Python package `witness_data` under `src/witness_data`).
Contract obeyed: `contracts/CONTRACT_v0.1.md` (FROZEN v0.1).

## Inputs Consumed

1. **Grid & pipeline configuration (YAML)** — e.g. `configs/default_grid.yaml`:
   - `grid.rows`, `grid.cols`, `grid.cell_m`, `grid.dt_min` (never hardcoded in code)
   - `grid.crs` (e.g. `EPSG:32610`), `grid.origin_x`, `grid.origin_y`
   - `seed` (`uint64`)
2. **Raw heterogeneous datasets (optional offline inputs)** — GeoTIFF (`.tif`/`.tiff`), CSV (`.csv`), NetCDF-3/4 (`.nc`), JSON (`.json`), NPY/NPZ (`.npy`/`.npz`). Dispatched by extension + magic bytes.
3. **Schema mapping (`configs/schema_map.yaml`)** — canonical names mapped to candidate column/band regexes, unit rules, and fuzzy match confidence threshold (default halt below threshold).
4. **Sensor configurations (`configs/sensors.yaml`)** — geostationary, VIIRS-like, and perimeter products for observation operators (`obs/`).
5. **Real-event catalogs / offline stand-ins (`configs/events.yaml`)** — PyroStack, GOFER, Global Fire Atlas, VIIRS metadata schemas (offline synthetic stand-ins tagged `tag=simulated`).

No inputs are required from `m2-physics`, `m3-decision`, or `m4-platform`.

## Outputs Produced

1. **Contract-conformant `Landscape.npz`** — all `(rows, cols)`, C-contiguous:
   `elevation_m (f32)`, `slope_rad (f32)`, `aspect_rad (f32)`, `fuel_id (i16)`, `fuel_load_kgm2 (f32)`, `canopy_cover (f32)`, `m_dead (f32)`, `road_mask (u8)`, `water_mask (u8)`, `valid_mask (u8)`, `asset_value (f32)`, `trust (f32)`.
2. **`landscape_meta.json`** — per-layer `{source, native_res_m, timestamp, quality, tag}` where `tag` is one of `observed | derived | forecast | simulated`.
3. **Contract-conformant `Weather.npz`** — `T` entries, one per `dt_min`:
   `t_min (f64)`, `wind_speed_ms (f32)`, `wind_to_deg (f32)`, `temp_c (f32)`, `rh_pct (f32)`, `precip_mm (f32)`.
   Companion `weather_meta.json` carries per-layer provenance tags (see `QUESTIONS.md`).
4. **Contract-conformant `Scenario.json`** — `id`, `seed`, `config.{grid, fire, spotting, noise, objective}`, `ignitions`, `landscape_path`, `weather_path`, `units`.
5. **Audit & provenance**: `inventory.csv`, `MANIFEST.json` (SHA-256), DuckDB provenance database (`provenance.duckdb`) with `layers`, `lineage`, `cell_lineage` tables and SQL views (`v_cell_lineage`, `v_layer_summary`).
6. **Trust & quality reporting**: `report.json`, `report.html` (100% offline, inline CSS/SVG, no CDN), `dataset_traceability.csv`.
7. **Observation operator (`obs/`)**: `observe(fine_active_mask, t_min, sensor_cfg) -> Observation` matching `CONTRACT_v0.1.md` §9 (`Observation.json` / dataclass).
8. **Track A scoring (`events/`)**: PR-AUC, IoU/Dice, Brier score, ECE calibration with event-disjoint and forward-in-time splits; rejects upsampled labels.
9. **Predictive risk layers (`predict/`)**: `ArrivalFields`-compatible `.npz` (`p20_min`, `p50_min`, `p80_min`, `burn_prob`, all `(rows, cols)` `f32`) plus `risk_meta.json` and generated model cards under `docs/model_cards/`.

## How to Run (Offline)

From `m1-data/`:

```bash
# Install dependencies (build-time only; runtime is 100% offline)
pip install -r requirements.txt

# Unit & conformance tests
make test
make conformance

# Windows PowerShell (without make)
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest discover -s tests -p "test_conformance.py" -v
```

CLI tools (run with `PYTHONPATH=src`):
- `python tools/make_synthetic.py --config configs/default_grid.yaml --out work/syn`
- `python tools/run_audit.py --input work/syn --out work/audit`
- `python tools/run_pipeline.py --config configs/default_grid.yaml --raw work/syn --out work/processed`
- `python tools/run_track_a.py --out work/track_a`
- `python tools/run_predict.py --config configs/default_grid.yaml --out work/predict --cards docs/model_cards`
- `python tools/check_model_cards.py`
- `python tools/verify_no_network.py`
