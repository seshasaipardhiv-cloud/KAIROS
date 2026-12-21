# KAIROS Paired Forecast–Observation Data Audit (`docs/rigor/paired_data_audit.md`)

> **Date:** 2026-12-20
> **Inspected repository root:** `kairos/rigor-gap-gates` (based on `origin/kairos/integration` @ `4ef4128`).

## Summary Verdict

- **Paired real forecast–observation data available:** **`NO`** (`0` real forecast/observation pairs, `0` real wildfire events)
- **Suitable for N3 learned forecast-error training:** **`NO`**
- **Variables that can currently be paired:** **None (real)**; synthetic-only weather/landscape pairs exist inside `m1-data/ml/corpus_factory.py` and `m1-data/src/witness_data/synthetic.py` (`tag="simulated"`).
- **Real vs simulated:** `100%` of data files in the repository are **`simulated`**. Zero observed, reanalysis, or operational NWP forecast raster/tabular files exist.

## Evidence Inspected

| Path / Directory | Status | Provenance Tag | Schema / Contents |
| --- | --- | --- | --- |
| `m1-data/data/` | **Does not exist** | — | No ingested real datasets present. |
| `m1-data/ml/real/` | **Does not exist** | — | Real-event namespace is empty. |
| `m1-data/configs/events.yaml` | Placeholder metadata only | `simulated` stand-ins | Lists 4 catalog names (`pyrostack`, `gofer`, `global_fire_atlas`, `viirs`) with `expected_license: "CHECK_LOCAL_LICENSE [VERIFY]"` and **no local files, init/valid times, or event records**. |
| `m1-data/configs/sensors.yaml` | Assumptions only | `simulated` | 3 synthetic sensor configs (`geostationary_2km`, `viirs_375m`, `perimeter_daily`) marked `[ASSUMPTION]` / `[VERIFY]`. |
| `m1-data/fixtures/{clean,defects}/fixture_config.json` | Synthetic generator configs | `simulated` | No real weather or perimeter records. |
| `m2-physics/fixtures/{calm-circle,north-wind,barrier-spotting}/` | Synthetic unit-test fixtures | `simulated` | Toy `Landscape.npz`, `Weather.npz`, `Scenario.json` (`3` synthetic scenarios). |
| Repo-wide search for `*.nc`, `*.tif`, `*.tiff`, `*.parquet`, `*.feather`, `*.gpkg`, `*.shp`, `*.geojson` | **`0` files found** | — | No real geospatial, satellite, perimeter, or NWP forecast files exist. |

## Required N3 Field Checklist

| Required Field for Paired Forecast–Observation Data | Present (Real)? |
| --- | :---: |
| Forecast initialization time (`init_time`) | **NO** |
| Forecast valid time (`valid_time`) | **NO** |
| Forecast wind and moisture values | **NO** |
| Corresponding observed or reference values | **NO** |
| Spatial coordinates or grid mapping (CRS) | **NO** |
| Real variable units & missing-value flags | **NO** |
| Real event identifiers and temporal overlap | **NO** |
| Operational data provenance & quality metadata | **NO** |

## Consequences for Gap Gates

- **N1 (Real-event residual predictability):** Cannot be tested on real wildfire events today; **synthetic-only** residual structure can be measured for diagnostic testing, but must NEVER be labelled real-event validation.
- **N3 (Learned forecast-error generator):** **MUST NOT BE TRAINED.** Any Gaussian-process correlated-error fallback evaluated on synthetic data must be explicitly labelled **`ASSUMED`**, not empirically learned.
- **N4 (Latent suppression deconfounding):** **`Dinesh.md` does not exist** anywhere in this repository. No real suppression records or real fire perimeters exist; only synthetic `road_mask`, `asset_value`, and `t_min` exist.
