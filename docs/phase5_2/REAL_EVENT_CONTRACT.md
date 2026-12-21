# KAIROS Phase 5.2 — Unified Real-Event Contract

**Module:** [`kairos_phase5_2/real_event_contract.py`](../../kairos_phase5_2/real_event_contract.py)
**Geometry / Projection I/O:** [`kairos_phase5_2/geo_io.py`](../../kairos_phase5_2/geo_io.py)
**Native-Scale Observation Operator:** [`kairos_phase5_2/scale_bridge.py`](../../kairos_phase5_2/scale_bridge.py)
**Compatibility:** Extends Phase 5 without altering `contracts/CONTRACT_v0.1.md`, `kairos_phase5/event_contract.py`, or `THE BLACKOUT` (`CAL01`/`BLIND01`/`BLIND02`).

---

## 1. Six-Class Evidence Provenance Typing

Every record carries an explicit `evidence_provenance` tag:

| Tag | Meaning in Phase 5.2 |
|---|---|
| `OBSERVED` | Satellite-overpass polygon footprints (e.g., NW Europe VIIRS KML polygons — footprint ≠ active flaming at exact instant) |
| `RECONSTRUCTED` | Multi-source reconstructed progression polygons (e.g., PT-FireSprd v2.0 L2 polygons) |
| `DERIVED` | Calculated physical descriptors (e.g., PT-FireSprd L2/L3 ROS, FGR, Byram fireline intensity; conformal intervals; Shapley φ) |
| `FORECAST` | Weather forecasts / retrospective ERA5 reanalysis (explicitly separated!) and model forward predictions |
| `SIMULATED` | Synthetic `m2-physics/py/engine.py` trajectories (Phase 5 corpus, OOF inverse-crime suite, `THE BLACKOUT`) |
| `INSTRUCTIONAL TEXT` | Unverified text-only CSVs — **explicitly rejected** by `validate_real_observation()` if placed into a real-event stream |

---

## 2. Required Fields (`RealProgressionObservation`)

| Field | Type / Format | Invariant |
|---|---|---|
| `event_id` | `str` | Unique event identifier preserved across every processing stage |
| `dataset_id` | `str` | e.g., `pt_firesprd_v2`, `nwe_fire_perimeters` |
| `geographic_region` | `str` | e.g., `Portugal_Mediterranean`, `Northwestern_Europe_Temperate` |
| `native_crs` | `str` | Detected from `.prj` / WKT with `PROJCS` checked before nested `GEOGCS` |
| `native_spatial_scale` | `str` | Preserved natively (never forced onto `100 m`!) |
| `observation_time` | ISO-8601 UTC \| `None` | Never fabricated when source says `na`/`uncertain` |
| `availability_time` | ISO-8601 UTC \| `None` | Must satisfy `availability_time >= observation_time` |
| `source_time_uncertainty` | `float` (min) \| `None` | Half-width of source interval when known |
| `geometry` | `RealPolygonGeometry` \| `None` | Multi-polygon `(outer, holes)` in native CRS + metric `area_m2` + WGS-84 centroid |
| `observation_type` | `str` | `ignition_zone` \| `progression_polygon` \| `final_perimeter` \| `behaviour_descriptor` |
| `quality_flag` | `str` | Ordinal source QC code (`qc_1..qc_5`) or `jump_flagged_gt15km` |
| `evidence_provenance` | 6-class enum | Enforced at validation time |
| `derivation_method` | `str` | Explicit source code/method |
| `confidence` | `float [0,1]` \| `None` | `None` unless source provides a calibrated numeric probability |
| `source_feature_id` | `str` | Original layer + index (unique within event) |

### Interval-Censored Timing (`IntervalCensoredTiming`)
- `last_known_unburned_utc`: populated **only** when source gives an explicit lower bound (`sdate` with `edate`, or KML `<TimeSpan><begin>` with `<end>`); otherwise `None`.
- `first_known_burned_utc`: first known burned/reconstructed observation time.
- Validation rejects `first_known_burned < last_known_unburned`, `availability_time < observation_time`, duplicate `(dataset_id, event_id)`, duplicate `source_feature_id`, missing polygon geometries, and any cross-split event overlap (`assert_event_disjoint_splits`).

---

## 3. Native-Scale Observation Operator (`scale_bridge.py`)

Instead of resampling external polygons into fake `100 m` binary rasters, `evaluate_grid_against_native_polygon()` maps any latent fine-grid probability field `P(r, c)` directly onto the native polygon `(outer, holes)` using `S × S` (`S=4`, `16` subpoints/cell) hole-aware quadrature:
- Area-weighted predicted probability inside polygon
- Soft & binary (`0.50`) IoU and Dice/F1
- Native metric area (`m²`), expected predicted area, relative area error, and rasterization quadrature error check (`< 0.05%` on analytical `400×400 m` square with `200×200 m` hole)
- Symmetric boundary distance (`mean`), Hausdorff `p95` and `max`, and centroid displacement error (`m`)
- `interval_censored_arrival_score()` computing `P(t_lo < T_arr <= t_hi)` directly on newly burned ring cells (zero midpoint fabrication!).
