# KAIROS Wildfire Intelligence & Decision-Support Application — Implementation Report

**Branch:** `kairos/phase6-scientific-recovery`
**Worktree:** `C:\Users\sesha\KAIROS-phase6`
**PR:** https://github.com/seshasaipardhiv-cloud/KAIROS/pull/10 (`OPEN`, **not merged**)
**Live Production:** Untouched (`54204e2` remains live on Render until human review/merge)

## 1. Architecture Overview

KAIROS has been transformed from a research-report webpage into a **dual-mode, map-centric wildfire intelligence & decision-support web application** powered by real repository data and real executable physics/planning code:

- **Frontend Shell (`m4-platform/dist/app.html`, `app.css`, `app.js`, `app_views.js`):** Zero-dependency 12-view hash-routed SPA sharing one central state store (`selectedEventId`, `lastForecast`, `scenBaseline`/`scenModified`, `lastPlan`). Switching an event updates the map, timeline, weather overlay, inspector, progression view, and forecast studio together.
- **2D/3D Perspective Geospatial Map (`m4-platform/dist/app_map3d.js`):** Zero-dependency HTML5 Canvas engine with pinhole perspective tilt (`3D` ↔ `2D`), drag pan, scroll zoom, Shift/right-drag yaw orbit & tilt, floating timeline scrubber, dynamic metric scale bar, hover coordinate/polygon tooltip, and optional user-initiated XYZ tile draping (`Esri World Imagery` / `OpenTopoMap`) with graceful offline fallback. **Default basemap is `Dark Vector (Offline)` — `0` external network requests.**
- **Self-Contained Browser Runtime Engine (`m4-platform/dist/app_engine.js`):** Exact JS port of `m2-physics/py/physics.py` (`head_spread`, `directional_spread_m_min`) + 16-neighbor substep Ens24 rollout + exact **Dinic max-flow** node-split dual min-cut + M3 Byram safety gates (`[VERIFY]` 346 / 1730 kW/m). Verified numerically against Python to `< 1e-6 m/min`.
- **Optional Local FastAPI Runtime Backend (`kairos_app/server.py`):** Exposes all 10 REST routes (`/api/health`, `/api/events`, `/api/events/{id}`, `/api/events/{id}/timeline`, `/api/models`, `/api/events/{id}/predictions`, `/api/forecast/run`, `/api/scenario/run`, `/api/planner/run`, `/api/reports` & `/api/reports/{doc_id}`), executing real `kairos_phase5_1.fast_rothermel`, `kairos_phase5_2.scale_bridge.rasterize_polygon_fraction`, and `scipy.sparse.csgraph.maximum_flow` dual min-cut. Injects `window.__KAIROS_API__ = true` when serving `/` so static deployments never emit failing `/api/*` probes.
- **Data Exporter (`scripts/app/export_app_bundles.py`):** Builds `3.94 MiB` of compact, Git-safe, lazy-loadable bundles under `m4-platform/dist/app_data/` from real read-only repository data (zero fabricated boundaries, zero invented telemetry).

## 2. All 12 Implemented Views

| # | Section | Route | Primary Function |
| --- | --- | --- | --- |
| 1 | Situational Dashboard | `#/dashboard` | Dominant 2D/3D map, incident inspector, real source-mix donut, timeline playback, quick `RUN FORECAST`, collapsible Layers panel |
| 2 | Fire Event Explorer | `#/events` | Searchable, filterable catalog of **373 real/synthetic events** (`155` PT, `206` NWE, `12` Phase 5 synthetic) |
| 3 | Fire Progression & Replay | `#/progression` | Area curve, aligned ERA5 weather curves, observation table with L2 descriptors, precomputed model vs `B0` comparison |
| 4 | Forecast & Uncertainty | `#/forecast` | Executable Rothermel Ens24 (`k=0.40` / `k=1.00`) & `B0` Persistence, probability heatmap, `q05–q95`, Byram intensity, benchmark metrics |
| 5 | Scenario Laboratory | `#/scenario` | Interactive wind/temp/RH/fuel/load/slope/duration/seed simulator with Baseline vs Modified vs `Δ Probability` canvases |
| 6 | Response Planner | `#/planner` | Executable dual min-cut bottleneck containment solver, resource sliders, safety margin, Byram regime gating, unit assignments |
| 7 | Model Performance | `#/performance` | Phase 5.2 & Phase 6 charts, G1–G6 gates, SMD/KS shift, Track B PF ablation, GPU audit, preserved negative findings |
| 8 | Research & Validation | `#/research` | Read-only Markdown library of **75 preserved reports** across 10 scientific categories |
| 9 | Data & Evidence | `#/data` | Provenance matrix for PT-FireSprd v2.0, NW Europe KML, ERA5, and the 6 strictly separated evidence classes |
| 10 | Model Registry | `#/registry` | Runtime capability matrix + preserved `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json` entries |
| 11 | THE BLACKOUT | `#/blackout` | Persistent-shell embed + fullscreen link to unmodified `blackout.html` |
| 12 | Legacy Replay | `#/replay` | Persistent-shell embed + links to unmodified `kairos_master.html` & `replay.html` |

## 3. Actual Data Sources & Bundles (`3.94 MiB` total)

| Bundle | Size | Source & Provenance |
| --- | ---: | --- |
| `events_catalog.json` | 235.1 KiB | 155 PT-FireSprd v2.0 (`RECONSTRUCTED`), 206 NW Europe VIIRS (`OBSERVED`), 12 Phase 5 synthetic (`SYNTHETIC`) |
| `geo_pt_eval24.json` | 556.0 KiB | 24 locked PT eval events (WGS84 projected from `EPSG:32629`, RDP-simplified) |
| `geo_pt_tc26.json` | 706.9 KiB | 26 PT train+cal ERA5-aligned events |
| `geo_pt_other.json` | 816.5 KiB | Remaining 105 PT events |
| `geo_nwe_eval24.json` | 162.4 KiB | 24 NW Europe ERA5-aligned VIIRS KML events |
| `geo_nwe_other.json` | 752.6 KiB | Remaining 182 NW Europe KML events |
| `era5_weather.json` | 317.4 KiB | 74 Open-Meteo ERA5 reanalysis archives (`RETROSPECTIVE_ERA5`, `to = (from + 180) mod 360`) |
| `predictions_74.json` | 95.1 KiB | Precomputed Phase 5.2 + Phase 6 metrics & quantiles (`PRECOMPUTED_RETROSPECTIVE_ERA5`) |
| `models_capability.json` | 28.5 KiB | Unified capability map + `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json` |
| `reports_catalog.json` / `reports_body.json` | 18.4 / 344.1 KiB | 75 preserved Markdown reports under `docs/` |

## 4. Runtime Execution vs Precomputed vs Unavailable Online

- **Executes Real Code (Both Browser JS Offline AND Local FastAPI Python/NumPy/SciPy):**
  - `rothermel_ens24_pt_cal_k040`, `rothermel_ens24_frozen_k1`, `persistence_b0` forecasts on all 74 ERA5-aligned real events.
  - Synthetic Scenario Laboratory (`16-member` Rothermel 16-neighbor ensemble, deterministic seed, baseline vs modified delta).
  - Response Planner dual min-cut containment solver (`scipy.sparse.csgraph.maximum_flow` on FastAPI; Dinic max-flow in Browser JS) + M3 Byram safety gate (`346/1730 kW/m [VERIFY]`).
- **Precomputed Only (Labelled Explicitly):**
  - Phase 5.2 / Phase 6 historical evaluation metrics (`B0`, `T1`, `T2b`, `T3`, `T4`, conformal/Winkler, SMD/KS, Track B 5-arm PF ablation).
- **Unavailable Online (Git-Ignored / Missing Binary):**
  - Phase 5 ConvLSTM `.pt` weights and Phase 4 SegFormer/ConvNeXt `.pt` checkpoints (local research checkout only).
  - Rust `witness-cut` binary (absent on Windows; replaced with labelled exact `scipy` / JS dual min-cut).
  - GPU CUDA PyTorch execution (`NVIDIA RTX 5050` detected locally, `torch 2.14.1+cpu` installed, `gpu_training_verified = false`).

## 5. Verification Results

- **Automated tests (`kairos_app/tests/test_kairos_app.py`, `kairos_phase6/tests/test_phase6.py`, `m4-platform/tests/test_replay_docs.py`, `m4-platform/tests/test_contracts.py`):** **`20/20 passed`** — includes API contracts, provenance checks, scenario determinism (`run_hash`), monotonic wind response, min-cut & Byram safety gating, report path-traversal rejection, and **exact Python-vs-Browser-JS Rothermel parity (`< 1e-6 m/min`)**.
- **JS syntax checks (`node --check`):** `app_engine.js`, `app_map3d.js`, `app_views.js`, `app.js` all exit `0`.
- **Static security audit:** `0` secret hits. Only external URLs are the two **user-initiated optional** basemap tile templates (`Esri World Imagery`, `OpenTopoMap`) in `app_map3d.js`.
- **Bug caught & fixed during live E2E verification:** `PT_091_CasteloBranco_04082023` forecast initially sliced `wx["rows"][len/3]` (`2023-08-04T00:00` midnight, `58% RH`) and clamped `cell_m` to `650 m`, producing a single-cell `42.25 ha` output. Fixed in both `kairos_app/server.py` and `m4-platform/dist/app.js` to align directly to `s0["t_utc"]` (`2023-08-04T15:00` afternoon, `32°C / 14% RH`, `cell_m=320 m`), yielding a realistic spread plume (`q05=10.24`, `q50=81.92`, `q95=230.91 ha`, heading `193.0°`, `39.8 ms`).
- **E2E Browser Verification (Workflows A–H across `:8082` Static Offline & `:8000` FastAPI Live):**
  - Default `Dark Vector (Offline)`: `0` console errors, `0` 404s, **`0` external network requests**.
  - Workflows A (PT load + 3D map + donut), B (NWE switch, no stale PT state), C (play/pause/reset + `2D`/`3D` toggle), D (`RUN FORECAST` live heatmap), E (Scenario Lab `5.5→12 m/s`: `266→507 ha`), F (Response Planner dual min-cut + Byram EXTREME gating), G (all 8 secondary views including `373` catalog events, `75` Markdown reports, embedded `blackout.html` & `kairos_master.html`), and H (FastAPI `POST /api/forecast/run` HTTP `200` + user-initiated 3D Esri satellite tile draping: `49/49` HTTP `200` tiles loaded cleanly, `0` console errors).

## 6. Deployment Notes

- `render.yaml` updated on branch `kairos/phase6-scientific-recovery` so **PR #10 Preview** publishes `app.html` as `index.html` while keeping `kairos_master.html`, `blackout.html`, and `replay.html` accessible at their existing paths.
- **No direct production deploy performed**; live Render service stays on `54204e2` until PR #10 is reviewed and merged.
- To run the full Python/NumPy/SciPy backend locally:
  ```powershell
  python -m kairos_app.server --port 8000
  ```

## 7. Remaining Scientific & Operational Limitations

- Not a live wildfire-monitoring or emergency dispatch service; no live satellite feed or real-time telemetry.
- No operational `100 m / 10-minute` validation, no Western Ghats / tropical biome validation, no field suppression validation.
- `B0` Persistence (`0.5004`) beats evaluated spread models overall on NW Europe; zero-shot cross-region transfer fails both ways.
- Fuel/moisture mapping for real-event runtime forecasts uses generic `[ASSUMPTION]` biome priors (`fuel_id=2`, `load=0.85 kg/m²`).
- Mermaid diagrams inside Markdown reports render as raw `<pre>` code blocks inside the offline report viewer.
