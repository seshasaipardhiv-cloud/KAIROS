# KAIROS Phase 5.2 — Completion Report (Real Event Progression Ingestion & External Validation)

**Date:** `2026-12-21` | **Branch:** `kairos/phase5-real-event-validation` (branched from `4c31ccaa904a057e04095ffbbb5c02b4bd69765f`) | **Compute:** CPU-only (`torch 2.14.1+cpu`; zero GPU training claimed).
**Remote Action:** Local commits only — **NOT pushed**; `main`, PR #1, PR #2, `BLIND01`/`BLIND02`, and all Phase 5/5.1 checkpoints & reports remain untouched.

---

## 1. Executive Summary

Phase 5.2 delivered KAIROS's **first reproducible external real-wildfire progression validation** using **`361` ingested unique real events** (`155` Portugal `PT-FireSprd v2.0` + `206` Northwestern Europe VIIRS KML) and exposed the **exact scientific gap** between in-family simulation and real wildfires:

1. **Both Real Multi-Timestep Archives Acquired, Checksummed & Audited (`CC BY 4.0`, zero parse errors):** `PT-FireSprd v2.0` (`3,118` L2 `RECONSTRUCTED` polygons + `465` L3 `DERIVED` periods, `EPSG:32629`) and `NW Europe` (`3,501` `OBSERVED` VIIRS overpass polygons, `EPSG:4326`, `~800 km` north of Portugal). Caught `1` missing-geometry PT defect, `440` uncertain PT timestamps, `32` mixed/jumped (`>15 km`) NWE KMLs, and a nested-`GEOGCS` WKT projection bug in our parser.
2. **Mandatory Inverse-Crime Audit Confirmed (`SIMULATED`):** Phase 5.1's physics advantage (`T1 = 0.0548` vs `T3 = 0.0643`) was an **in-family simulator effect**. Across `28` out-of-family perturbed truth runs (hidden moisture, LBR anisotropy, wind coupling, ember spotting), pure physics **collapsed** (`T1 = 0.1474`, `+169%`; `T2b PPC cov90 = 0.5657`, min `0.113`), while observation-anchored `T3 ConvLSTM` degraded only `+13.5%` (`0.0730`) and `T4 Hybrid` led overall (`0.0728`).
3. **Frozen Zero-Retraining Real-Event Validation (`74` ERA5-aligned events, `0` fetch failures):**
   - **`PT-FireSprd v2.0 eval 2023–2024` (`n=24`, fast `4.08×` growth):** `T1 M2` (`0.2177` ERA5, `0.2248` persisted) and `T2b` (`0.1997`) beat `B0 Persistence` (`0.0465`, **`23/24` wins**), **but over-predict median area by `+101%` to `+165%`**, collapsing `areaCov90` to **`0.125`**!
   - **`NW Europe external_region_test` (`n=24`, slower `1.86×` growth over `13.1 h`):** **`B0 Persistence` (`0.5004`) beats every model** (`T1 = 0.4550`, `T2b = 0.2807`, `T3 = 0.1329`, `T4 = 0.2341`)!
   - **Zero-shot ConvLSTM fails** on multi-hour real fires (`0.082–0.133` IoU, `+291%` to `+432%` area overshoot) due to `10 min` synthetic cadence mismatch.
4. **Cross-Region Transfer Fails Both Ways:** Within-Portugal forward-time area-growth Ridge beats median baseline (`MAE 1.023` vs `1.190`, `R² = +0.367`), while **PT → NWE (`R² = -3.477`)** and **NWE → PT (`R² = -1.869`)** both suffer severe negative transfer.
5. **Derived Behaviour Audit (`PT L2`, `n=448`):** Generic biome M2 ROS vs `ros_p` has **`154.3%`** median relative error; `ERA5` wind vs `spdir_p` has **`51.0°`** median directional mismatch.

---

## 2. Final Scientific Claim Review (All 12 Mandatory Questions)

1. **How many PT-FireSprd v2 events were acquired and ingested?** **`155`** unique events (`3,118` L2 polygons, `465` L3 periods; `102` events with airborne/geo sources; `1` missing-geometry feature caught; `50` dated growth pairs evaluated with ERA5).
2. **How many NW European events were acquired and ingested?** **`206`** unique events (`197` multi-step `≥ 2` polygons, `3,501` valid KML polygons, `0` parse errors, `0` cross-archive duplicates; **`32` flagged for `> 15 km` centroid jump**; `24` clean pairs evaluated with ERA5).
3. **Native spatial and temporal characteristics?** PT L2: `EPSG:32629` UTM 29N, converging multi-source reconstructed polygons, interval `(edate - sdate)` `p10/p50/p90 = 60 / 90 / 600 min`. NWE: `EPSG:4326` VIIRS 375 m overpass polygons, `<TimeSpan>` `p10/p50/p90 = 100 / 600 / 1,440 min` (`median 10 h`).
4. **How much uncertainty exists in reconstructed progression labels?** Substantial: `14.1%` (`440/3,118`) of PT L2 polygons lack certain timestamps; `49.3%` lack `ros_p`; `15.5%` (`32/206`) of NWE KMLs mix jumped polygons `> 15 km`; VIIRS polygons do NOT mark exact flaming fronts.
5. **Can KAIROS predict progression on real events never seen during development?** **Partially on fast-growing PT fires** (`T1 = 0.218` vs `B0 = 0.047`, `23/24` wins) **and NO better than persistence on slower NW Europe fires** (`B0 = 0.500` vs `T1 = 0.455`, `T2b = 0.281`). Absolute errors remain large (`+101–165%` area overshoot, `~600–700 m` boundary error).
6. **Does the learned model generalise across the two regions?** **NO.** Frozen ConvLSTM failed zero-shot on both (`0.082` PT, `0.133` NWE); cross-region tabular growth transfer failed in both directions (`PT→NWE R² = -3.48`, `NWE→PT R² = -1.87`).
7. **Does the hybrid model improve over physics on genuinely external events?** **NO** (`T4` trails `T1`/`T2b` on both `PT eval` `0.179` vs `0.218`/`0.200` and `NWE` `0.234` vs `0.455`/`0.281`; beats `T2b` on only `5/24` events each) because the frozen ConvLSTM component overshoots multi-hour polygons dramatically.
8. **Are real-event posterior predictions calibrated?** **NO.** `PT eval` `areaCov90 = 0.125` (`PT cal = 0.400`), `NWE = 0.750` (with massive `1,958 ha` band width!). High `ringCov90` on PT (`0.957`) is an artifact of gross area over-prediction.
9. **Does the original M2 synthetic benchmark suffer from an inverse-crime effect?** **YES — confirmed.** Hidden structural mismatch flips the track ranking completely (`T1 = 0.147` vs `T3 = 0.073`) and collapses `T2b PPC cov90` from `0.958 → 0.566` (min `0.113`).
10. **Which real-world claims remain unsupported?** Operational `100 m / 10 min` real-time fire forecasting; real-world 90% conformal coverage guarantees; real-world validation of dispatch/VOI/suppression decisions; archived operational forecast skill (only retrospective ERA5 was available); cross-biome transferability.
11. **Can any result be transferred to Western Ghats wildfire conditions?** **NO.** Neither Mediterranean Portugal nor temperate NW Europe represents Western Ghats tropical deciduous/bamboo fuels, monsoon drying, or steep orographic wind regimes.
12. **What is the next highest-value scientific bottleneck?** **Integrating real high-resolution fuel, DEM/slope, and dead-fuel moisture rasters + downscaled wind-direction data** (currently `51.0°` median ERA5 heading error and `154.3%` ROS error dominate EVERYTHING else!) — followed by native-cadence fine-tuning on event-disjoint `PT-FireSprd v2.0` (`train = 80`) with strict evaluation on `2023–2024` (`eval = 65`) and `NW Europe`!

---

## 3. Complete Deliverable Inventory

- **Reports (`docs/phase5_2/`):** `PHASE5_2_COMPLETION_REPORT.md`, `REAL_DATASET_INGESTION_REPORT.md`, `REAL_EVENT_CONTRACT.md`, `PT_FireSprd_V2_AUDIT.md`, `NW_EUROPE_DATASET_AUDIT.md`, `REAL_EVENT_EVALUATION.md`, `CROSS_REGION_GENERALISATION.md`, `SYNTHETIC_INVERSE_CRIME_AUDIT.md`, `REAL_POSTERIOR_RELIABILITY.md`, `FAILURES_AND_LIMITATIONS.md`.
- **Code & Tests:** `kairos_phase5_2/{__init__,real_event_contract,geo_io,scale_bridge,inverse_crime_audit}.py`, `kairos_phase5_2/tests/test_phase5_2.py`, `scripts/phase5_2/{download_real_datasets,inspect_pt_schema,ingest_real_events,run_inverse_crime_audit,run_real_event_validation,generate_phase5_2_plots,build_phase5_2_dashboard_data}.py`.
- **Metrics, Manifests & Plots (`experiments/phase5_2/`):** Acquisition manifest (`MD5` + `SHA-256`), schema preview, `pt_firesprd_audit.json`, `nwe_audit.json`, `real_events_catalog.csv` (`361` events), `real_ingestion_validation.json`, `inverse_crime_audit.json`, `inverse_crime_per_event.csv`, `real_event_validation.json`, `real_event_eval_per_event.csv`, `cross_region_area_growth_features.csv`, and 3 PNG plots.
- **Dashboard & Registries:** `m4-platform/dist/phase5_2_data.json` (`49.5 KiB`, force-added), `m4-platform/dist/kairos_master.html` (Phase 5.2 section with all 6 separated evidence badges, offline WGS84 map of `361` events, filterable per-event `B0` vs `T1`/`T2b` scatter, inverse-crime table, Soft IoU/calibration/area-bias/cross-region/QC tables, and explicit limitations), `KAIROS_UNIFIED_DATASET_REGISTRY_V2.json`, and `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`.
- **Preserved Prior Work:** Zero edits to `m2-physics/`, `m3-decision/`, `docs/phase5/`, `docs/phase5_1/`, `experiments/phase5/`, `experiments/phase5_1/`, or `kairos_phase5_1/instruction_layer.py`.

---

## 4. Automated Verification & Offline Browser Audit

- **Pytest (rigor + Phase 5 + Phase 5.1 + Phase 5.2):** `python -m pytest -q rigor/tests/test_rigor.py kairos_phase5/tests/test_phase5.py kairos_phase5_1/tests/test_phase5_1.py kairos_phase5_2/tests/test_phase5_2.py` → **`39 passed in 43.03s`**.
- **M2 Physics Regression Suite:** `python -m unittest discover -s m2-physics/tests -q` → **`19 tests OK (0.046s)`**.
- **Dashboard JS Syntax:** `node --check` on inline `<script>` from `m4-platform/dist/kairos_master.html` → **`exit 0`**.
- **Secret, Personal-Path & Conflict-Marker Scan:** `0` hits across all new and modified files (both tracked and untracked) under `kairos_phase5_2/`, `scripts/phase5_2/`, `docs/phase5_2/`, `experiments/phase5_2/`, `m4-platform/dist/{kairos_master.html,phase5_2_data.json}`, and both unified V2 registries.
- **Offline Local Browser Check (`http://127.0.0.1:8080/kairos_master.html` & `blackout.html`):** Verified `0` console errors, `0` failed requests / `0` 404s, `0` external (non-`127.0.0.1`) requests, all 6 separated evidence badges, no dashboard-wide "real-validated" claim, Phase 5/5.1 controls & segregated `INSTRUCTIONAL TEXT` intact, all 8 Phase 5.2 KPIs, WGS84 canvas map (`361` events), filterable per-event scatter (`T1>B0: 48/74, T2b>B0: 55/74`; `PT eval: 20/24, 23/24`; `NWE: 7/24, 6/24`), all Phase 5.2 tables populated cleanly, and `blackout.html` link verified.
