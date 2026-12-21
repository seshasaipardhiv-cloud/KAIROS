# KAIROS Phase 5.1 — Real-World Dynamic Data Acquisition & Evidence Gap Report

**Evidence Class:** **`METADATA PROBE` (live Zenodo API inspection, `2026-12-21`) + `EVIDENCE GAP AUDIT`**  
**Raw Probe Output:** [`experiments/phase5_1/metrics/real_world_dataset_probe.json`](../../experiments/phase5_1/metrics/real_world_dataset_probe.json), [`experiments/phase5_1/metrics/real_progression_inspected.json`](../../experiments/phase5_1/metrics/real_progression_inspected.json)  
**Core Honest Finding:** KAIROS **still has ZERO real-world 100 m / 10 min fine-grid dynamic wildfire progression validation.** However, Phase 5.1 identified **three genuinely open, licence-compatible, dramatically smaller real multi-timestep progression alternatives** to the blocked `46.1 GB` `WildfireSpreadTS` archive.

---

## 1. Separated Evidence Categories (Never Mixed)

| Evidence Category | KAIROS Datasets | Dynamic Multi-Timestep Progression? | Spatial / Temporal Scale | Status |
|---|---|---|---|---|
| **Static fire segmentation** | `EO4WildFires` (`327` events), `Sen2Fire` (`127` patches / `4` scenes) | **NO** (single-snapshot masks) | `10–20 m` static rasters | `VALIDATED` (Phase 4) |
| **Retrospective tabular records** | `FPA-FOD v2` (`33,600` rows) | **NO** (final size + discovery metadata) | Point coords, final acres | `VALIDATED` (Phase 4) |
| **Weather forecast verification** | `NOAA ISD v2` (`41,515` pairs), `GEFS v12` (`361` records) | **NO** (weather error only, not fire spread) | Station / global grid | `VALIDATED` (Phase 4) |
| **Dynamic fire spread (synthetic)** | `THE BLACKOUT` (`CAL01` + `2` blind), `Phase 5 M2 Corpus` (`42` events) | **YES** (simulated only) | `100 m`, `10 min` | `SIMULATED EVIDENCE ONLY` |
| **Dynamic fire spread (real-world)** | See Section 2 candidates below | **YES** (coarse / reconstructed) | Hours–daily, polygons/rasters | **`NOT YET INGESTED / VALIDATED`** |
| **Instructional text** | `wildfire_propagation_dynamics.csv`, `wildfire_simulation_instruct (1).csv` | **NO** (LLM text essays) | N/A | `INSTRUCTIONAL TEXT` (unverified) |

---

## 2. Live Zenodo Probing of Real Multi-Timestep Alternatives

| Dataset | Zenodo ID / DOI | License | Total Size | Files | Real Dynamic Progression? | Timestamps / Spatial Coords / Provenance | Suitability for KAIROS |
|---|---|---|---:|---:|---|---|---|
| **WildfireSpreadTS** (baseline blocked) | `8006177` / `10.5281/zenodo.8006177` | `cc-by-4.0` | **`46,126.6 MB`** (`46.1 GB`) | `2` (`WildfireSpreadTS.zip` + PDF) | **YES** (`13,607` daily images, `607` US fires, 2018–2021) | Daily `24 h` resolution, rasters w/ fuel, topo, weather & active fire masks | **BLOCKED** as monolithic `46.1 GB` ZIP under local disk/bandwidth constraints. Partitioned mirror / cloud HTTP range extraction required. |
| **PT-FireSprd v2.0** *(Top Candidate!)* | `16279793` / `10.5281/zenodo.16279793` | **`cc-by-4.0`** | **`240.17 MB`** | `1` (`ZENODO_PT-FireSprd_v2.0.zip`) | **YES** (`155` large Portugal wildfires, 2015–2024) | **L1:** spatial-temporal progression polygons; **L2:** digraph-reconstructed ROS, direction, FGR, Byram fireline intensity (note: **reconstructed** from converging satellite/air/ground sources, not raw sensor frames). | **HIGHLY VIABLE** next-phase real-progression benchmark (`192×` smaller than WildfireSpreadTS!). Requires careful separation of `L1` reconstructed polygons vs `L2` derived intensity, plus external weather linkage check inside ZIP. |
| **NW Europe Wildfire Progression Polygons** *(Inspected!)* | `7019770` / `10.5281/zenodo.7019770` | **`cc-by-4.0`** | **`2.11 MB`** (`Fire Progression Polygons.zip` = `0.15 MB`) | `2` | **YES** (`102` KML files, VIIRS satellite overpasses, 2012–2022) | Verified inside `0.15 MB` ZIP: explicit `<TimeSpan><begin>2012-03-27T02:00:00</begin><end>2012-03-27T12:00:00</end></TimeSpan>` + WGS-84 lon/lat `<Polygon>` coordinates! | **VIABLE** tiny sub-daily geometric progression benchmark (`~10 h` overpass spans); **lacks** bundled weather, fuel, DEM, quality/cloud masks, or suppression logs — must link ERA5/weather externally & note satellite overpass gaps. |
| **Day of Burning (Biogeography)** *(Inspected!)* | `11046212` / `10.5061/dryad.2jm63xswg` | **`cc-zero`** | **`12.49 MB`** | `2` (CSV + `README.md`) | **Tabular daily area only** (`9,636` NA fires ≥ `400 ha`) | Verified via `README.md`: `DOB`, `Chrono.DOB`, `area.ha`, `area.m2.cum`, `Eq.Radius.m` (circularized!), `Radial.Growth.m.d`, `n.Hotspots`, `Ecoregion_10`, `aet_raw`/`def_raw` (TerraClimate). | **PARTIAL (macro-scale only):** Useful for validating **daily fire-growth magnitude distributions / extreme blow-up rates**, **NOT** spatial grid spread (circularized `Eq.Radius.m` loses perimeter shape, wind direction, and fuel barriers!). |

---

## 3. Why Real Fine-Grid (`100 m`, `10 min`) Claims Remain Blocked

1. **Resolution & cadence mismatch:** `PT-FireSprd` (`240 MB`) and `NW Europe KML` (`2.1 MB`) capture multi-hour satellite-overpass/reconstructed progression polygons (typically hours–days), whereas KAIROS's `m2-physics` and `THE BLACKOUT` operate at `100 m` / `10 min`. Downscaling daily/overpass polygons into fake 10-minute rasters would violate evidence integrity and is explicitly **prohibited**.
2. **Missing suppression & fuel moisture observations:** Public satellite progression archives rarely record real-time crew dispatch, retardant drops, local dead-fuel moisture, or exact communication latency — preventing end-to-end real-world validation of KAIROS's dispatch & VOI layers.
3. **Cloud/overpass missingness vs true no-fire:** Satellite overpasses (`VIIRS`/`MODIS`) are discrete snapshots affected by smoke/cloud occlusion. Unobserved intervals are **never** no-fire labels.
4. **FIRMS active-fire points ≠ fire perimeters:** Active-fire point detections remain excluded from perimeter-spread ground truth.

---

## 4. Recommended Phased Real-Data Acquisition Plan (Next Stage)

1. **Step A (Immediate, `240 MB`, `CC-BY-4.0`):** Download and checksum-verify `ZENODO_PT-FireSprd_v2.0.zip` (`16279793`) locally into a Git-ignored `data/real_progression/pt_firesprd/`. Audit schema,CRS, temporal step gaps, cloud/uncertainty flags, and whether wind/fuel attributes are included. Build a **polygon-to-grid overpass-aligned evaluator** (evaluating ONLY at actual reconstructed timestamp intervals — zero fake 10-min interpolation!).
2. **Step B (`0.15 MB`, `CC-BY-4.0`):** Pair `NW Europe Fire Progression Polygons` (`7019770`) with historical ERA5/Open-Meteo weather at actual `<TimeSpan>` intervals as an **independent temperate-biome out-of-distribution test** (disjoint from Portugal Mediterranean fires!).
3. **Step C (Scale-appropriate validation):** Evaluate `m2-physics/py/engine.py` + `rothermel_matched_rollout_ensemble` on **event-level area growth rate, centroid velocity, heading alignment, and overpass-to-overpass IoU** — reporting honestly where simplified Rothermel physics diverges from real wildfires (spotting, crown transition, suppression, fuel heterogeneity).
4. **Step D (Optional later):** Use HTTP range-zip listing or institutional mirror to fetch a stratified year-subset (e.g., 2020–2021) of `WildfireSpreadTS` (`8006177`) without pulling the monolithic `46.1 GB` ZIP at once.
