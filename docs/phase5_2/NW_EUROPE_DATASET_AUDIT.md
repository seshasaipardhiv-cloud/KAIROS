# KAIROS Phase 5.2 — Northwestern Europe Wildfire Perimeter Polygons Audit

**Evidence Class:** **`OBSERVED`** *(VIIRS satellite-overpass footprint polygons — NOT proof that interior points were actively flaming at acquisition time!)*
**Source:** Zenodo DOI [`10.5281/zenodo.7019770`](https://doi.org/10.5281/zenodo.7019770) | License: **`CC BY 4.0`**
**Archives (both MD5-verified):**
- `NWE_FIRE_PERIMETERS.zip` (`2.06 MB`, MD5 `33dd89c5dfcd7e7c37f0257d55e60b57`): `104` `*_Polygon.kml` + `104` `*_Vector.kml` (`42.45 MB` uncompressed)
- `Fire Progression Polygons.zip` (`0.15 MB`, MD5 `55b5303314a0464d7a9c7931a789e17a`): `102` `*.kml` (`0.97 MB` uncompressed)
**Audit Output:** [`experiments/phase5_2/metrics/nwe_audit.json`](../../experiments/phase5_2/metrics/nwe_audit.json)

---

## 1. Event Counts, Geographic Bounds & Independence

- **Unique events ingested (deduplicated across both ZIPs):** **`206`** (`0` exact fingerprint duplicates across archives, `0` XML parse errors).
  - `NWE_FIRE_PERIMETERS`: `104` events (`2012–2020`).
  - `Fire_Progression_Polygons`: `102` events (`2012–2022`).
- **Total valid polygons parsed:** **`3,501`** (`197 / 206` events have `≥ 2` progression polygons; median `6.0` polygons/event, max `362`).
- **Years represented:** `2012: 8`, `2013: 20`, `2014: 6`, `2015: 23`, `2016: 4`, `2017: 19`, `2018: 38`, `2019: 44`, `2020: 25`, `2021: 4`, `2022: 15`.
- **CRS & Geographic Footprint:** Native `EPSG:4326` (WGS-84). Bounding box: **`lon [-10.336, 11.145], lat [49.191, 58.566]`** (UK, Ireland, Benelux, Denmark, northern Germany, southern Scandinavia).
- **Complete separation from PT-FireSprd v2.0:** `7.15°` latitude gap (`~800 km`) — ALL `206` NW Europe events are held strictly in `split = "external_region_test"`.
- **Area summary:** median max-polygon area = **`402.83 ha`**, max = `26,530.18 ha`.

---

## 2. Temporal Semantics & Quality Audit Findings

- **KML `<TimeSpan>` cadence (`begin` to `end`):**
  - `p10 = 100.0 min` (`1.67 h`)
  - **`p50 = 600.0 min` (`10.0 h`)**
  - `p90 = 1,440.0 min` (`24.0 h`)
- **MAJOR QUALITY FLAG — `32 / 206` (`15.5%`) events show centroid jump `> 15 km` between successive polygons!**
  - Flagged explicitly as `quality_flag = "jump_flagged_gt15km"` (`jump_gt15km_flag = 1` in `real_events_catalog.csv`).
  - **Excluded** from clean primary progression evaluation so mixed/nearby independent fires do not corrupt boundary-distance or growth metrics!
- **Observation model limitations:**
  - VIIRS 375 m overpass polygons do NOT distinguish actively flaming fronts from recently cooled/smoldering interiors.
  - Persistent hotspots, smoke/cloud gaps, and irregular overpass timing create wide interval-censored uncertainty (`median 10 h`).
  - **No bundled weather, fuel, DEM, cloud mask, or suppression records** exist inside the Zenodo archive; weather alignment requires external Open-Meteo ERA5 reanalysis (retrospective!).
