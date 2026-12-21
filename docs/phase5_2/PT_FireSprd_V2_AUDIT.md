# KAIROS Phase 5.2 — PT-FireSprd v2.0 Dataset Audit

**Evidence Class:** **`RECONSTRUCTED`** (L1/L2 progression polygons) + **`DERIVED`** (L2/L3 fire-behaviour descriptors)
**Source:** Zenodo DOI [`10.5281/zenodo.16279793`](https://doi.org/10.5281/zenodo.16279793) | License: **`CC BY 4.0`**
**Archive:** `ZENODO_PT-FireSprd_v2.0.zip` (`251,835,010` bytes, MD5 `55b13e6e947114c1f14d5a7e23dcb4c7` verified) | **Extracted:** `1,330` files (`287.17 MB`)
**Audit Output:** [`experiments/phase5_2/metrics/pt_firesprd_audit.json`](../../experiments/phase5_2/metrics/pt_firesprd_audit.json)

---

## 1. Structure & CRS Verification

| Component | Files / Features | CRS | Key Finding |
|---|---:|---|---|
| `L1_FireProgressions/` (2015–2024) | `223` `.shp` + `31` `.tif` + `34` `.kml/.kmz` + `7` `.zip` | `EPSG:32629` (`187`), `EPSG:4326` (`36`) | Contains raw per-year event folders, auxiliary MODIS/AQUA/TERRA snapshots, VIIRS hotspot point shapefiles (`23×`), and versioned/buffer files (`apagar_buffer.shp`). |
| `L2_FireBehavior/PT-FireProg_v2.0_L2.shp` | **`3,118` features** (`155` unique `fid`) | **`EPSG:32629`** *(UTM 29N)* | Canonical curated polygon progression dataset. **Bug caught during ingestion:** nested `GEOGCS["WGS 84"...4326]` inside `PROJCS` initially fooled naive WKT matching; fixed in `geo_io.py` and verified exact Portugal bbox `lon [-9.441, -6.386], lat [37.165, 42.037]`. |
| `L3_Simplied_FireBehavior/PT-FireProg_v2.0_L3.shp` | **`465` features** (`155` unique `fid`) | **`EPSG:32629`** | Homogeneous burning-period derived descriptors (`duration`, `area`, `growth_rate`, `ros`, `spdir`, `max_ros`, `fli`, `FRE`, `qc`). Kept strictly separated from L2 inputs! |

---

## 2. Unique Events, Forward-Time Splits & Source Breakdown

- **Unique wildfire events ingested:** **`155`** (`2015: 3`, `2016: 16`, `2017: 27`, `2018: 1`, `2019: 13`, `2020: 15`, `2021: 5`, `2022: 10`, `2023: 24`, `2024: 41`).
- **Event-disjoint forward-time partitions:** `train (2015–2021) = 80` (median `1,663.8 ha`, max `44,769.9 ha`), `cal (2022) = 10` (median `2,831.7 ha`, max `23,961.3 ha`), `eval (2023–2024) = 65` (median `186.2 ha`, max `34,226.6 ha`).
- **Events benefiting from airborne thermal / geostationary sources (`2022–2024` expansion):** **`102` events** contain `airb` / geo-tagged features.
- **L2 Polygon Types:** `2,675` progression polygons (`type = 'p'`), `443` ignition zones (`type = 'z'`).
- **Dominant L2 Source Tags (`3,118` features):** `rep` (`1,120`), `sat` (`960`), `airb` (`432`), `fops` (`152`), `airb,fops` (`84`), `fserv` (`79`), `fops,sat` (`45`), `airb, sat` (`33`), `airb, fops` (`31`), `sat,fops` (`25`), `ek` (`18`), `na` (`10`), plus smaller multi-source combinations.
- **Ordinal QC Counts (`qc`):** `qc_1 = 129`, `qc_2 = 258`, `qc_3 = 1,304`, `qc_4 = 1,164`, `qc_5 = 263` (note: numeric `[0,1]` confidence left `None` rather than fabricating uncalibrated probabilities!).

---

## 3. Data Defects, Missingness & Timing Uncertainty

- **Missing geometry defect caught by contract validator:** **`1` feature** (`PT_055_Serta_13092019/L2_55_1841: missing polygon geometry`).
- **Uncertain / missing timestamps:** **`440 / 3,118` (`14.1%`)** features carry `'na'`, `'uncertain'`, or blank timestamps — retained explicitly as `None` (NEVER fabricated!).
- **Interval-censored timing:** `2,236` features carry `edate`; **`1,584` (`50.8%`)** carry both `sdate` and `edate` interval bounds!
  - Interval duration `(edate - sdate)` percentiles: **`p10 = 60 min`, `p50 = 90 min`, `p90 = 600 min` (`10 h`)**.
- **Missing derived behaviour descriptors (`-1.0` sentinels converted to `None`):** `ros_i` missing on `1,582` (`50.7%`) features; `ros_p` missing on `1,538` (`49.3%`) features.
- **Critical caveat:** L2 polygons are **reconstructed** from converging reports, satellites, aircraft, and official data — they are NOT direct pixel-level flaming masks, and `fli` (Byram fireline intensity) is **derived** assuming full fuel-load consumption from national fuel maps.
