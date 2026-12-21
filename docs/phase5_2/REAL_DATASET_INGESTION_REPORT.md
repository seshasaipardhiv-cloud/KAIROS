# KAIROS Phase 5.2 — Real Dataset Ingestion Report

**Date:** `2026-12-21` | **Storage:** Raw archives & extractions reside strictly in Git-ignored `data/real_progression/` (`~584 MB` total; `112+ GiB` disk free).
**Acquisition Manifest:** [`experiments/phase5_2/manifests/real_dataset_acquisition_manifest.json`](../../experiments/phase5_2/manifests/real_dataset_acquisition_manifest.json)
**Validation Summary:** [`experiments/phase5_2/metrics/real_ingestion_validation.json`](../../experiments/phase5_2/metrics/real_ingestion_validation.json)
**Compact Git-Safe Event Catalog:** [`experiments/phase5_2/metrics/real_events_catalog.csv`](../../experiments/phase5_2/metrics/real_events_catalog.csv) (`361` unique wildfire events)

---

## 1. Checksum-Verified Acquisition Summary

| Dataset | Zenodo DOI | License | Raw Archive(s) | Verified MD5 | Extracted Files / Size | Status |
|---|---|---|---|---|---|---|
| **PT-FireSprd v2.0** | `10.5281/zenodo.16279793` | `CC BY 4.0` | `ZENODO_PT-FireSprd_v2.0.zip` (`251.84 MB`) | `55b13e6e947114c1f14d5a7e23dcb4c7` | `1,330` files (`287.17 MB`) | **`DOWNLOADED + VERIFIED`** |
| **NW Europe Perimeters** | `10.5281/zenodo.7019770` | `CC BY 4.0` | `NWE_FIRE_PERIMETERS.zip` (`2.06 MB`) + `Fire Progression Polygons.zip` (`0.15 MB`) | `33dd89c5dfcd7e7c37f0257d55e60b57` / `55b5303314a0464d7a9c7931a789e17a` | `209` + `102` files (`43.42 MB`) | **`DOWNLOADED + VERIFIED`** |

---

## 2. Ingested Event Counts & Contract Validation

- **Total unique real wildfire events ingested:** **`361`** (`155` Portugal + `206` Northwestern Europe).
- **Zero-dependency parsing:** Pure Python (`struct` ESRI Shapefile/DBF, `xml.etree.ElementTree` KML) + Snyder ellipsoidal Transverse Mercator inverse projection (`EPSG:32629` exact Portugal match!).
- **Total polygon features parsed:** `3,118` PT-FireSprd L2 polygons + `465` L3 descriptors (`DERIVED`, kept separate) + `3,501` NW Europe KML polygons = **`6,619` progression polygons**.
- **Contract validation errors:** **`1`** real source defect detected and preserved transparently: `PT_055_Serta_13092019/L2_55_1841: missing polygon geometry`.
- **Event-disjoint split isolation:** **Verified** (`train=80` PT 2015–2021, `cal=10` PT 2022, `eval=65` PT 2023–2024, `external_region_test=206` NW Europe 2012–2022).
- **Quality flags preserved:** `32 / 206` NW Europe events flagged `jump_gt15km_flag = 1`; `440 / 3,118` PT L2 features carry missing/uncertain timestamps (`None`, never fabricated).
- **Ingestion wall time:** **`2.2 s`** (post-CRS fix).

---

## 3. Attribution & Licensing

- **PT-FireSprd v2.0:** Licensed under **Creative Commons Attribution 4.0 (`CC BY 4.0`)**, DOI `10.5281/zenodo.16279793`. Raw third-party archive is NOT redistributed in Git.
- **NW Europe Wildfire Perimeter Polygons:** Licensed under **Creative Commons Attribution 4.0 (`CC BY 4.0`)**, DOI `10.5281/zenodo.7019770`. Raw third-party archive is NOT redistributed in Git.
- **Weather Alignment (`Open-Meteo ERA5 Historical Archive`):** Retrospective hourly reanalysis (`CC BY 4.0` attribution required; explicitly NOT archived operational forecast!).
