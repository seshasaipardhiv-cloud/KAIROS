# KAIROS — Data and Model Attribution

> Raw third-party datasets and large binary weights are **not redistributed** inside `KAIROS_FINAL_SUBMISSION.zip`. Obtain them directly from the official sources below and honor each source license.

## 1. Real Public Datasets Used

| Dataset | Official Source | License | Attribution / Citation | Acquisition & Count |
|---|---|---|---|---|
| **Sen2Fire** | `https://zenodo.org/records/10881058` | **`CC BY 4.0`** | Xu, Y., Berg, A., & Haglund, L. (2024). *Sen2Fire: A Challenging Benchmark Dataset for Wildfire Detection using Sentinel Data.* `doi:10.5281/zenodo.10881058` | HTTP 206 Range via ZIP64 CD, CRC32-verified: `127 / 2,466` patches (`scene1+2=78 / scene3=25 / scene4=24`). See `sen2fire_reconciliation.json`. |
| **EO4WildFires** | `https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires` | **`CC BY-SA 4.0`** | Sykas, D., Zografakis, D., & Demestichas, K. (2024). *Fire*, 7(11), 374. `doi:10.3390/fire7110374` | Streamed `.tar.gz` prefix (`188.74 MB`): `327 / 31,730` complete `.nc` events (`206/55/66`, `40` missing S1). |
| **FPA-FOD 7th Ed.** | `https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer` | US Gov Public Domain (USDA FS) | USDA Forest Service, FPA-FOD 7th Edition (1992–2024) | 16 evenly-spaced `resultOffset` strata × 21 yrs: `33,600` records, `52` states/territories. |
| **NOAA ISD Global Hourly** | `https://noaa-global-hourly-pds.s3.amazonaws.com/` | US Gov Public Domain (NOAA NCEI) | NOAA National Centers for Environmental Information | Byte-range CSV slices across `24` US stations (`2024`, months `[1,7,9,10]`). |
| **Open-Meteo Previous Runs API** | `https://previous-runs-api.open-meteo.com/v1/forecast` | **`CC BY 4.0`** | **Attribution required:** Weather data by Open-Meteo.com (`CC BY 4.0`). Paired weather dataset is **NOT** wholly public domain. | Fixed leads `day1/2/3`, paired to ISD → `41,515` hourly pairs. |
| **NOAA GEFS v12** | `https://noaa-gefs-pds.s3.amazonaws.com/` | US Gov Public Domain (NOAA NCEP) | NOAA NCEP Global Ensemble Forecast System v12 | `30` GRIB2 slices (`gec00, gep01–04`, `3` dates × `f006/f024`), decoded via `eccodes 2.50.1` → `361` verified cases. |

## 2. Metadata-Only / Deferred Datasets
- **FLOGA v2** (`orion-ai-lab/FLOGA-GeoTIFFs`, `CC BY 4.0`, `1,226.08 GB` — exceeds free disk); repo code `MIT`.
- **MTBS** (`burnseverity.cr.usgs.gov`, US Gov PD `[VERIFY]` — legacy REST returned `403` migrated to IIPP).
- **D-Fire / FLAME** (`DFireDataset` OneDrive/Kaggle, unclear archive license; deferred).

## 3. Model Weights & Training Provenance
- **Core KAIROS ML models (M1, M2, M3):** `100%` **simulated-trained** internally in pure PyTorch with zero pretrained third-party downloads.
- **Phase 3 & Phase 4 public-data models:** `100%` **trained from scratch** (`pretrained_weights=False`) on the real public subsets above using pure PyTorch / LightGBM / XGBoost / scikit-learn.
- No third-party pretrained model weights are redistributed.
