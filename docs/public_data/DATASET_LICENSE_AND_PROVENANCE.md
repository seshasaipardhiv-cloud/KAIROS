# Dataset License & Provenance Audit (`docs/public_data/DATASET_LICENSE_AND_PROVENANCE.md`)

> **Date:** 2026-12-20
> Every license and provenance tag below reflects what was directly inspected in the official API/repository response; items not explicitly verified in a downloaded file carry `[VERIFY]`.

| Dataset ID | Official Source | Inspected License | Provenance | Target Semantics | Key Legal / Usage Notes |
| --- | --- | --- | :---: | --- | --- |
| `eo4wildfires` | HuggingFace `AUA-Informatics-Lab/eo4wildfires` | **`CC BY-SA 4.0`** (verified in README frontmatter) | `observed` / `derived` (S1/S2/EFFIS) + `reanalysis/analysis` (NASA POWER) | `burned_area_mask` | Share-alike requirement; cite Sykas et al., *Fire* 2024, `doi:10.3390/fire7110374`. Requires `datasets==3.6.0` or direct NetCDF loading. |
| `sen2fire` | Zenodo `10881058` | **`CC BY 4.0`** (verified via Zenodo API) | `observed` / `derived` (S2/S5P/MODIS) | `active_fire_mask` | Do NOT mix active-fire masks with burned-area masks; keep invalid pixels separate from background. |
| `floga` | GitHub `Orion-AI-Lab/FLOGA` & HF `orion-ai-lab/FLOGA-GeoTIFFs` | Repo code: **`MIT`** (verified in `LICENSE`). HF v2 data: **`CC BY 4.0`** (verified via HF API). v1 Dropbox data: `[VERIFY]` | `observed` / `derived` | `burned_area_mask` | Label `2` = burnt in other fires of same year → **must mask out**. Must rebuild splits at event level (original script splits patches). |
| `mtbs` | `burnseverity.cr.usgs.gov` / USFS | Public Domain (US Government) `[VERIFY]` | `observed` / `derived` | `burn_severity_class` | Post-fire Landsat imagery cannot be used to claim pre-ignition forecastability. ArcGIS REST endpoint returned `403` migrated to IIPP. |
| `fpa_fod` | USFS ArcGIS REST `EDW_FireOccurrenceCurrentEdition_01` | Public Domain (US Government) `[VERIFY]` | `observed` | `fire_occurrence_record` / `final_fire_size` | Strict discovery-time features only; exclude `fire_size`, `fire_size_class`, `cont_*`, `mtbs_id`, and `nwcg_general_cause` (post-investigation). |
| `noaa_gefs` | AWS PDS `noaa-gefs-pds.s3.amazonaws.com` | Public Domain (NOAA / US Government) | `forecast` (operational ensemble) | `weather_forecast_error` (raw GRIB2 slices) | True operational forecast (NOT ERA5/NASA POWER). Needs `cfgrib`/`eccodes` to decode GRIB2 values. |
| `noaa_isd` | AWS PDS `noaa-global-hourly-pds.s3.amazonaws.com` | Public Domain (NOAA / US Government) | `observed` | `weather_observation` | Note: NCEI HTTPS `/data/global-hourly/access/2024/` returned a `37,683`-byte HTML page; AWS S3 serves real CSVs cleanly. |
| `landfire` | `landfire.gov/data` | Public Domain (US Government) `[VERIFY]` | `derived` | `fuel_terrain_covariate` | US-only coverage; do not apply outside United States. |
| `flame` / `dfire` | `doi:10.21227/j0b6-en70` / `gaia-solutions-on-demand.github.io/DFireDataset/` | `[VERIFY per-subset licenses]` | `observed` (UAV/camera) | `fire_smoke_bbox` | Auxiliary visual detection only; FLAME contains prescribed pile burns, NOT general landscape wildfires. Never mix with satellite segmentation. |
