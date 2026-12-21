# BLACKOUT Data Audit Report

Generated UTC: `2026-12-21T09:04:29.619584+00:00`  
Source Archive: `data/blackout/raw/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`  
Archive SHA-256: `ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08`  
Provenance tag: `simulated` (supplied synthetic benchmark — zero replacement data generated).

## 1. Exact Raw vs. Deduplicated Counts

| Table | Raw Rows | Exact Dups Removed | Clean Rows | Conflicting Key Dups |
|---|---:|---:|---:|---:|
| `calibration_truth.csv` | 20,480 | 0 | 20,480 | 0 |
| `thermal_packets.csv` | 60,533 | 1,354 | 59,179 | 0 |
| `weather_packets.csv` | 4,087 | 171 | 3,916 | 0 |
| `core_reference/terrain.csv` | 4,186 | 90 | 4,096 | 0 |
| `core_reference/weather.csv` | 1,571 | 35 | 1,536 | 0 |
| `core_reference/historical_transitions.csv` | 12,120 | 120 | 12,000 | 0 |
| `core_reference/resources.csv` | 6 | 0 | 6 | 0 |

## 2. Thermal Packets (`thermal_packets.csv`)

- Scenarios: `{'BLIND02': 19739, 'CAL01': 19732, 'BLIND01': 19708}`
- Raw units: `{'fraction': 32755, 'pct': 27778}` (`pct` converted via `/100`, original columns retained).
- Missing/null `thermal_value`: **1,923**
- Sentinel `-999`: **2,049**
- Negative non-sentinel (`< 0`): **356** (flagged invalid, NEVER silently clipped)
- Above range (`> 1.0` normalized): **684** (flagged invalid, NEVER silently clipped)
- Low quality hint (`< 0.5`): **5,668** (retained with explicit quality weight)
- Impossible chronology (`available_step < event_step`): **0**
- Valid readings retained: **54,167 / 59,179** (`91.53%`)
- Normalized range (excl. null & `-999`): `[-0.35, 1.9]`
- Latency (`available_step - event_step`): mean `2.588`, median `2.0`, p95 `9.0`, max `12` steps; `5,354` packets arrive `>6` steps (`>60 min`) late!

### Per-Source Quality Breakdown

| Source | Clean | Valid | Null | `-999` | `<0` | `>1` | `q<0.5` | Mean Delay | P95 Delay | Mean `q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DRONE_A` | 13,635 | 12,484 | 451 | 469 | 73 | 158 | 1019 | 2.6 | 9.0 | 0.792 |
| `DRONE_B` | 13,410 | 12,284 | 406 | 471 | 88 | 161 | 1755 | 2.599 | 9.0 | 0.745 |
| `GROUND_A` | 18,492 | 16,919 | 581 | 651 | 125 | 216 | 1920 | 2.595 | 9.0 | 0.766 |
| `SAT_A` | 13,642 | 12,480 | 485 | 458 | 70 | 149 | 974 | 2.557 | 9.0 | 0.794 |

## 3. Weather Packets (`weather_packets.csv`)

- Raw wind speed units: `{'km/h': 2063, 'm/s': 2024}` (`km/h` converted via `/3.6`).
- Wind direction convention: `CONTRACT_v0.1.md: wind_to_deg = (wind_from_deg + 180) mod 360; invalid angles flagged NaN, never wrapped`.
- Invalid wind speeds: null `177`, sentinel `-999`: `52`, negative: `44` -> valid `3,643`.
- Invalid wind directions: null `157`, sentinel `-999`: `57`, out-of-range (`<0` or `>360`): `129` (samples: `[-45.0, 400.0, 721.0]`). NEVER silently wrapped!
- Temperature anomalies: null `192`, sentinel `-999`: `56`, suspect (`<-50` or `>65 C`): `0`.
- Humidity anomalies: null `159`, sentinel `-999`: `61`, suspect (`<0` or `>100%`): `95`.
- Impossible chronology (`available_step < event_step`): **0**.

## 4. Terrain (`core_reference/terrain.csv`)

- Verified 64×64 grid (`4,096` cells, `coord_mismatch_x=0`, `coord_mismatch_y=0`).
- Raw elevation units: `{'m': 4000, 'ft': 186}` (`180` dedup cells converted `ft -> m`).
- Elevation (m): `1482.14` to `2343.32` m; derived max slope: `34.219°`.
- `fuel_density` `-999` sentinels flagged: **70** (not silently clipped; NaN + missingness indicator).
- `fuel_moisture` nulls flagged: **130** (preserved NaN; imputed strictly inside training/CV).
- Land cover counts (clean): `{'forest': 1870, 'grass': 1015, 'shrub': 1005, 'rock': 206}`.

## 5. Historical Transitions (`core_reference/historical_transitions.csv`)

- Deduplicated rows: **12,000** across **120** scenarios (`0..119`).
- Missing `moisture`: **300** (imputed inside CV folds only).
- Target `ignited_next_step` positive rate: **0.1967**.
- **Leakage rule:** `scenario_id is a GROUP identifier ONLY for GroupKFold; strictly excluded from model features.`.

## 6. Calibration Truth (`calibration_truth.csv`, CAL01 ONLY)

- Scenarios present: `['CAL01']` (zero BLIND01/BLIND02 truth supplied).
- Logical consistency violations: `{'burning_and_not_affected': 0, 'new3_and_not_new6': 0, 'new3_and_already_affected': 0, 'new6_and_already_affected': 0, 'new6_and_not_burnable': 0, 'affected_and_not_burnable': 0}` (all 0!).

| Cutoff Step | Cells | `burning_now` | `affected_now` | `new_affected_3` | `new_affected_6` | `burnable` |
|---:|---:|---:|---:|---:|---:|---:|
| 18 | 4,096 | 94 | 170 | 73 | 172 | 3,890 |
| 30 | 4,096 | 209 | 569 | 127 | 275 | 3,890 |
| 42 | 4,096 | 338 | 1,211 | 229 | 415 | 3,890 |
| 54 | 4,096 | 404 | 2,060 | 226 | 422 | 3,890 |
| 66 | 4,096 | 398 | 2,920 | 242 | 409 | 3,890 |

## 7. Firefighting Resources (`core_reference/resources.csv`)

| Unit | Start Cell | Row, Col | Speed (m/min) | Capacity (cells) | Cooldown (min) |
|---|---|---|---:|---:|---:|
| `U1` | `C0000` | (0, 0) | 90 | 8 | 30 |
| `U2` | `C0063` | (0, 63) | 80 | 10 | 40 |
| `U3` | `C4032` | (63, 0) | 70 | 12 | 45 |
| `U4` | `C4095` | (63, 63) | 100 | 6 | 25 |
| `U5` | `C0032` | (0, 32) | 60 | 14 | 50 |
| `U6` | `C2048` | (32, 0) | 85 | 9 | 35 |
