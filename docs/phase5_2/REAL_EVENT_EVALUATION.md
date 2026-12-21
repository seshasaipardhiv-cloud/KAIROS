# KAIROS Phase 5.2 — Real-Event External Evaluation Report

**Evidence Class:** **`REAL RECONSTRUCTED PROGRESSION`** (`PT-FireSprd v2.0`, `RECONSTRUCTED`) + **`REAL SATELLITE-DERIVED OBSERVATION`** (`NW Europe`, `OBSERVED`) + **`DERIVED FIRE-BEHAVIOUR DESCRIPTOR`** (`PT L2/L3`, `DERIVED`) + **`FORECAST / RETROSPECTIVE ERA5 REANALYSIS`**.
**Zero Retraining:** All existing Phase 5/5.1 models and generic biome priors (`[ASSUMPTION]`) evaluated **frozen** (zero tuning on real evaluation events).
**Source Artifacts:** [`experiments/phase5_2/metrics/real_event_validation.json`](../../experiments/phase5_2/metrics/real_event_validation.json), [`experiments/phase5_2/metrics/real_event_eval_per_event.csv`](../../experiments/phase5_2/metrics/real_event_eval_per_event.csv)

---

## 1. Evaluation Setup & Anti-Leakage Design

- **Weather Alignment:** Open-Meteo Historical ERA5 Archive (`0` fetch failures across `74/74` pairs). **Disclosure:** ERA5 hourly reanalysis is **retrospective** (NOT an archived operational forecast with issue-time cutoff). We therefore report **both** `T1 (ERA5 hourly)` and `T1 (persisted t_0 wind only)`.
- **No `P_1` Bounding-Box Leakage:** Every adaptive `32×32` metric grid is centered strictly on **`P_0`'s centroid** with half-width `max(1600 m, 3.0 × sqrt(area_0))`. When `P_1` extends beyond the blind grid, `clipped_frac` is recorded transparently (`0.184` PT mean, `0.049` NWE mean).
- **Generic Biome Fuel Priors (`[ASSUMPTION]`, zero event tuning):** `PT` (`fuel_id=2, load=1.4 kg/m²`), `NWE` (`fuel_id=1, load=1.1 kg/m²`), `m_dead = clip(0.03 + 0.0028 × RH_0, 0.04, 0.25)`, flat slope (`slope=0`, no DEM bundled).
- **Sample Sizes (unique wildfire events, NOT polygons/cells):** `PT train+cal (2015–2022) = 26`, `PT cal (2022) = 10`, `PT eval (2023–2024) = 24`, `NW Europe external_region_test = 24` (`74` total!).

---

## 2. Headline Frozen-Track Native-Scale Soft IoU (Event-Level Bootstrap 95% CI)

| Cohort (`n` events) | Evidence Type | Median `cell_m` / `Δt` | B0 Persist | T1 M2 (ERA5) | T1 M2 (pers wx) | T2b Roth Ens24 | T3 Conv Zero-Shot | T4 Hybrid | T2b > B0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PT train+cal` (`n=26`) | `RECONSTRUCTED` | `101.7 m / 3.75 h` | `0.0423` `[0.027, 0.061]` | **`0.2218`** `[0.167, 0.279]` | `0.2205` `[0.160, 0.279]` | `0.2005` `[0.162, 0.239]` | `0.0903` `[0.074, 0.108]` | `0.1881` `[0.152, 0.223]` | **`26/26`** |
| `PT cal 2022` (`n=10`) | `RECONSTRUCTED` | `157.7 m / 4.33 h` | `0.0387` `[0.025, 0.052]` | **`0.2167`** `[0.129, 0.323]` | `0.1898` `[0.110, 0.288]` | `0.2004` `[0.145, 0.261]` | `0.0919` `[0.068, 0.117]` | `0.1857` `[0.139, 0.242]` | **`10/10`** |
| **`PT eval 2023–24` (`n=24`)** | `RECONSTRUCTED` | `100.0 m / 2.12 h` | `0.0465` `[0.033, 0.061]` | `0.2177` `[0.163, 0.276]` | **`0.2248`** `[0.164, 0.298]` | `0.1997` `[0.161, 0.244]` | `0.0821` `[0.067, 0.101]` | `0.1793` `[0.146, 0.220]` | **`23/24`** |
| **`NW Europe` (`n=24`)** | `OBSERVED` VIIRS | `191.2 m / 13.1 h` | **`0.5004`** `[0.386, 0.626]` | `0.4550` `[0.367, 0.549]` | `0.4576` `[0.369, 0.549]` | `0.2807` `[0.226, 0.335]` | `0.1329` `[0.114, 0.151]` | `0.2341` `[0.195, 0.272]` | **`6/24`** |

### Boundary Distance, Hausdorff p95 & Area Bias

| Dataset | Growth `a1/a0` (med) | `T1` Area Err (med) | `T2b` Area Err (med) | `T3` Area Err (med) | `T1` Sym Dist (`m`) | `T2b` Sym Dist (`m`) | `T2b` HD95 (`m`) | `B0` Sym Med (`m`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PT-FireSprd v2.0` (`n=50`) | `4.08×` (`23.2 → 191.7 ha`) | **`+101%`** | **`+165%`** | `+291%` | `693.6` *(eval)* | `703.5` *(eval)* | `1,743.0` *(eval)* | `793` |
| `NW Europe` (`n=24`) | `1.86×` (`104.1 → 273.8 ha`) | `-39%` | **`+101%`** | `+432%` | `603.4` | `645.7` | `1,555.3` | `481` |

---

## 3. Stratified by PT-FireSprd Ordinal QC Code (`n=50`)

| QC Code | `n` Events | `T2b` Soft IoU | `B0` Soft IoU | Area `cov90` |
|---|---:|---:|---:|---:|
| `qc_1` *(lowest)* | `2` | `0.1234` | `0.0508` | `0.500` |
| `qc_2` | `4` | `0.2036` | `0.0152` | `0.250` |
| `qc_3` | `12` | `0.2294` | `0.0353` | `0.167` |
| `qc_4` | `24` | `0.1905` | `0.0509` | `0.167` |
| `qc_5` *(highest)* | `8` | `0.2026` | `0.0507` | `0.375` |

*(No monotonic improvement across QC codes once `qc >= 2`; dominant error comes from uncalibrated fuel/moisture/suppression priors rather than polygon QC alone!)*

---

## 4. Derived Fire-Behaviour Descriptor Audit (`PT-FireSprd L2`, `n=448` records)

- **`DERIVED FIRE-BEHAVIOUR DESCRIPTOR` check (M2 generic biome prior vs `ros_p`):**
  - **Median relative ROS error:** **`154.3%`** (`1.543`).
  - **Median heading mismatch (`ERA5 wind_to_deg` vs reconstructed `spdir_p`):** **`51.0°`**.
- **Interpretation:** Terrain channeling, sea breezes, local suppression flanks, and coarse ERA5 10 m wind produce a **`51°` median directional error** before any spread equation even executes!

---

## 5. Key Honest Conclusions

1. **On fast-growing early-stage Portugal fires (`4.08×` growth):** Physics (`T1`, `T2b`) strongly beats `B0 Persistence` (`0.218` vs `0.047`, `23/24` wins) — **yet absolute IoU is modest (`~0.20–0.22`) with massive area over-prediction (`+101%` to `+165%`).**
2. **On slower cumulative NW Europe VIIRS overpasses (`1.86×` growth, `13.1 h`):** **`B0 Persistence` (`0.5004`) beats every physics and ML model!** Generic biome priors + unmodeled suppression/fuel breaks cause huge errors.
3. **Zero-shot ConvLSTM fails (`0.082–0.133` IoU)** and **Hybrid (`T4`) trails physics on real events** (`T4 > T2b` on only `5/24` PT eval and `5/24` NWE events) because frozen ConvLSTM was trained purely on `10 min` synthetic `m2-physics` frames (`+291%` to `+432%` area overshoot!).
4. **`T1 (persisted t_0 wind)` ≈ `T1 (ERA5 hourly wind)`** (`0.225` vs `0.218` PT eval, `0.458` vs `0.455` NWE) — showing structural fuel/moisture/suppression error and ERA5 direction bias dominate hourly wind evolution.
