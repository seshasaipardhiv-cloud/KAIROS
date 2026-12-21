# KAIROS Phase 5.2 — Failures, Domain Gaps & Limitations

**Evidence Class:** **`DERIVED` + `REAL-DATA AUDIT` + `SIMULATED OOF`**.

## 1. Real-Dataset & Pipeline Defects Found

1. **Nested `GEOGCS` WKT bug caught & fixed:** `PT-FireProg_v2.0_L2.shp` and `L3.shp` embed `AUTHORITY["EPSG","4326"]` inside `PROJCS["WGS 84 / UTM zone 29N"...AUTHORITY["EPSG","32629"]]`. Fixed in `kairos_phase5_2/geo_io.py` with regression test (`test_utm29n_roundtrip_sanity`).
2. **PT-FireSprd source geometry defect preserved:** `PT_055_Serta_13092019/L2_55_1841` has missing polygon geometry (caught by `validate_real_events`).
3. **PT-FireSprd missing/uncertain timestamps:** `440 / 3,118` (`14.1%`) L2 polygons carry `na`/`uncertain` timestamps; `ros_i` missing `50.7%`, `ros_p` missing `49.3%`. Never fabricated.
4. **NW Europe mixed/jumped event KMLs:** **`32 / 206` (`15.5%`)** KML files contain centroid jumps `> 15 km` between successive polygons. Flagged `jump_gt15km_flag = 1` and excluded from clean progression evaluation.
5. **Grid framing clipping (`P_0`-only blind window):** Mean `18.4%` (PT) and `4.9%` (NWE) of real `P_1` extended outside the blind `P_0`-centered `32×32` grid (deliberate anti-leakage tradeoff — never peeks at `P_1` bbox!).

## 2. Scientific & Modeling Failures (All Retained Honestly)

1. **Severe In-Family Inverse Crime:** Phase 5.1 synthetic physics advantage (`0.0548` vs `0.0643`) completely reverses under hidden structural mismatch (`OOF n=28`: `T1 = 0.1474` vs `T3 = 0.0730`, `PPC cov90` collapses `0.958 → 0.566`, min `0.113`).
2. **Large Generic-Prior Area Over-Prediction on Real Fires:** `T2b` overshoots PT median area by `+165%` (`areaCov90 = 0.125` on `PT eval 2023–2024`) and NWE by `+101%` (`width = 1,958 ha`).
3. **`B0 Persistence` Beats Every Model on NW Europe:** `0.5004` vs `T1 0.4550`, `T2b 0.2807`, `T3 0.1329`, `T4 0.2341`.
4. **Zero-Shot ConvLSTM Sim-to-Real Failure:** Frozen Phase 5 ConvLSTM (`10 min` training cadence) fails badly on multi-hour real fires (`0.0821` PT eval, `0.1329` NWE, `+291%` to `+432%` area overshoot).
5. **Negative Cross-Region Area-Growth Transfer (Both Directions):** `PT → NWE R² = -3.477`; `NWE → PT R² = -1.869`.
6. **ERA5 Wind-Heading Mismatch (`51.0°` median vs PT L2 `spdir_p`) & ROS Error (`154.3%` median).**
7. **Retrospective Weather Only:** Open-Meteo ERA5 archive is reanalysis, NOT archived operational forecast with issue-time cutoff.
8. **Missing Environmental & Suppression Inputs:** No high-res fuel map, live DEM/slope, fuel-moisture observations, cloud masks, or crew/retardant histories were bundled with either archive. Consequently, **Phase 5.1 dispatch/VOI counterfactuals remain simulation-only — retrospective perimeters alone do NOT validate suppression decisions.**
9. **Geographic Non-Transferability:** European validation establishes **ZERO** evidence for Western Ghats or other continents.
10. **Compute:** Physical RTX 5050 GPU present, but PyTorch environment remains CPU-only (`2.14.1+cpu`). No new neural models were trained in Phase 5.2.
