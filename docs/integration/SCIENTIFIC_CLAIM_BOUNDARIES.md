# KAIROS — Scientific Claim Boundaries

This matrix defines the **exact** claim level permitted for every KAIROS capability on `kairos/full-project-integration`.

| Status Level | Meaning | KAIROS Components at This Level |
| --- | --- | --- |
| **Implemented** | Code exists and passes syntax/interface checks | `m2-physics/rust/{engine,planner,filter}` *(on Windows host lacking Cargo; Linux/CI verified separately)*; `m3-decision/rust/cut` |
| **Smoke-Tested** | Verified end-to-end on synthetic fixtures | 18-step E2E workflow (`17 PASS`, `1 READY` browser handoff verified live; `digest=0a4f32f14d483f8f`); `witness_validate.py` M2/M3 round-trips |
| **Trained (Simulated)** | Weights learned from synthetic simulators (`simulated-trained`) | `FireMAE v2`, `DataDefectModel`, `RegimeEncoder`, `FireNP`, `EikonalOperator v1/v2`, `PosteriorGenerator+SMC`, `AlphaFire`, `WorldModel`, `Adversarial`, `MAPPO`, `Distilled`, `THE BLACKOUT` 5 families, Phase 5 `ConvLSTM/TempAttn/StaticCNN/LR/LGB` |
| **Simulated-Validated** | Verified against in-family synthetic truth + CRN | Phase 5/5.1 42-event multi-event corpus, Rothermel parity, PPC/conformal repair, VOI & exact Shapley, M3 oracle gap (`2,000/2,000` 0 disagreements), M2 Track B S8 (`IoU` improved, **arrival MAE worse `8/8`**) |
| **Real-Data Evaluated (Scoped)** | Evaluated on real public datasets (static, tabular, weather, or reconstructed/VIIRS EU progression) | `P1 EO4Wildfires` (static), `P2 Sen2Fire` (static), `P5 FPA-FOD v2` (tabular), `P6 ISD/GEFS` (weather error), **Phase 5.2 `PT-FireSprd v2.0` (`RECONSTRUCTED`, `partial` vs B0 with `areaCov90=0.125`) & `NW Europe` (`OBSERVED` VIIRS, `failed` vs `B0=0.500`)** |
| **Real-World Validated (Operational)** | Proven for real-time operational emergency dispatch | **NONE.** Zero KAIROS components have achieved operational real-world validation. |

## Explicitly Unsupported Claims (Do NOT Make)
1. Operational `100 m / 10 min` real-time wildfire spread forecasting.
2. Archived operational weather-forecast skill (Phase 5.2 used retrospective ERA5 archive only).
3. Real-world `90%` conformal or PPC coverage guarantees (`PT eval areaCov90 = 0.125`; inverse-crime OOF `PPC cov90 = 0.566`).
4. Real-world validation of dispatch, scouting/VOI, suppression, or crew-safety decisions (no real suppression histories exist).
5. Transferability to Western Ghats or non-European tropical/subtropical biomes.
6. Any scientific or numeric use of `wildfire_propagation_dynamics.csv` or `wildfire_simulation_instruct (1).csv` (`INSTRUCTIONAL TEXT`, `verified_evidence=false`). `wildfire_multimodal_instruct.csv` is excluded completely.
