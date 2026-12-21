# KAIROS — Consolidated Model & Dataset Status

Source-of-truth registries: [`KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`](../../KAIROS_UNIFIED_MODEL_REGISTRY_V2.json) and [`KAIROS_UNIFIED_DATASET_REGISTRY_V2.json`](../../KAIROS_UNIFIED_DATASET_REGISTRY_V2.json).

## 1. Models & Physics Components (Preserving Historical & New Verdicts)

| Family / Phase | Component | Type / Evidence Class | Checkpoint / Location | Verdict / Status | Key Limitations |
| --- | --- | --- | --- | --- | --- |
| **M1 Core ML** | `firemae` v1 | ML (`simulated-trained`) | `m1-data/ml/artifacts/firemae` | `DROPPED` | Worse than train-mean baseline (`0.2093 vs 0.1991`) |
| **M1 Core ML** | `firemae_v2` | ML (`simulated-trained`) | `m1-data/ml/artifacts/firemae_v2` | `KEPT` | Simulated-only (`MSE 0.02312`) |
| **M1 Core ML** | `data_defect` | ML (`simulated-trained`) | `m1-data/ml/artifacts/data_defect` | `PARTIAL` | Inpaint/res-mismatch kept; clean F1 trails rule |
| **M1 Core ML** | `regime_encoder` | ML (`simulated-trained`) | `m1-data/ml/artifacts/regime_encoder` | `PARTIAL` | Trails baselines on seed/true ARI & shift |
| **M1 Core ML** | `fire_np` | ML (`simulated-trained`) | `m1-data/ml/artifacts/fire_np` | `KEPT` | Marginal group conformal (`0.895`), not conditional |
| **M2 Physics/ML** | `diff_eikonal` | Physics (`physics-validated`) | `m2-physics/ml/artifacts/diff_eikonal` | `VALIDATED` | Soft-min bias documented (`-0.134..-2.005 m`) |
| **M2 Physics/ML** | `eikonal_operator` v1 / v2 | ML (`simulated-trained`) | `m2-physics/ml/artifacts/eikonal_operator*` | `PARTIAL` | `v2 MAE 3.657 m > 2.5 m` target |
| **M2 Physics/ML** | `posterior_generator_smc` | ML+SMC (`simulated-trained`) | `m2-physics/ml/artifacts/posterior_generator` | `KEPT` | Simulated-only (`IoU 0.809 vs 0.681`, `cov90 0.897`) |
| **M2 Rust (`0b62d78`)** | `rust/engine` (S5) | Physics CLI (`simulated`) | `m2-physics/rust/engine` | `INTEGRATED` | `55.113 ms` (`64×64×8`, Linux); no Cargo on Windows |
| **M2 Rust (`0b62d78`)** | `rust/planner` (S6) | Fast Planner (`simulated`) | `m2-physics/rust/planner` | `INTEGRATED` | `127.35 ms` (`32×32×8×8`, Linux); no Cargo on Windows |
| **M2 Rust (`0b62d78`)** | `rust/filter` Track B (S7–S8) | PF (`simulated`) | `m2-physics/rust/filter` | `INTEGRATED (LIMITS)` | `IoU 0.834 vs 0.797`, **arrival MAE worse `8/8` (`6.685 vs 5.990`)**, `ESS<0.1` in `77/96` |
| **M3 ML (`8d3eff9` → `e21d7f5`)** | `AlphaFire` (M8) | ML (`simulated-trained`) | `m3-decision/ml/artifacts/model_8_alphafire` | `SURVIVE` | `8d3eff9`: `0.274` · `e21d7f5`: `66.289 vs 101.291` (`44` OOD fallbacks) |
| **M3 ML (`8d3eff9` → `e21d7f5`)** | `WorldModel` (M9) | ML (`simulated-trained`) | `m3-decision/ml/artifacts/model_9_world_model` | `SURVIVE` | `e21d7f5`: `53.809 vs 101.291`; open-loop MSE drifts h2–h5 |
| **M3 ML (`8d3eff9` → `e21d7f5`)** | `Adversarial` (M10) | ML (`simulated-trained`) | `m3-decision/ml/artifacts/model_10_adversarial` | `SURVIVE` → **`KILL/MARGINAL`** | `e21d7f5`: `66.468 vs 58.729` uniform AlphaFire |
| **M3 ML (`8d3eff9` → `e21d7f5`)** | `MAPPO` (M11) | ML (`simulated-trained`) | `m3-decision/ml/artifacts/model_11_mappo` | `KILL/MARGINAL` → **`SURVIVE`** | `e21d7f5`: `61.541 vs 101.291` (comparison baseline) |
| **M3 ML (`8d3eff9` → `e21d7f5`)** | `Distilled` (S7) | ML (`simulated-trained`) | `m3-decision/ml/artifacts/distilled_policy` | `KILL/MARGINAL` → **`SURVIVE`** | `e21d7f5`: `66.438 vs 66.289` teacher |
| **Phase 3/4 Public** | `P1 EO4W`, `P2 Sen2Fire`, `P5 FPA-FOD`, `P6 ISD/GEFS` | Real (static / tabular / wx) | `experiments/public_multimodal/` | `VALIDATED (SCOPED)` | No dynamic spread validation; `P5` geo `R²=-0.188`; `GEFS` underdispersed |
| **Blackout** | 5 model families + SMC | Synthetic benchmark (`CAL01`) | `experiments/blackout/models/SHA256SUMS.txt` | `COMPLETE_BLIND_PROTECTED` | Single labelled scenario; `BLIND01/02` protected |
| **Phase 5 / 5.1** | `LR`, `LGB`, `StaticCNN`, `ConvLSTM-ens3`, `TempAttn`, `Rothermel Ens24`, `T4 Hybrid` | Synthetic 42-event (`SIMULATED`) | `experiments/phase5/models/` | `VALIDATED (IN-FAMILY)` | Inverse-crime confirmed (`OOF T1 +169%`, `PPC cov90 0.566`) |
| **Phase 5.2 Real** | Frozen `T1`, `T2b`, `T3`, `T4` vs `B0` | Real EU (`RECONSTRUCTED` / `OBSERVED`) | `experiments/phase5_2/metrics/` | **`PARTIAL / FAILED`** | `NWE`: `B0=0.500` beats all; `PT areaCov90=0.125`; cross-region `R²<0` |

## 2. Datasets & Evidence Classes
- **Real Static/Tabular/Weather:** `eo4wildfires_phase4` (`327`), `sen2fire_phase4` (`127`), `fpa_fod_v2` (`33,600`), `noaa_isd_v2_om_prevruns` (`41,515`), `noaa_gefs_multidate_p4` (`361`).
- **Real Multi-Timestep Progression (Phase 5.2, Git-ignored raw archives):** `pt_firesprd_v2` (`155` events, `3,118` L2 polys, `CC BY 4.0`, `RECONSTRUCTED`), `nwe_fire_perimeters` (`206` events, `3,501` KML polys, `CC BY 4.0`, `OBSERVED`).
- **Supplied / Simulated:** `blackout_ps1` (`CAL01` + protected `BLIND01/02`), `kairos_phase5_m2_multievent` (`42` events).
- **Probed / Blocked:** `wildfirespreadts_zenodo_8006177` (`46.1 GB`, blocked), `nasa_firms_viirs_24h` (probed), `day_of_burning_dryad_zenodo_11046212` (probed).
- **Segregated Instructional Text (`verified_evidence=false`, NO numeric training):** `wildfire_propagation_dynamics.csv` (`4,811` retained), `wildfire_simulation_instruct (1).csv` (`1,317` retained).
- **Excluded:** `wildfire_multimodal_instruct.csv` (**completely excluded**).
