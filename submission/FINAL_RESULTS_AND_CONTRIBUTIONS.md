# KAIROS — Final Results and Principal Contributions

> **Frozen Snapshot:** Branch `kairos/rigor-gap-gates` (`@ 4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`). Source of truth: [consolidated_experiment_ledger.json](results/consolidated_experiment_ledger.json) and [consolidated_experiment_ledger.csv](results/consolidated_experiment_ledger.csv).

## 1. Principal Contributions Matrix

| Area | Implemented | Repository Path | Evidence | Incomplete / Cannot Claim |
|---|---|---|---|---|
| **Evidence-Scoped Observation Architecture** | Frozen `CONTRACT_v0.1`, provenance tags (`observed/derived/forecast/simulated`), `mask=0 ≠ no-fire`, `wind_to_deg`, trust modulation | `contracts/`, `m1-data/` | Cross-module `witness-validate` passing; M2/M3 RNG `1,024/1,024` aligned | No live operational telemetry feeds |
| **Scale-Bridge Hidden-State Inference** | `PosteriorGenerator` (Model 7) + defensive-mixture SMC (`smc.py`), `ArrivalFields.npz` uncertainty quantiles | `m2-physics/ml/` | Beats fair-prior PF: IoU `0.8092` vs `0.6809`, MAE `0.0677` vs `0.1636`, `cov90=0.8965` | Simulated-trained only; no real arrival-time ground truth |
| **Audited Dual-Engine Fire Propagation** | Pure-stdlib `engine.py` (`spec/physics.md`, `spec/rng.md`) + `DiffEikonal` + `EikonalOperatorV2` (`32.05×` Dijkstra) | `m2-physics/py/`, `m2-physics/ml/` | `19/19` engine tests; `DiffEikonal` grad rel err `6.0e-05`; v2 MAE `3.657 m` (`-58.7%` vs v1) | v2 exceeds `2.5 m` screening target; physics remains authoritative |
| **Posterior-Aware Bottleneck Planning** | Min-cut/bottleneck fireline placement, arrival uncertainty, CVaR-aware planning, time-dependent reachability | `m3-decision/`, `rigor/reachability.py` | `57` M3 core tests recorded; Bellman-Ford reachability parity | Rust `witness-cut` binary requires local cargo toolchain |
| **Information-Aware Dispatch** | `move/build_line/drop/direct_attack/observe/hold`, VOI, congestion pricing, ML dispatch baselines | `m3-decision/`, `m3-decision/ml/`, `rigor/voi.py` | `AlphaFire` (`mean_J=0.274`), `WorldModel` (`0.503`), `Adversarial` `SURVIVE`; `MAPPO`/`Distilled` `KILL/MARGINAL` | Simulated-trained only; no real response effectiveness claim |
| **Counterfactual Accountability** | Exact Shapley (`≤8` units) / CRN LOO credit, 5-class failure taxonomy | `rigor/credit.py`, `rigor/failure_taxonomy.py` | Efficiency residual `0.0`, dummy credit `0.0`, CRN oracle luck separation | Requires counterfactual simulator runs |
| **Rigor & Uncertainty Evaluation** | All 8 rigor modules + N1–N5 gap-gate audit (`N2 KILL` at `19.97 ms ≤ 40.0 ms`) | `rigor/`, `docs/rigor/` | `10/10` unit tests passing; pre-registered kill criteria | N1/N4 blocked on absent real progression/suppression logs |
| **Real-Data Satellite & Weather Experiments** | Phase 3 & 4 real-data pipelines: Sen2Fire (`127`), EO4W (`327`), FPA-FOD v2 (`33.6k`), P6 Weather v2 (`41.5k`), GEFS (`361`) | `scripts/public_data/`, `experiments/public_multimodal/` | `53/53` Phase 4 + `7/7` Phase 3 `.pt` SHA-256 verified | Bounded subsets; CPU-only scratch training; no spread validation |
| **Reproducible Research Infrastructure** | `witness-validate`, CRN harness, offline Canvas UI, `replay.html`, twist drills, 8-sheet catalog, manifests | `m4-platform/`, `data/public/manifests/`, `submission/` | `89` checkpoints hashed in `checkpoint_manifest.csv`; `0` secret hits | CUDA wheel & full-archive GPU runs deferred |

## 2. Authoritative Best-Result Table (Including Negative Findings)

| Track / Dataset | Best Completed Model / Baseline | Key Held-Out Metric | Negative / Preserved Finding |
|---|---|---|---|
| **M1 Core ML (sim)** | `FireMAE v2` (`KEPT`), `FireNP` (`KEPT`) | `6-phys MSE 0.02312` vs `0.23177`; `K=16 MAE 0.1635, cov90 0.8950` | `FireMAE v1` **`DROPPED`** (`0.2093 > 0.1991`) |
| **M2 Core ML/Physics** | `DiffEikonal` (`VALIDATED`), `PosteriorGen+SMC` (`KEPT`) | Grad err `6.0e-05`; IoU **`0.8092`** vs fair PF `0.6809` | `EikonalOperatorV2` `PARTIAL` (`3.657 m > 2.5 m`) |
| **M3 Dispatch ML (sim)** | `AlphaFire` (`SURVIVE`) | `mean_J = 0.2736` vs heuristic `22.7541` (`viol=0`) | `MAPPO` (`47.29`) & `Distilled` (`25.01`) **`KILL/MARGINAL`** |
| **P1 EO4Wildfires (`327` events)** | `MultimodalFusionNet cross_attention` (3 seeds) | **`PR-AUC 0.7443 ± 0.0038`**, `ROC 0.7580`, `F1 0.7208` | `gated_fusion` `0.7203 < 0.7255 early_concat` |
| **P1 Missing-Modality (`H5`)** | `cross_attn_moddrop` (`p=0.25`) | Optical-dropped `PR 0.7019` vs `0.6811` (**`+0.0208`**) | Clean trade-off: `0.7443 → 0.7272` (`-0.0171`) |
| **P2 Sen2Fire (`127` patches)** | `SegFormerMiT` (`13ch`, 3 seeds) | **`PR-AUC 0.2308 ± 0.0902` (`4.08×` prev), `F1 0.3383`, `Brier 0.0837`** | `swin_tiny_seg` `0.0838` & `convnext` `0.1405` **`< UNet 0.1680`** |
| **P5 FPA-FOD v2 (`33.6k` non-DL)** | `XGBoost / LightGBM` (temporal `2021–2024`) | `log1p_R² 0.114/0.112`, `PR-AUC 0.0558/0.0522` (`4×` prev) | Median beats L2 GBDT on MAE; geo holdout collapses `XGB R²=-0.188` |
| **P6 Weather v2 (`41.5k` pairs)** | `GP residual` (24-station LOSO `day1`) | `rh_pct 10.27%` vs raw `12.77%` (`-19.5%`); `wind cov90=0.899` | LGB overfits unseen `temp_c` (`2.462 > 2.253`) & undercovers |
| **P6 GEFS v12 (`361` cases)** | 5-member `eccodes` verification (`f006/f024`) | `CRPS`: `2t 2.24/2.06`, `2r 8.60/9.64`, `wind 1.17/1.24` | Severe underdispersion (`s/s=0.13–0.35`); **`2t` right-skewed cold bias**, `2r/wind` U-shaped |

## 3. Data Reconciliation & Corrections

1. **Sen2Fire `56 + 72` vs `127` unique patches:** Proven exactly in [sen2fire_reconciliation.json](manifests/sen2fire_reconciliation.json). `smoke_manifest.json` (`4`) + `pilot52_manifest.json` (`52`) = `56` unique; `phase4_expand_manifest.json` (`72`) independently re-selected **`scene4/scene_4_patch_15_12.npz`** (reused as `cached`, zero duplicate written). `4 + 52 + 72 − 1 = 127`.
2. **GEFS Rank Histograms:** Corrected earlier oversimplification that all three variables were simply symmetric U-shaped:
   - **`2t` (`f006`: `[12,2,4,3,3,40]`, `bias=-1.52 °C`):** Right-skewed cold forecast bias + underdispersion.
   - **`2r` (`f006`: `[27,1,3,5,4,24]`) & `wind_ms` (`f006`: `[28,7,2,2,2,24]`):** Nearly symmetric U-shaped underdispersion.
3. **Phase 3 `P1_EO4WILDFIRES_MULTIMODAL_REPORT.md`:** Corrected `Params` (`117,793–119,953`) and `Brier` (`0.227–0.486`) to match `metrics.json`.
4. **Claim Boundary:** Real public datasets validate **observation segmentation, retrospective size correlation, and weather error modeling ONLY** — they do **NOT** establish real-world dynamic fine-grid fire-spread forecasting or field deployment effectiveness.
