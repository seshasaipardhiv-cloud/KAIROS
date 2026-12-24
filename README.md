# KAIROS — An Evidence-Scoped Wildfire Digital Twin

**KAIROS** is an offline-capable, contract-governed research digital twin for uncertainty-aware wildfire state inference, audited physics-based propagation, risk-aware bottleneck planning, information-aware dispatch, and counterfactual accountability.

> **Current Snapshot:** Branch `fix/full-audit-remediation` (from `main`, integrating Phase 5–6, M2 Rust S5–S8 / Track B, M3 B-01..B-37 + offline vendored `witness-cut`, and M3 ML `c9366cb` / `MANIFEST.json`).
> **Unified Integration Report:** **[docs/integration/UNIFIED_INTEGRATION_REPORT.md](docs/integration/UNIFIED_INTEGRATION_REPORT.md)** · **Phase 6 Report:** **[docs/phase6/PHASE6_FINAL_GATE_REPORT.md](docs/phase6/PHASE6_FINAL_GATE_REPORT.md)** · **Submission Bundle:** **[submission/](submission/README.md)**.

## Problem Statement & Why KAIROS Is Different

Wildfire state at operationally useful fine spatial and temporal resolution is rarely directly observable. Satellite detections, SAR passes, meteorological forecasts, and station logs are incomplete, delayed, noisy, and mismatched in resolution. Treating one deterministic map as ground truth hides uncertainty and causes brittle planning.

KAIROS enforces **evidence scoping** under frozen **[contracts/CONTRACT_v0.1.md](contracts/CONTRACT_v0.1.md)**:
- Every field carries provenance (`observed`, `derived`, `forecast`, or `simulated`).
- Unobserved or cloud-masked pixels (`mask == 0`) are **never** treated as no-fire labels.
- Learned models propose, screen, or guide—they **never bypass** audited physics invariants or safety gates.
- Hidden fire state is preserved as uncertainty (`ArrivalFields.npz`: `p20_min`, `p50_min`, `p80_min`, `burn_prob`).

## Seven-Layer Architecture

See [submission/architecture/kairos_7layer_architecture.png](submission/architecture/kairos_7layer_architecture.png) and [kairos_data_inference_flow.png](submission/architecture/kairos_data_inference_flow.png):

1. **L1 Evidence & Provenance** (`m1-data/`) — `Landscape.npz`, `Weather.npz`, `Scenario.json`, `wind_to_deg`, `trust`.
2. **L2 Observation & Evidence Extraction** (`m1-data/ml/`, `scripts/public_data/`) — `Observation.json`, `DataDefectModel`, `FireMAE v2`, `SegFormerMiT`, `MultimodalFusionNet`, P6 GP/LGB.
3. **L3 Hidden Fire-State Inference** (`m2-physics/ml/`) — Defensive SMC + `PosteriorGenerator` (Model 7).
4. **L4 Physics-Based Fire Propagation** (`m2-physics/py/`, `m2-physics/rust/`, `kairos_phase5_1/fast_rothermel.py`) — Authoritative pure-stdlib engine & Rust S5 CLI (`spec/physics.md`, SplitMix64 `spec/rng.md`, `1,024/1,024` golden vectors), separate Rust S6 planner / Track B S7–S8 PF, vectorized Rothermel surrogate, `DiffEikonal`, `EikonalOperatorV2` (screening only).
5. **L5 Risk-Aware Planning** (`m3-decision/`, `rigor/reachability.py`) — Min-cut / bottleneck fireline planning, CVaR-aware objective, time-dependent reachability.
6. **L6 Information-Aware Dispatch** (`m3-decision/`, `rigor/voi.py`) — `move | build_line | drop | direct_attack | observe | hold`, VOI, `AlphaFire` / `WorldModel` / `Adversarial` (sim-trained).
7. **L7 Accountability & Evaluation** (`m4-platform/`, `rigor/`) — `witness-validate`, CRN harness, offline Canvas 2D UI, `replay.html`, twist drills, and 8 rigor modules.

## Authoritative Results Summary

| Track / Dataset | Data Type | Best Result vs Baseline | Negative / Preserved Finding |
|---|---|---|---|
| **Core M1/M2/M3 ML** | Simulated | `FireMAE v2` `MSE 0.0231`; `FireNP` `cov90 0.895`; `SMC+M7` `IoU 0.809` vs fair PF `0.681`; `AlphaFire` `J=0.274` | `FireMAE v1` `DROPPED`; `MAPPO`/`Distilled` `KILL/MARGINAL`; `EikonalV2` `PARTIAL` (`3.66 m > 2.5 m`) |
| **P1 EO4Wildfires** (`327` real events, `CC BY-SA 4.0`) | Real (static burn mask) | **`cross_attention` `PR-AUC 0.7443 ± 0.0038`** (`+0.028` vs optical-only); `moddrop` **`+0.0208`** optical-drop recovery | `gated_fusion` `0.7203 < 0.7255 early_concat` |
| **P2 Sen2Fire** (`127` real patches, `CC BY 4.0`) | Real (active-fire mask) | **`SegFormerMiT` `13ch` `PR-AUC 0.2308 ± 0.0902` (`4.08×` prev), `F1 0.3383`** vs `UNet` `0.1680 / 0.1525` | Scratch `Swin` (`0.084`) & `ConvNeXt` (`0.140`) `< UNet` |
| **P5 FPA-FOD v2** (`33,600` records, USFS PD) | Real (tabular, non-DL) | Temporal `log1p_R² = 0.114` (XGB) / `0.112` (LGB); `PR-AUC = 0.056 / 0.052` (`4×` prev) | Median beats L2 GBDT on MAE; geo holdout collapses `XGB R²=-0.188` |
| **P6 Weather v2** (`41,515` pairs, `24` stations) | Real (ISD PD + **Open-Meteo `CC BY 4.0`**) | LOSO `day1`: `rh_pct` GP **`10.27%`** vs raw `12.77%` (`-19.5%`); `wind cov90=0.899, KS=0.016` | LGB overfits unseen `temp_c` (`2.462 > 2.253`) |
| **P6 GEFS v12** (`361` cases, `3` seasons, `5` mem) | Real (NOAA PD, `eccodes`) | Verified real CRPS (`2t 2.24/2.06`, `2r 8.60/9.64`, `wind 1.17/1.24`) | Severe underdispersion (`s/s=0.13–0.35`); `2t` right-skewed cold bias |
| **Phase 5 & 5.1 Multi-Event** (`42` M2 events, CRN) | Simulated | `T4 Hybrid` `Brier 0.0502` (`8/8` wins vs `T3 ConvLSTM`); `T2b Rothermel` `0.0588` | Phase 5 heuristic replaced (`0.211 → 0.059`); `OOF` mismatch collapses physics |
| **Phase 5.2 Real Progression** (`361` EU events; `74` ERA5-eval) | Real (`PT RECONSTRUCTED`, `NWE OBSERVED`) | `PT eval 2023–24`: `T1=0.218`, `T2b=0.200` vs `B0=0.047` (`23/24` wins) | **`NWE`: `B0=0.500` beats all models**; `PT areaCov90=0.125`; cross-region `R²<0` |
| **M2 Rust S5–S8 / Track B** (`192` rows, `16×16`) | Simulated | `IoU 0.760 vs 0.743`, `Brier 0.0704 vs 0.0583`, `engine 55.1 ms`, `planner 127.4 ms` | Common `[10,50]` min window post-fix: `arrMAE 6.708 vs 6.012 m` (`qMAE 4.408 vs 4.194 m`, improved 3/8 `4×4`); `ESS<0.1` in `61/96` runs |
| **M3 Core `5cbf66e` & ML `c9366cb` (`MANIFEST.json`)** | Simulated | Oracle gap `2,000/2,000` (`0` disagreements); `AlphaFire J=62.22`, `MAPPO J=61.07`, `Distilled J=67.14` (`SURVIVE`) | `Model 9 World Model` `KILL/MARGINAL` (`J=259.78` vs `100.19`); earlier `e21d7f5` superseded by `7cb21a7`/`c9366cb` |

*Claim boundary: Static/tabular/weather datasets validate segmentation, retrospective correlation, and forecast-error modeling only. Phase 5.2 real progression tests show partial skill on fast-growing PT fires with severe overshoot (`areaCov90=0.125`) and failure vs persistence on NW Europe (`B0=0.500`). **No** operational `100 m / 10 min`, real-world dispatch/VOI, or Western Ghats validation exists.*

## Quick Start (100% Offline, CPU)

```powershell
# 1. Serve and open unified offline Master Console (includes Blackout & Replay links)
python -m http.server 8080 --bind 127.0.0.1 --directory m4-platform\dist
# Open http://127.0.0.1:8080/kairos_master.html  (also /blackout.html and /replay.html)

# 2. Validate a CONTRACT_v0.1 Trace.npz file
python m4-platform\tools\witness_validate.py m2-physics\fixtures\calm-circle\trace.npz

# 3. Run the 18-step synthetic end-to-end operational smoke test
python scripts\integration\run_e2e_operational_smoke.py

# 4. Run pure-stdlib physics reference tests (no ML deps or weights needed)
cd m2-physics; python -m unittest discover -s tests -q

# 5. Run rigor, Phase 5/5.1/5.2, and unified integration tests
python -m pytest -q rigor\tests\test_rigor.py kairos_phase5\tests\test_phase5.py kairos_phase5_1\tests\test_phase5_1.py kairos_phase5_2\tests\test_phase5_2.py tests\integration\test_unified_integration.py
```

## Key Documentation & Submission Artifacts

- **Unified Full-Project Integration:** [docs/integration/UNIFIED_INTEGRATION_REPORT.md](docs/integration/UNIFIED_INTEGRATION_REPORT.md) | [CONTRIBUTION_INVENTORY.md](docs/integration/CONTRIBUTION_INVENTORY.md) | [ARCHITECTURE_AND_CONTRACT_MAP.md](docs/integration/ARCHITECTURE_AND_CONTRACT_MAP.md) | [MODEL_AND_DATASET_STATUS.md](docs/integration/MODEL_AND_DATASET_STATUS.md) | [CONFLICT_RESOLUTION_LOG.md](docs/integration/CONFLICT_RESOLUTION_LOG.md) | [END_TO_END_VALIDATION.md](docs/integration/END_TO_END_VALIDATION.md)
- **Phase 5.2 Real-Event Validation:** [docs/phase5_2/PHASE5_2_COMPLETION_REPORT.md](docs/phase5_2/PHASE5_2_COMPLETION_REPORT.md)
- **Phase 5.1 Reliability & Closure:** [docs/phase5_1/PHASE5_1_COMPLETION_REPORT.md](docs/phase5_1/PHASE5_1_COMPLETION_REPORT.md)

- **Submission Overview:** [submission/README.md](submission/README.md)
- **Research Paper:** [submission/paper/KAIROS_RESEARCH_PAPER.md](submission/paper/KAIROS_RESEARCH_PAPER.md) (+ `.pdf`)
- **Final Presentation:** [submission/presentation/KAIROS_FINAL_PRESENTATION.pptx](submission/presentation/KAIROS_FINAL_PRESENTATION.pptx) (+ `.pdf`)
- **Results & Contributions:** [submission/FINAL_RESULTS_AND_CONTRIBUTIONS.md](submission/FINAL_RESULTS_AND_CONTRIBUTIONS.md)
- **Demo Walkthrough:** [submission/demo/DEMO_WALKTHROUGH.md](submission/demo/DEMO_WALKTHROUGH.md)
- **Reproducibility & Attribution:** [submission/REPRODUCIBILITY_GUIDE.md](submission/REPRODUCIBILITY_GUIDE.md) | [submission/DATA_AND_MODEL_ATTRIBUTION.md](submission/DATA_AND_MODEL_ATTRIBUTION.md)
- **Limitations & Responsible Use:** [submission/KNOWN_LIMITATIONS.md](submission/KNOWN_LIMITATIONS.md)
- **Rigor & Gap Gates:** [docs/rigor/KAIROS_RIGOR_AND_GAP_GATE_REPORT.md](docs/rigor/KAIROS_RIGOR_AND_GAP_GATE_REPORT.md)

## Repository Layout

| Path | Contents |
|---|---|
| `contracts/` | Frozen `CONTRACT_v0.1.md` |
| `m1-data/` | Data pipeline, provenance, trust, core ML (`FireMAE v2`, `FireNP`, `DataDefect`, `RegimeEncoder`) |
| `m2-physics/` | Authoritative pure-stdlib physics engine, RNG spec, `DiffEikonal`, `EikonalOperatorV2`, `PosteriorGen+SMC` |
| `m3-decision/` | Bottleneck/min-cut planner, `contract_v01.py`, dispatch ML (`AlphaFire`, `WorldModel`, etc.) |
| `m4-platform/` | `witness-validate`, CRN harness, Canvas 2D UI, `dist/replay.html`, twist drills |
| `rigor/` | 8 rigor modules (`ppc`, `credit`, `conformal_posterior`, `sensitivity`, `voi`, `scenario_grammar`, `reachability`, `failure_taxonomy`) |
| `scripts/public_data/` | Reproducible Phase 3 & Phase 4 data, training, and GEFS decoding scripts |
| `experiments/public_multimodal/` | Frozen Phase 3 & Phase 4 metrics, configs, plots, and local `.pt` checkpoints |
| `kairos_phase5/`, `kairos_phase5_1/`, `kairos_phase5_2/` | Unified L1–L7 contract, multi-event corpus, Rothermel surrogate, segregated instruction layer, real-event geo I/O, scale bridge & inverse-crime audit |
| `scripts/integration/`, `tests/integration/` | 18-step synthetic E2E operational smoke workflow & unified cross-module pytest suite |
| `docs/integration/` | Complete 6-document full-project integration package |
| `data/public/`, `data/real_progression/` | Raw/processed real public & Zenodo progression datasets (Git-ignored; see manifests & scripts) |
| `data/external_user_dataset/` | Reserved untouched external holdout directory |
| `submission/` | Complete final submission package |

## Known Limitations and Attribution Disclaimer

KAIROS is a **research prototype**, not certified for operational emergency dispatch or safety-critical firefighting. Real public datasets retain their original licenses: **Sen2Fire (`CC BY 4.0`)**, **EO4WildFires (`CC BY-SA 4.0`)**, **Open-Meteo Previous Runs (`CC BY 4.0`, attribution required)**, **USDA FPA-FOD / NOAA ISD / NOAA GEFS (US Gov Public Domain)**. See [submission/DATA_AND_MODEL_ATTRIBUTION.md](submission/DATA_AND_MODEL_ATTRIBUTION.md).
