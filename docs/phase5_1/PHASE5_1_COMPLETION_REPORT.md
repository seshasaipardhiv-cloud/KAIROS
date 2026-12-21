# KAIROS Phase 5.1 — Completion Report (Reliability, Evidence & Closed-Loop Readiness)

**Date:** `2026-12-21` | **Branch:** `kairos/phase5-reliability-closure` (branched from `762c5258483942b2ff4c95dc3c4f61096133103f`) | **Compute:** CPU-only (`torch 2.14.1+cpu`; physical RTX 5050 Laptop GPU present but PyTorch CPU-only — zero GPU training claimed).  
**Evidence Labels Used Throughout:** `OBSERVED` | `DERIVED` | `FORECAST` | `SIMULATED` | `INSTRUCTIONAL TEXT (UNVERIFIED)`.  
**Remote Action:** Local commits only — **NOT pushed**, `main`, PR #1, and PR #2 untouched.

---

## 1. Executive Summary of Phase 5.1 Findings

Phase 5.1 made KAIROS **substantially more honest, auditable, and mathematically sound** without adding gratuitous neural networks or overwriting historical Phase 5 outputs:

1. **Major Scientific Reversal (Fair 4-Track Physics vs Learning):** Under equal forecast-weather evidence, BOTH the authoritative untouched `m2-physics/py/engine.py` (**Track 1**: `eval Brier = 0.05475`, arrival MAE `11.09 min`) and the exact vectorized Rothermel-matched `M=24` ensemble (**Track 2b**: `eval = 0.05875`, **`stress = 0.05300`**, `0.0 m/min` kernel error) **outperform** the reused Phase 5 ConvLSTM-ens3 (**Track 3**: `eval = 0.06438`, `stress = 0.09224`). Phase 5 selected `alpha_dl = 1.0` solely because its legacy heuristic planner scored `0.21053` (worse than predicting a constant train prevalence baseline at `0.13614`). A **val-only per-head hybrid (Track 4)** (`burning=0.4, affected=0.8, +30m=0.3, +60m=0.1`) significantly beats BOTH standalone physics and standalone learning (**`eval = 0.05022`**, `CI [0.04338, 0.05887]`, `8/8` event wins vs ConvLSTM).
2. **Severe Underdispersion & Conformal Width Repaired:** Real multi-source `M=24` ensemble members raised `eval` PPC `cov90` from **`0.1479 → 0.9584`** (KS `p = 0.0226 → 0.4244`, slightly overdispersed at `spread/skill = 1.7332`; shifted `stress = 0.8332`). Separating `eval` vs `stress` and replacing the heuristic cut `max_norm` conformal mean width by **`54%`** (`625.8 → 286.5 min` on `eval`, `100%` simultaneous coverage); `q95_norm` drops to **`149.9 min` (`eval`)** and **`71.3 min` (`stress`)**. Event-level FNR binary conformal fixes legacy correlated-pixel under-coverage (`miss_rate = 0.1355` → `1.000` event-FNR satisfaction on `eval n=8`, `stress n=1` caveat noted).
3. **Honest Negative Result on Multi-Step Closed-Loop VOI:** In a genuine 5-replan closed-loop cycle (`t = 6, 10, 14, 18, 22`) with travel, comms latency, and sortie cost (`0.25 J`/sortie), **all 4 scouting policies yielded negative net VOI** on `eval` (`-0.89` to `-3.13 J`) and `stress` (`-1.25 J`). However, the theoretical ranking held cleanly, and `RiskAware_DecisionUnit_VOI` was the **only** scouting policy to cut raw burned area below `No_Observation` (`656.0` vs `656.4 ha`), while `PerfectInfo_Oracle` achieved **`+87.09 J` (`CI [+4.30, +184.17]`)** — proving synoptic weather-forecast error (not local thermal pixels) dominates operational regret!
4. **Expanded Multi-Event Exact Shapley (8 Eval Events, 512 M2 Rollouts):** Exact `efficiency_residual = 0.0` across ALL 8 events. Revealed genuine negative marginal contributions (`U4` negative on `5/8`, `U2` on `2/8`, `U1` on `1/8`), synergy (`U2 × U3 = +1.62 J`), and redundancy (`U3 × U5 = -1.46 J`).
5. **7 Real Bugs Fixed** (including `event_contract.py[:2000]` cap, zero exact-cutoff `obs_mask` latency blind spot, `sens_wx` unperturbed weather bug, `burned_ha` counting `state==3` line cells, broken legacy fast planner, 2 regex false positives, and pooled-pixel conformal). See [`PHASE5_1_FAILURE_AND_LIMITATIONS.md`](PHASE5_1_FAILURE_AND_LIMITATIONS.md).
6. **Two Supplied Instruction CSVs Audited & Segregated (`INSTRUCTIONAL TEXT`):** All `10,000` rows (`66.3 MB`) audited read-only with SHA-256 identity preserved (`6,128` retained safe, `2,845` quarantined, `1,027` excluded; `120` excerpts in `filtered_instruction_corpus.jsonl`). Hard runtime guard blocks any non-instructional provenance tag or `verified_evidence=True`. Raw CSVs and personal paths are NOT committed to Git.
7. **Real-World Dynamic Data Alternatives Probed (Live Zenodo API):** Identified `PT-FireSprd v2.0` (`16279793`, `240.2 MB`, `cc-by-4.0`, `155` reconstructed fires — `192×` smaller than blocked `46.1 GB` `WildfireSpreadTS`), `NW Europe Fire Progression Polygons` (`7019770`, `2.11 MB`, `cc-by-4.0`, verified `<TimeSpan>` KML polygons), and `Day of burning` (`11046212`, `12.49 MB`, `cc-zero`, tabular daily area only).

---

## 2. Final Scientific Claim Review (All 10 Mandatory Questions)

1. **What has been validated using real observations?** Static fire/burned-area segmentation (`EO4WildFires`, `Sen2Fire`), retrospective final fire-size tabular prediction (`FPA-FOD v2`), and weather forecast-error verification (`NOAA ISD v2`, `GEFS v12`) from Phase 4 — **NOT** dynamic multi-timestep fire-spread forecasting.
2. **What has only been validated within synthetic simulations?** Everything in `THE BLACKOUT` (`CAL01` + protected `BLIND01`/`BLIND02`), the 42-event Phase 5 `m2-physics` corpus, all 4-track comparisons, PPC/conformal arrival intervals, multi-step VOI, exact Shapley credit, and operational dispatch safety gates (`SIMULATED EVIDENCE ONLY`).
3. **Which models have actually been trained, and on what data?** No new neural models were trained in Phase 5.1; all 8 existing Phase 5 checkpoints (`convlstm_4head`, `best_dl_ensemble_seed{42,102,202}`, `temp_attn_cnn_4head`, `static_cnn_4head`, `logistic_baseline`, `lightgbm_baseline`) trained on the 20 synthetic `m2-physics` train events were SHA-256 verified and reused directly. Phase 5.1 added zero-parameter exact vectorized Rothermel physics (`fast_rothermel.py`) and a non-ML lexical instruction retriever (`instruction_layer.py`).
4. **Does the learned predictor outperform the physics predictor under equal evidence?** **NO** on overall 4-head Brier (`ConvLSTM-ens3 = 0.06438` vs `Track 1 M2 = 0.05475` and `Track 2b Rothermel = 0.05875`; `stress = 0.09224` vs `0.05300`). It **does** outperform physics specifically on `R3_shrub_drought` (`0.06634` vs `0.07998` T1) and `affected_now` state inference (`per-head alpha_dl = 0.8`), making the **hybrid (`0.05022`)** strictly best.
5. **Are posterior uncertainty intervals calibrated?** **Substantially improved, but NOT sharply calibrated across regimes.** On `eval`, `all_sources_m24` achieves `0.9584` 90% coverage (slightly *overdispersed*, `spread/skill = 1.7332`), while on shifted `stress` it drops to `0.8332` (`ST_01_R2 = 0.7423`). Conformal `B_rothermel_max_norm` reaches `1.000` simultaneous coverage at `286.5 min` (`eval`) and `136.2 min` (`stress`); `q95_norm` gives `1.000` ≥95%-cell coverage at `149.9 min` / `71.3 min`. No real-world guarantee holds under arbitrary domain shift.
6. **Does repeated scouting produce measurable decision improvement?** **NO net improvement** after realistic `0.25 J`/sortie cost (`-0.89` to `-3.13 J` on `eval`, `-1.25 J` on `stress`). Gross burned-area gain for `RiskAware_DecisionUnit_VOI` was only `0.4 ha` (`+0.36 J` gross) because synoptic wind-forecast error — not local 5×5 thermal pixels — dominates regret (`Oracle = +87.09 J`).
7. **Are dispatch improvements statistically and operationally meaningful?** Hard reachability gates produced **`0` safety violations** across all `72` closed-loop runs. Ground crews (`U3` engine `+7.14 J`, `U5` crew `+6.73 J`) provide statistically significant positive Shapley credit across 8 events, while `U4` air-drop shows negative φ on `5/8` events. `suppression_eff` (`0.5× → 1.0×`: `55.7 J` swing) and `unit_speed` (`0.6× → 1.5×`: `29.3 J` swing) dominate operational leverage.
8. **Have the two instruction datasets been audited and safely integrated?** **YES.** All `10,000` rows audited read-only with SHA-256 checksums, false-positive-corrected defect counts, quality CSV ledger (`1.83 MB`), curated 120-excerpt JSONL (`200.2 KB`), and load-time runtime guard in `SafeInstructionRetriever` (`verified_evidence = False`, `numeric_training_allowed = False`).
9. **What prevents KAIROS from making reliable real-world 100 m fire-state claims?** (a) Zero ingested real multi-timestep fire-progression benchmark, (b) cadence mismatch (`10 min` sim vs hours–daily satellite overpasses), (c) missing real-time wind downscaling, fuel moisture, cloud/smoke occlusion calibration, and operational suppression logs, and (d) simplified Rothermel physics lacking real crown transition and validated spotting.
10. **What is the next highest-value unresolved technical problem?** **Ingesting `PT-FireSprd v2.0` (`240.2 MB`, `cc-by-4.0`) and `NW Europe KML` (`2.11 MB`, `cc-by-4.0`) into a scale-appropriate overpass-aligned real-world progression evaluator**, paired with **ensemble synoptic wind-shift forecasting** (since wind-forecast error drives both the `+87.1 J` oracle gap and the `0.833` stress PPC dip).

---

## 3. Verification Summary (Exact Totals)

- **Pytest (`rigor/tests/test_rigor.py`, `kairos_phase5/tests/test_phase5.py`, `kairos_phase5_1/tests/test_phase5_1.py`):** **`31 passed`**, `0 failed`, `0 skipped`, `0 warnings` (`40.48 s`).
- **Unittest (`m2-physics/tests`):** **`19 passed`**, `0 failed`, `0 skipped` (`0.037 s`).
- **Checkpoint Integrity:** All `8/8` Phase 5 checkpoints verified against `experiments/phase5/models/SHA256SUMS.txt`.
- **Dashboard JS Syntax:** `node --check` extracted inline script from `m4-platform/dist/kairos_master.html` → exit code **`0`**.
- **Browser Verification (`http://127.0.0.1:8080/kairos_master.html`):** Verified offline with **`0` external requests, `0` failed requests, `0` console errors**; disclosure banner, 5 evidence badges, canvas map, trio comparison view, policy overlay, all `11` tables (non-empty, zero `loading`/`undefined`), purple-bordered `INSTRUCTIONAL TEXT` section with 6 excerpt cards, and navigation link to `blackout.html` all passed.
- **Secret & Personal-Path Scan:** `0` secrets, `0` personal paths in any committed report, JSON, CSV, HTML, JSONL, or code (only the regex detector literal `"WhatsAppDesktop"` inside `audit_instruction_datasets.py`).

---

## 4. Complete Deliverable Inventory

- **Reports (`docs/phase5_1/`):**
  1. `PHASE5_1_COMPLETION_REPORT.md` *(this file)*
  2. `PHASE5_1_FAILURE_AND_LIMITATIONS.md`
  3. `INSTRUCTION_DATASET_AUDIT.md`
  4. `PHYSICS_LEARNING_COMPARISON.md`
  5. `POSTERIOR_RELIABILITY_REPORT.md`
  6. `CLOSED_LOOP_VOI_REPORT.md`
  7. `REAL_WORLD_EVIDENCE_GAP_REPORT.md`
  8. `PHASE5_1_MODEL_CARD_ADDENDUM.md`
  9. `PHASE5_1_REPRODUCIBILITY.md`
- **Code & Tests:** `kairos_phase5_1/{__init__,fast_rothermel,instruction_layer}.py`, `kairos_phase5_1/tests/test_phase5_1.py`, `scripts/phase5_1/{audit_instruction_datasets,probe_zenodo,run_reliability_and_physics,run_closed_loop_voi_and_shapley,generate_phase5_1_plots,build_phase5_1_dashboard_data}.py`, plus targeted fixes in `kairos_phase5/event_contract.py` and `kairos_phase5/multievent_corpus.py`.
- **Metrics, Corpus & Plots (`experiments/phase5_1/`):** `instruction_dataset_audit.json`, `instruction_dataset_quality.csv`, `filtered_instruction_corpus.jsonl`, `reliability_and_physics.json`, `physics_learning_4track_per_event.csv`, `ppc_per_event_m24.csv`, `ppc_per_event_calibrated_m24.csv`, `closed_loop_voi_and_shapley.json`, `closed_loop_voi_per_event.csv`, `real_world_dataset_probe.json`, `real_progression_inspected.json`, and 5 PNG plots under `plots/`.
- **Registries & Dashboard:** Updated `KAIROS_UNIFIED_DATASET_REGISTRY_V2.json`, `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`, `m4-platform/dist/kairos_master.html`, and `m4-platform/dist/phase5_1_data.json`.
