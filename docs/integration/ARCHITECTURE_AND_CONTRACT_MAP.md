# KAIROS — Unified Seven-Layer Architecture & Contract Map

```mermaid
flowchart TD
    L1["L1 Evidence & Provenance\n(m1-data, event_contract, real_event_contract, segregated 2-CSV text)"]
    L2["L2 Observation & Quality\n(DataDefectModel, FireMAE v2, SegFormerMiT, FusionNet, causal 3-ts filter)"]
    L3["L3 Hidden Fine-Scale State Inference\n(PosteriorGen+SMC, M2 Rust Track B PF, PPC, conformal, scale_bridge)"]
    L4["L4 Physics & Propagation\n(Auth: m2-physics/py + rust/engine | Planner: fast_rothermel + rust/planner | DiffEikonal / EikonalV2 | ConvLSTM / Hybrid)"]
    L5["L5 Risk-Aware Planning\n(m3-decision/rust/cut + Julia oracle, CVaR-80, rigor/reachability)"]
    L6["L6 Information-Aware Dispatch\n(Hungarian assignment, 6-verb actions, replan.py, VOI scout, AlphaFire / WorldModel)"]
    L7["L7 Evaluation & Accountability\n(witness-validate, CRN harness, Shapley, 10-mode taxonomy, inverse-crime audit, kairos_master.html)"]
    L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7
    L6 -. delayed packet / replan loop .-> L2
```

## Layer-by-Layer Contract & Separation Rules

| Layer | Canonical Modules / Artifacts | Key Contract Invariants | Evidence Classes Allowed |
| --- | --- | --- | --- |
| **L1 — Evidence & Provenance** | `contracts/CONTRACT_v0.1.md`, `m1-data/`, `kairos_phase5/event_contract.py`, `kairos_phase5_2/real_event_contract.py`, `kairos_phase5_1/instruction_layer.py` | Frozen grid (`rows, cols, cell_m, dt_min`), `row 0 = north`, `wind_to_deg = (from+180) % 360`, `obs <= arr <= avail`, `BLIND01/02` have `ground_truth_available=False`, `wildfire_multimodal_instruct.csv` excluded | `OBSERVED`, `RECONSTRUCTED`, `DERIVED`, `FORECAST`, `SIMULATED`, `INSTRUCTIONAL TEXT` (quarantined) |
| **L2 — Observation Processing** | `m1-data/ml/`, `scripts/public_data/`, `kairos_phase5/multievent_corpus.py`, `kairos_phase5_2/geo_io.py` | Unobserved/cloud-masked (`mask==0`) is **never** no-fire; future packets strictly excluded by `availability_time_min <= cutoff_min`; native CRS/scale preserved | `OBSERVED`, `RECONSTRUCTED`, `DERIVED`, `SIMULATED` |
| **L3 — Latent State Inference** | `m2-physics/ml/`, `m2-physics/rust/filter/`, `kairos_phase5_2/scale_bridge.py`, `rigor/{ppc,conformal_posterior}.py` | Fine-grid state remains latent when unobserved; delayed packets keep acquisition-time mask through delivery resampling; `p20 <= p50 <= p80`; group/event-level conformal reported honestly | `DERIVED`, `SIMULATED` |
| **L4 — Physics & Propagation** | **Authoritative:** `m2-physics/py/engine.py`, `m2-physics/rust/engine/` · **Fast Planner:** `kairos_phase5_1/fast_rothermel.py`, `m2-physics/rust/planner/` · **Learned / Hybrid:** `DiffEikonal`, `EikonalOperatorV2`, `ConvLSTM4Head`, `T4 Hybrid` | **Strict separation** between authoritative reality engine (true weather) and planner/ML/hybrid (forecast weather only); SplitMix64 `1,024/1,024` golden vectors match across Python, Rust, and M3 | `SIMULATED`, `DERIVED`, `FORECAST` (retrospective ERA5 clearly labeled) |
| **L5 — Risk-Aware Planning** | `m3-decision/rust/cut/`, `m3-decision/julia/oracle/`, `m3-decision/witness_m3/{cut_bridge,safety}.py`, `rigor/reachability.py` | Min-cut closes diagonals without bulldozing assets; active-fire edge uses unburned-side `p20` (`B-01`); `unit_arrival + safety_margin < fire_arrival`; fail-closed on `NaN`/`-inf` | `DERIVED`, `SIMULATED` |
| **L6 — Information-Aware Dispatch** | `m3-decision/witness_m3/{assignment,observe,replan,policy,units}.py`, `m3-decision/ml/`, `kairos_phase5/dispatch_engine.py`, `rigor/voi.py` | 6-verb contract (`move`, `build_line`, `drop`, `direct_attack`, `observe`, `hold`); `max_move_cells_per_step` (no teleportation); `ReservationTable` prevents collisions; learned policies never bypass safety gates | `SIMULATED`, `DERIVED` |
| **L7 — Evaluation & Accountability** | `m4-platform/witness_platform/contracts/validators.py`, `m4-platform/tools/witness_validate.py`, `rigor/{credit,failure_taxonomy,sensitivity}.py`, `kairos_phase5_2/inverse_crime_audit.py`, `m4-platform/dist/kairos_master.html` | `run_hash = sha256(state_t_le + arrival_min_le)`; CRN paired analysis; event-level bootstrap CIs; exact Shapley efficiency residual; zero external runtime requests | All 6 badges strictly separated; **no** dashboard-wide "real-validated" claim |

## Cross-Module Contract Verification
- **RNG:** `m2-physics/py/rng.py` == `m3-decision/witness_m3/contract_v01.py` (`1,024/1,024` golden vectors, e.g., `noise(42, 1, 2, 3) = 7251016025068861108`).
- **Trace & Metrics:** M2 `Trace.npz` (`bytes` metadata) and M3 `Trace.npz` / `Metrics.json` pass `m4-platform/tools/witness_validate.py`.
- **CRS & Scale:** `PT-FireSprd v2.0` (`EPSG:32629` UTM 29N) and `NW Europe` (`EPSG:4326`) parsed natively with Snyder inverse TM and evaluated at adaptive blind `P_0`-centered scale (`sub_n` quadrature).
- **Dashboard & Offline Paths:** Unified entry at `m4-platform/dist/kairos_master.html`, reading `phase5_master_data.json`, `phase5_1_data.json`, `phase5_2_data.json`, and `integration_data.json`, with preserved links to `blackout.html` and `replay.html`.
