# KAIROS Phase 5 — Stage 0 Baseline Inventory

Branch: `kairos/phase5-multievent-integration` (branched from `50bea398c4359d4f4d40809e6b47640d3282c052`).  
Compute tier: **CPU-only** (`torch 2.14.1+cpu`, `cuda_available=False`). Hardware RTX 5050 Laptop GPU exists but no CUDA PyTorch wheel is installed.  
Preserved remotes (untouched): `origin/main` (`27dd0bd`), `origin/kairos/integration` (`4ef4128`), `origin/kairos/rigor-gap-gates` (`50bea39`), PR #1, PR #2.

## 1. Component Status Across All Seven Layers

| Layer | Component | Path | Status | Notes / Gaps |
|---|---|---|---|---|
| **L1 — Evidence & Provenance** | `CONTRACT_v0.1.md`, `witness-validate`, provenance tags | `contracts/`, `m4-platform/` | `VALIDATED` | Needs unified multi-event `EventRecord` with explicit 3-timestamp semantics (`obs != arrival != avail`) |
| **L2 — Observation & Fusion** | `DataDefectModel`, `RegimeEncoder`, `FireMAE v2`, Phase 3/4 real-data models (`EO4W`, `Sen2Fire`), Blackout sensor reliability | `m1-data/ml/`, `experiments/public_multimodal/`, `scripts/blackout/` | `PARTIAL` | Real satellite datasets are **static** (`burned_area`/`active_fire`), not dynamic spread; Blackout sensor reliability heuristic needs multi-event stress check |
| **L3 — Hidden State Inference** | `PosteriorGenerator` + defensive SMC (`16×16`), Blackout `Model 2` (static CNN + LGB + SMC), `FireNP` | `m2-physics/ml/`, `scripts/blackout/` | `PARTIAL` | Blackout M2/M3 trained on **1** labelled scenario (`CAL01`); no temporal sequence model (ConvLSTM/Temporal Attention) evaluated across multiple events |
| **L4 — Physics Propagation** | Pure-stdlib `m2-physics/py/engine.py` (Rothermel-inspired), `DiffEikonal`, `EikonalOperatorV2`, Blackout `Model 1` hazard + SMC | `m2-physics/py/`, `m2-physics/ml/`, `scripts/blackout/` | `VALIDATED` | `engine.py` (`19/19` tests) is authoritative reality engine; `EikonalOperatorV2` remains `PARTIAL` (`3.657 m > 2.5 m`) |
| **L5 — Risk-Aware Planning** | `witness-cut` (Rust min-cut bridge), `rigor/reachability.py`, `ArrivalFields` (P20/P50/P80) | `m3-decision/`, `rigor/` | `PARTIAL` | Blackout containment used point risk + Hungarian only — not yet coupled to P20/P50/P80 arrival fields, CVaR-80, or `rigor/reachability.py` fire-arrival safety margins |
| **L6 — Info-Aware Dispatch** | `assign_units_hungarian`, `AlphaFire` (`SURVIVE`), `rigor/voi.py`, `rigor/credit.py` (exact Shapley `≤8`) | `m3-decision/`, `rigor/` | `PARTIAL` | Full 6-action space (`move\|build_line\|drop\|direct_attack\|observe\|hold`) + decision-unit VOI scouting not yet run end-to-end across multi-event CRN suite |
| **L7 — Accountability & Eval** | `rigor/ppc.py`, `rigor/conformal_posterior.py`, `rigor/sensitivity.py`, `rigor/failure_taxonomy.py`, `replay.html`, `blackout.html` | `rigor/`, `m4-platform/` | `PARTIAL` | Event-level conformal coverage, 4-way uncertainty decomposition, and master unified UI integrating Blackout + multi-event suite remain to be built |

## 2. Public & Synthetic Dataset Readiness Audit

| Dataset | License | Spatial / Temporal | Latency / Missing | Label Semantics | Supports Dynamic Spread? | Status |
|---|---|---|---|---|---|---|
| `EO4WildFires` (327 events) | `CC BY-SA 4.0` | 10–20 m S1/S2 / single post-fire | N/A; 40 missing S1 | Static EFFIS burned-area mask | **NO** (static mask) | Preserved locally |
| `Sen2Fire` (127 patches, 4 scenes) | `CC BY 4.0` | 10–20 m S2 / single scene | N/A | Static MODIS-derived active-fire mask | **NO** (static mask) | Preserved locally |
| `FPA-FOD v2` (33,600 records) | US Gov PD | Point / 1992–2024 annual | Retrospective | Final fire size (acres) | **NO** (discovery-time tabular) | Preserved locally |
| `NOAA ISD + Open-Meteo` (41,515 pairs) | PD + `CC BY 4.0` | Station point / hourly 2024 | Fixed-lead 24h | Paired weather forecast error | Context only (L2/L4) | Preserved locally |
| `NOAA GEFS v12` (361 cases) | US Gov PD | 0.5° / 6h & 24h | Operational NWP | 5-member ensemble weather | Context only (L4) | Preserved locally |
| `WildfireSpreadTS` (Zenodo `8006177`) | `CC BY 4.0` | 375 m / daily | ~3–24 h; cloud gaps | Multi-day VIIRS active-fire progression | **YES** (daily coarse) | **`BLOCKED`** (`46.1 GB` monolithic ZIP) |
| `NASA FIRMS` 24h VIIRS CSV | US Gov PD | 375 m / ~12 h | ~3 h | Point detections only (no weather/terrain/grid) | **NO** (unpaired points; HTTP `200`, `112 B` header-only at probe) | Probed only |
| `THE BLACKOUT` (`CAL01`, `BLIND01`, `BLIND02`) | Supplied synthetic | 100 m (64×64) / 10 min | 0–12 steps (0–120m); blackout dip | `burning_now`, `affected_now`, `new_3`, `new_6`, `burnable` | **YES** (synthetic; 1 labelled `CAL01`) | Preserved (`BLIND01/02` protected!) |
| **Phase 5 Multi-Event Simulated Corpus** | Repo-generated (`simulated`) | 100 m (`32×32`) / 10 min | 0–6 steps (`obs != arr != avail`); blackout dips | Exact 4 Blackout targets + `arrival_min` from `m2-physics/py/engine.py` | **YES** (simulated, multi-regime!) | **To build in Stage 1** |

## 3. Existing Interfaces That Must Not Be Broken
- `contracts/CONTRACT_v0.1.md` (frozen schema, `wind_to_deg`, `mask=0 ≠ no-fire`, 6 actions)
- `m2-physics/py/engine.py` (`init`, `step`, `run_hash`) and `m2-physics/py/physics.py`
- `m3-decision/witness_m3/assignment.py` (`DispatchTask`, `assign_units_hungarian`) and `units.py`
- `rigor/*.py` (all 8 tested modules, `10/10` passing)
- `experiments/blackout/` (all 6 checkpoints, SHA-256 manifest, 10 reports, 7 plots, 15 checkpoint predictions)
- `m4-platform/dist/replay.html`, `m4-platform/dist/blackout.html`, `m4-platform/ui/`
- `data/external_user_dataset/` (strictly reserved, untouched)
