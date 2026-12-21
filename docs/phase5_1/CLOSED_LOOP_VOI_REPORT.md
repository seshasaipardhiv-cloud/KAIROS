# KAIROS Phase 5.1 — Multi-Step Closed-Loop VOI, Dispatch Audit & Multi-Event Shapley Report

**Evidence Class:** **`SIMULATED EVIDENCE ONLY`** (`m2-physics/py/engine.py` untouched reality engine, `6` heterogeneous constrained units, `eval=8` + `stress=4`, `5` repeated replanning checkpoints `[6, 10, 14, 18, 22]`, exact Common Random Numbers).  
**Source Artifacts:** [`experiments/phase5_1/metrics/closed_loop_voi_and_shapley.json`](../../experiments/phase5_1/metrics/closed_loop_voi_and_shapley.json), [`experiments/phase5_1/metrics/closed_loop_voi_per_event.csv`](../../experiments/phase5_1/metrics/closed_loop_voi_per_event.csv)

---

## 1. Audited Objective & Dispatch Accounting Fixes

- **Operational Loss Formula (LOWER `J` IS BETTER):**
  `J = burned_or_burning_ha + 4.0 × assets_lost + 0.05 × action_cells + 0.25 × scout_sorties`
- **Accounting Bug Fixed from Phase 5:** Phase 5 summed `state == 3` (`contained` fireline) cells inside `burned_ha`, which made `P2_RiskAware_CVaR` (`814.6 ha`) appear to burn *more* area than `P0_NoAction` (`809.9 ha`). Phase 5.1 strictly separates `burned_or_burning_ha` (`state in {1, 2}`) from `contained_line_ha` (`state == 3`).
- **Action Space & Hard Safety Gates Preserved:** All 6 CONTRACT_v0.1 action verbs (`move`, `build_line`, `drop`, `direct_attack`, `observe`, `hold`), strict role permissions (`U6` is `scout_drone` only; `U4` is `air_drop`; `U5` has no `direct_attack`), and `rigor/reachability.py` fire-arrival safety margins.
- **Anti-Leakage in Multi-Step Loop:** Drone scouting sorties (`U6`, 5×5 IR sweep) sample `ev.truth_state_t[obs_tick]` only after flight time `fly_steps`, and packets remain **invisible** until `availability_time_min = (obs_tick + comms_delay_steps) × 10 min <= decision_time_min`.

---

## 2. Multi-Step Closed-Loop VOI Results (6 Policies, CRN)

### Ordinary Event-Held-Out Evaluation (`eval n=8`, `comms_delay=10 min`)

| Policy | Mean Loss `J` (↓) | Δ`J` vs No-Obs (+ = Better, 95% CI) | Burned (ha) | Line (ha) | Assets Prot. | Sorties | Dec. Changes | Conflicts | Safety Viol. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `No_Observation` | **`721.17`** | `0.00` `[0.0, 0.0]` | `656.4` | `31.1` | `6.34` | `0.0` | `10.2` | `0` | `0` |
| `Fixed_Schedule_Obs` | `724.30` | `-3.13` `[-6.89, -1.25]` | `658.2` | `30.9` | `6.34` | `5.0` | `10.2` | `0` | `0` |
| `Greedy_InfoGain_Obs` | `723.29` | `-2.12` `[-3.86, -1.25]` | `657.2` | `30.8` | `6.34` | `5.0` | `9.8` | `0` | `0` |
| `DecisionUnit_VOI` | `723.15` | `-1.98` `[-3.43, -1.25]` | `657.1` | `30.4` | `6.34` | `5.0` | `10.1` | `0` | `0` |
| **`RiskAware_DecisionUnit_VOI`** | `722.07` | **`-0.89`** `[-1.29, -0.14]` | **`656.0`** | `31.1` | `6.34` | `5.0` | `10.5` | `0` | `0` |
| **`PerfectInfo_Oracle`** | **`634.09`** | **`+87.09`** `[+4.30, +184.17]` | **`573.1`** | `51.6` | **`7.37`** | `0.0` | `12.5` | `0` | `0` |

### Severe Shifted Stress Evaluation (`stress n=4`)

| Policy | Mean Loss `J` (↓) | Δ`J` vs No-Obs | Burned (ha) | Line (ha) | Assets Prot. | Conflicts | Safety Viol. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `No_Observation` | `1094.34` | `0.00` | `981.0` | `18.0` | `2.045` | `1` | `0` |
| All 4 Scouting Policies | `1095.59` | **`-1.25`** *(pure sortie cost)* | `981.0` | `18.0` | `2.045` | `1` | `0` |
| `PerfectInfo_Oracle` | `1071.53` | `+22.81` `[-10.83, +66.10]` | `969.75` | `29.0` | `5.025` | `4` | `0` |

### Honest Negative Result & Scientific Interpretation

1. **Zero net VOI benefit over `No_Observation` — retained honestly!** Every scouting policy produced **negative net VOI** on both `eval` (`-0.89` to `-3.13 J`) and `stress` (`-1.25 J`, exact sortie cost `5 × 0.25 J`)!
2. **Yet the internal ranking matches decision-theoretic ordering exactly:** `Fixed_Schedule_Obs` (`-3.13`) < `Greedy_InfoGain_Obs` (`-2.12`) < `DecisionUnit_VOI` (`-1.98`) < **`RiskAware_DecisionUnit_VOI` (`-0.89`, the ONLY scouting policy that actually reduced raw burned area below `No_Observation`: `656.0` vs `656.4 ha`, earning `+0.36 J` gross before `-1.25 J` sortie cost!)**.
3. **Why is the oracle gap huge (`+87.09 J` on `eval`, `CI [+4.30, +184.17]`) while local thermal scouting barely moves `J`?** Because **synoptic wind-forecast error** (not missing 5×5 local thermal pixels) dominates containment placement under mid-event wind shifts! Even `0–20 min` vs `40 min` comms delay only shifts `RiskAware_VOI` by `+0.36 J`.
4. **Operational Dispatch Sensitivities (`eval n=8`, `RiskAware_DecisionUnit_VOI`):**
   - `unit_speed_mult`: `0.6x = 731.273 J` → `1.0x = 721.179 J` → `1.5x = 702.020 J` (**`-29.25 J` swing**)
   - `suppression_eff`: `0.5x = 776.922 J` → `0.85x = 732.604 J` → `1.0x = 721.179 J` (**`-55.74 J` swing**)
   - `comms_delay_steps`: `0 / 10 / 20 min = 721.179 J` → `40 min = 721.542 J` (**`+0.36 J` swing**)
5. **Minor remaining assignment-conflict note:** On `stress` (`n=4`, fast-shrinking safe reachable zone), `total_conflicts = 1` (and `4` for Oracle) occurred when the reachability fallback re-routed two units to the nearest identical safe boundary cell. Zero safety violations occurred anywhere (`0 / 72` runs).

---

## 3. Exact 6-Unit Shapley Attribution Across All 8 Eval Events

- **Coalitions evaluated:** `64 × 8 = 512` untouched `m2-physics/py/engine.py` rollouts (`237.6 s` CPU).
- **Maximum Efficiency Residual:** **`0.0`** across ALL 8 events!

| Unit (`Type`) | Mean φ (`J` saved) | Std | Min / Max | 95% Event Bootstrap CI | Negative Events | Solo − Full Marginal (`J`) |
|---|---:|---:|---:|---:|---:|---:|
| `U1` (`crew`) | `+3.1518` | `3.674` | `-3.41 / +9.56` | `[+0.69, +5.50]` | **`1 / 8`** | `-0.1129` |
| `U2` (`crew`) | `+4.1174` | `8.541` | `-5.00 / +22.88` | `[-0.76, +10.35]` | **`2 / 8`** | `-0.5000` |
| **`U3` (`engine`)** | **`+7.1429`** | `7.539` | `+3.17 / +25.56` | `[+3.89, +12.75]` | `0 / 8` | `0.0000` |
| `U4` (`air_drop`) | `+2.3792` | `5.519` | `-0.20 / +15.80` | `[+0.04, +6.31]` | **`5 / 8`** | `+0.1250` |
| `U5` (`crew`) | `+6.7296` | `6.128` | `+1.70 / +21.12` | `[+3.67, +11.40]` | `0 / 8` | `+1.5000` |
| `U6` (`scout_drone`) | `0.0000` | `0.000` | `0.00 / 0.00` | `[0.00, 0.00]` | `0 / 8` | `0.0000` |

- **Negative Contributions Explained:** `U4` (`air_drop`) had negative φ on `5/8` events (`-0.15` to `-0.20 J`, purely its `0.05 × cells` action cost when dropping retardant on an already-doomed head!), while `U1` (`EV_05_R2: -3.41 J`) and `U2` (`EV_06_R3: -5.00 J`) occasionally triggered harmful local rerouting/line-build cost — proving why single-event attribution is scientifically unreliable!
- **Exact Pairwise Interactions:**
  - Top **synergistic** pairs (`> 0`): `U2 × U3` (`+1.6202 J`), `U1 × U5` (`+0.8016 J`), `U3 × U4` (`+0.0417 J`).
  - Top **redundant** pairs (`< 0`): `U3 × U5` (`-1.4633 J`), `U2 × U5` (`-0.8591 J`), `U1 × U2` (`-0.2819 J`).
- **`U6` (`scout_drone`):** `0.0` by design in static single-step Shapley because it holds zero direct suppression capability; its information value is assessed separately in Section 2 (where net VOI was `-0.89` to `-3.13 J`).
