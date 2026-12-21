# KAIROS — End-to-End System Walkthrough & Demonstration Guide

> **Transparency Notice:** The interactive end-to-end replay demonstrates **simulated fire evolution** driven by the audited reference physics engine (`m2-physics/py/engine.py`) and offline platform (`m4-platform/dist/replay.html`). Real satellite/weather ML models are documented separately as offline research components — no live telemetry or operational deployment is fabricated.

## 1. Existing Supported Entry Points

| Purpose | Exact Command / File |
|---|---|
| **Offline Interactive Replay (zero network)** | Open [m4-platform/dist/replay.html](../../m4-platform/dist/replay.html) directly in any browser |
| **Validate Any Contract File (`CONTRACT_v0.1`)** | `python m4-platform/tools/witness_validate.py m2-physics/fixtures/calm-circle/trace.npz` |
| **Pure-Stdlib Physics Reference Engine** | `cd m2-physics; python -m unittest discover -s tests -v` *(19 reference tests, 3 fixtures)* |
| **Regenerate Rigor Gap-Gate Diagnostics** | `python rigor/run_gap_gates.py` *(writes `docs/rigor/results/` & plots)* |

## 2. Primary Demonstration Walkthrough (10-Step Story)

1. **Load Scenario:** Select a scenario in `replay.html` (or load `m2-physics/fixtures/north-wind/` — wind-driven plume with contract `wind_to_deg` convention).
2. **Evidence & Provenance:** Toggle layer badges showing explicit `observed` / `derived` / `forecast` / `simulated` tags alongside the `trust` overlay.
3. **Observation Operator:** Inspect how coarse/masked footprints never label unobserved cells (`mask == 0`) as no-fire.
4. **Hidden Fire-State Posterior:** Toggle the **posterior ghost front** (`ArrivalFields.npz`: `p20_min`, `p50_min`, `p80_min`) and **burn probability** layers to visualize uncertainty instead of a single deterministic perimeter.
5. **Physics Propagation:** Scrub the timeline/speed slider to replay deterministic fire evolution governed by `m2-physics/spec/physics.md` and `spec/rng.md` (`run_hash` anchored).
6. **Risk-Aware Planning:** Inspect firelines (`build_line`), road/terrain barriers, and asset-exposure overlays protecting high-value cells.
7. **Information-Aware Dispatch:** Review unit paths (`move`, `build_line`, `drop`, `direct_attack`, `observe`, `hold`) and side-by-side **baseline vs optimized** comparison on identical seed/initial conditions.
8. **Interactive What-If Controls:** Adjust wind, moisture, unit count, kill-a-unit, or click-to-ignite controls in the offline Canvas 2D UI.
9. **Accountability & Credit:** Inspect live metrics (`burned_ha`, `t_contain_min`, `assets_lost`, `J`) and per-unit counterfactual credit (`rigor/credit.py`).
10. **Export & Audit:** Export PNG/JSON/CSV summaries directly from the UI with zero network requests.

## 3. Challenging Scenario (Uncertainty & Missing Observations)

Use **`m2-physics/fixtures/barrier-spotting/`** (with firebreak barrier + spotting uncertainty) or inspect **EO4Wildfires real missing-SAR (`40/327` events)** and **Sen2Fire smoke/haze failure cases** ([p2_sen2fire_failure_cases.png](../results/plots/p2_sen2fire_failure_cases.png)) to demonstrate why missing sensors (`mask_opt=0` / `mask_aux=0`) must be explicitly masked and why modality dropout (`cross_attn_moddrop`, `+0.0208 PR-AUC` recovery) matters.

## 4. Replaying Decision-Making Audit Artifacts

- **Rigor & Gap-Gate plots:** [rigor_n3_ppc_rank_hist.png](../results/plots/rigor_n3_ppc_rank_hist.png) and [rigor_sensitivity_tornado.png](../results/plots/rigor_sensitivity_tornado.png)
- **Real GEFS forecast-error verification:** [gefs_rank_histograms.png](../results/plots/gefs_rank_histograms.png)
- **Real satellite multimodal fusion robustness:** [p1_eo4w_fusion_robustness.png](../results/plots/p1_eo4w_fusion_robustness.png)
