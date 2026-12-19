# MODEL_TRAINING_INVENTORY.md — WITNESS (Excluding Member 3)

> **Scope:** Complete repository inventory of models and core components across M1, M2, and M4 as of branch `m1/ml2-models` (`HEAD 714771e`).
> **Excluded:** **Member 3 (`m3-decision/`) is strictly excluded** — not modified, trained, or evaluated.
> **Provenance:** All datasets in this offline repository are synthetic/simulated (`simulated-trained` or `simulated`). No real-world wildfire event files are present.

| Member | Model / Component | Component Type | Training Required | Inputs (Contract v0.1) | Outputs (Contract v0.1) | Dataset / Source | Baseline | Evaluation / Metrics | Dependency | Status |
| --- | --- | --- | :---: | --- | --- | --- | --- | --- | --- | --- |
| **M1** | `witness_data` pipeline (`src/witness_data/`) | Software / Data | No | Config + seed | `Landscape.npz`, `Weather.npz`, `Scenario.json` | Synthetic generator (`synthetic.py`) | Contract schema check | `witness-validate` / determinism | `contracts/CONTRACT_v0.1.md` | **Existing (verified)** |
| **M1** | `FireMAE` (v1, `artifacts/firemae/`) | ML (SSL MAE) | Yes | `(T, C, r, c)` spatiotemporal tensor | `tokens (N, D)`, `cell_feats (D, r, c)` | `corpus_factory.py` (disjoint `100k/200k/300k`) | Train-mean patch, raw summary probes | Masked MSE, 3 probes @ `n=32` | `toy_sim.py` | **Historical `DROPPED` (preserved)** |
| **M1** | `FireMAE v2` (`artifacts/firemae_v2/`) | ML (Asymmetric SSL MAE) | Yes | `(T, C, r, c)` + train-only norm | `tokens (N, D)`, `cell_feats (D, r, c)` | `corpus_factory.py` (`160/40/48`) | TrainMean, VisibleMean, Orig `FireMAE` | 6-phys/7-cont MSE, RMSE, 3 probes @ `32/64/128` | `toy_sim.py` | **Promoted `KEPT` (simulated-trained)** |
| **M1** | `DataDefectModel` (`artifacts/data_defect/`) | ML (Multi-head U-Net) | Yes | Raster layers `(C, r, c)` | `defect_prob (r, c)`, `kind_logits`, inpainted raster | Synthetic corruptions (`_make_defect_batch`) | Raster-only rule audit, bilinear inpaint | Macro-F1, pixel det F1/ECE, inpaint MAE, unseen@sev | `corpus_factory.py` | **`PARTIAL` (inpaint/unseen kept; clf dropped)** |
| **M1** | `RegimeEncoder` (`artifacts/regime_encoder/`) | ML (Contrastive 1D CNN) | Yes | Weather window `(T, 6)` | Embedding `(D,)`, regime ID | `corpus_factory.py` (`80/40`) | k-means (OHE), raw-LR | Seed/aug/true ARI, probe acc, shift acc, ECE | `corpus_factory.py` | **`PARTIAL` (aug-invariant only)** |
| **M1** | `FireNP` (`artifacts/fire_np/`) | ML (Attentive Neural Process) | Yes | Context `{feat, obs}`, query feats | `mult_mean`, `mult_sigma` (zero-grad) | `sample_synthetic_ros_tasks` (`320/80/200`) | Constant `1.0`, Ridge, GBM | MAE, RMSE, group-level conformal cov, width, shifts | Standalone synthetic | **`KEPT` (group-conformal marginal cov)** |
| **M2** | `toy_planner` (MTT Dijkstra anisotropic) | Physics / Numerical | No | `ros_field`, wind, slope, barriers, ignitions | `arrival_min (r, c) f32` | Analytical / synthetic landscapes | Closed-form isotropic `d / R` | Exactness, monotonicity, grid convergence, CPU ms | `contracts/CONTRACT_v0.1.md` | **To implement & validate (Phase 4)** |
| **M2** | `DiffEikonal` (Model 6) | Differentiable Physics Solver | No *(gradient solver)* | `ros_field`/`params`, barriers, ignitions | `arrival_min (r, c)` + autograd | Same landscapes | MTT Dijkstra, finite-diff grads | Error vs temp, finite-diff grad check, CMA/RS cal, line gap | `toy_planner` | **To implement & validate (Phase 4)** |
| **M2** | `EikonalOperator` (Model 5) | ML (Neural Operator / U-Net) | Yes | `(ros_field, wind, slope, barriers, ign)` | `arrival_min (r, c) f32` | Disjoint synthetic fields solved by `toy_planner` | `toy_planner` Dijkstra | Arrival MAE/RMSE, weak eikonal residual, batched CPU throughput | `toy_planner` | **To implement & train (Phase 3)** |
| **M2** | `PosteriorGenerator` (Model 7) | ML (Conditional Flow Matching) | Yes | `(coarse_obs, obs_mask, landscape, weather)` | Fine active mask / arrival samples | Synthetic fires + coarse/cloud obs | Plain prior particle filter | Sample IoU, arrival MAE, observation-likelihood guidance | `toy_planner` | **To implement & train (Phase 3)** |
| **M2** | `SMC Correction` | Statistical Inference | No *(uses Model 7 proposal)* | `obs`, `obs_mask`, prior & proposal particles | Posterior particles, ESS, `ArrivalFields.npz` | Toy exact-posterior + synthetic fires | Plain particle filter | Exact posterior check, ESS/s, IoU, MAE, 90% cov | `PosteriorGenerator` | **To implement & validate (Phase 4)** |
| **M3** | *All Member 3 components* | **EXCLUDED** | **EXCLUDED** | — | — | — | — | — | — | **Excluded per instructions** |
| **M4** | Contracts / eval / UI / WASM / replay / twist | Software / Platform | No | Contract JSON/NPZ/Arrow | Validated reports, `replay.html` | Mock runs on branch `m4/platform-foundation` | Unit/conformance checks | Schema validation, CRN eval stats, zero-network UI | `contracts/CONTRACT_v0.1.md` | **Complete on `m4/platform-foundation` (scaffold on current branch)** |

## Notes on Remaining Trainable ML Models (Outside M3)

- **Already trained (M1):** `FireMAE` (v1, `DROPPED`), `FireMAE v2` (`KEPT`), `DataDefectModel` (`PARTIAL`), `RegimeEncoder` (`PARTIAL`), `FireNP` (`KEPT`).
- **Remaining trainable ML models (M2):**
  1. **`EikonalOperator` (Model 5)** — supervised + weak eikonal residual + monotonicity operator.
  2. **`PosteriorGenerator` (Model 7)** — conditional flow-matching denoiser for fine fire states + arrival times given coarse/cloud-masked observations.
- **Physics / inference components requiring numerical validation (NOT ML training):**
  1. **`toy_planner`** (MTT Dijkstra anisotropic reference planner).
  2. **`DiffEikonal` (Model 6)** (differentiable soft-min anisotropic eikonal solver + gradient calibration + relaxed fireline placement).
  3. **`SMC Correction`** (defensive-mixture Feynman-Kac particle filter with exact physics observation likelihood).
