# MODEL_TRAINING_AND_VALIDATION_REPORT.md — WITNESS (Consolidated, Excluding M3)

> **Branch:** `m1/ml2-models` | **HEAD:** `714771e` | **Preserved Tag:** `m1-ml2-v1.0` → `714771e`
> **Excluded:** **Member 3 (`m3-decision/`) strictly excluded and untouched.**
> **Provenance:** All ML models are **`simulated-trained`**; numerical solvers are **`physics-validated`**. No real-world wildfire validation data exist in this repository.
> **Git state:** All changes are **uncommitted and unstaged** awaiting user review.

---

## 1. Consolidated Model Status Table (M1 + M2 + M4)

| Member | Model / Component | Type | Verdict | Key Measured Evidence |
| --- | --- | --- | :---: | --- |
| **M1** | `FireMAE` (v1, `artifacts/firemae/`) | ML (SSL MAE) | **`DROPPED`** | Historical v1 preserved untouched: recon MSE `0.2093` vs train-mean `0.1991`; `0/3` probe wins @ `n=32`. |
| **M1** | `FireMAE v2` (`artifacts/firemae_v2/`) | ML (Asymmetric SSL MAE, `559,392` params) | **`KEPT`** | Promoted recovery model: 6-phys MSE **`0.02312 ± 0.00038`** *(3 training seeds, 48 shared test scenarios)* vs TrainMean `0.23177`, Orig `0.20832`, VisibleMean `0.03105`. Probe wins: `2/3` @ `n=32`, `3/3` @ `n=128`. `chan_mean`/`chan_std` embedded. |
| **M1** | `DataDefectModel` (`artifacts/data_defect/`) | ML (Multi-head U-Net, `119,580` params) | **`PARTIAL`** | Fair raster-only rule baseline: ML macro-F1 `0.6810` vs raster rule `0.6429` (`clean` F1 `0.000`; oracle diag `0.8095`); inpaint `0.1261` vs bilinear `0.1390`; `res_mismatch` `1.000`; unseen@3.0 `1.000`; det F1 `0.844`, ECE `0.055`. |
| **M1** | `RegimeEncoder` (`artifacts/regime_encoder/`) | ML (1D Contrastive CNN, `19,832` params) | **`PARTIAL`** | Aug-consistency ARI **`0.934` vs k-means `0.470`**; seed ARI `0.227` vs km `0.737`; true ARI `0.272` vs km `0.610`; probe `0.975` vs raw-LR `0.975`; shift `0.650` vs raw-LR `0.825`; ECE `0.351`. |
| **M1** | `FireNP` (`artifacts/fire_np/`) | ML (Attentive NP, `26,882` params) | **`KEPT`** | `K=16` (200 tasks, 5 seeds): MAE `0.1635` (`RMSE 0.1899`) vs const `0.2930`, Ridge `0.2146`, GBM `0.1691`. Group-conformal task-simultaneous 90% cov **`0.8950 [0.8448, 0.9303]`** (width `1.0044`). GBM/Ridge win at `K=32` & `x0.6` shift. |
| **M2** | `toy_planner` (`mtt_dijkstra`) | Physics Solver | **`VALIDATED`** | Exact isotropic axial travel time (`40.000m` @ `40m/4m/min`); non-negative; resolution-consistent (`12×12` & `24×24` corner err `0.0`). |
| **M2** | `DiffEikonal` (Model 6) | Differentiable Physics Solver | **`VALIDATED`** | Finite-diff grad rel err **`6.0e-05`**; `tau=0.02` MAE `0.242m` (`bias=-0.242`); fireline optimization saves `6.0/6.0` assets (gap `-0.017`); 1D cal GD `err=0.0568` vs BB `0.0068` (`0.52s`). |
| **M2** | `EikonalOperator` (Model 5) | ML (U-Net Operator, `186,081` params) | **`PARTIAL`** | Test MAE `8.853m` (`RMSE 12.766m`) vs const `35.131m`; **`21.2×` CPU speedup** (`3276` vs `154` fields/s); weak eikonal residual `0.123`; TorchScript diff `0.0`. Needs lower MAE (`<= 2.5m`) to replace Dijkstra. |
| **M2** | `PosteriorGenerator` + SMC (Model 7) | ML (Flow Matching, `15,653` params) + SMC | **`KEPT`** | Exact conjugate toy check: `mu_err=0.0128`, `var_err=0.0021`, `ESS_ratio=0.710`. Vs plain PF (`N=24`): IoU **`0.812` vs `0.189`**, MAE **`0.068` vs `0.428`**, cov90 `0.899`, `ESS/s=4884`. Cloud-gap IoU: `0.10→0.952`, `0.35→0.867`, `0.65→0.622`. |
| **M3** | *Member 3 Decision* | **EXCLUDED** | — | Explicitly excluded and untouched. |
| **M4** | Platform / Contracts / Eval / UI / Replay / Twist | Software | Complete on `m4/platform-foundation` | Scaffold only on current branch; CI green on PR branch (`m4-v1.0`). |

---

## 2. Cross-Model Integration Check (`M1 -> M2 -> Contract ArrivalFields.npz`)

Verified end-to-end offline on a held-out M1 synthetic scenario (`16×16`, zero M3 code touched):
- `DataDefectModel` → K3 non-deleting trust map (`mean=0.259`, `[0, 1]`)
- `FireMAE v2` → contract `encode()` (`tokens=(8, 96)`, `cell_feats=(96, 16, 16)`)
- `FireNP` → zero-gradient `ros_mult` field (`mean=1.358`)
- `mtt_dijkstra` + `EikonalOperator` → `arr_dij mean=48.38m` vs `arr_op mean=47.74m`
- `PosteriorGenerator` + `run_defensive_smc` → `IoU=0.978`, `MAE=0.023`, `cov90=0.977`
- Exported `ArrivalFields.npz` verified C-contiguous `float32`, keys `{p20_min, p50_min, p80_min, burn_prob}`, `burn_prob in [0, 1]`.

---

## 3. Remaining Blockers & Research Limitations

- **No real wildfire ground truth:** `real/` namespace is empty; never claim synthetic results as real-world operational effectiveness.
- **No `onnx` / `onnxscript` offline:** TorchScript CPU parity is verified (`0.0` to `2.38e-07`); `onnx_exported: false` across all ML models.
- **No Rust toolchain (`cargo`/`rustc`):** `m2-physics/spec/physics.md`, `spec/rng.md`, `tract` inference, and `engine.wasm` are pending.
- **FireMAE v2 seed caveat:** Seeds `101/202/303` are 3 training initializations on the **same 48 held-out test scenarios** (training-seed variance, not test-dataset sampling variance).
- **FireNP calibration caveat:** Group-level conformal guarantees **marginal** simultaneous coverage over exchangeable tasks only; intervals widen (`1.0044` vs `0.5613` raw at `K=16`).
- **EikonalOperator:** Marked `PARTIAL` (fast surrogate screening only; exact Dijkstra stays authoritative for dispatch/planning).
