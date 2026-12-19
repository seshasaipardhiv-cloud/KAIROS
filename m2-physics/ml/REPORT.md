# REPORT — `m2-physics/ml` (Models 5–7 & Physics/SMC Validation)

> **Provenance:** ML models (`EikonalOperator`, `PosteriorGenerator`) are tagged **`simulated-trained`**. Numerical physics solver (`DiffEikonal`, `toy_planner`) and exact-posterior SMC toy test are tagged **`physics-validated`**.
> **Scope note:** `m2-physics/spec/physics.md`, `m2-physics/spec/rng.md`, and Rust `engine.wasm` are not yet present on branch `m1/ml2-models`; standalone Python/PyTorch reference implementations are documented with `[ASSUMPTION]`.

## Survival Table

| Component | Type | Verdict | Key Measured Evidence |
| --- | --- | :---: | --- |
| `DiffEikonal` (Model 6) | Differentiable Physics Solver | **`VALIDATED`** | Finite-diff grad rel error `6.0e-05` (`-62.683` vs `-62.687`); `tau=0.02` MAE `0.242` min (`bias=-0.242`); monotone non-negative across all `tau in {0.02, 0.08, 0.25, 0.80}`; relaxed fireline saves `6.0/6.0` assets (relaxation gap `-0.017`); scalar calibration GD `err=0.0568` (`40` steps) vs black-box random search `err=0.0068` (`161` evals) at equal wall-clock (`0.52s`). |
| `EikonalOperator` (Model 5) | ML Neural Operator (`186,081` params) | **`PARTIAL`** | Test MAE `8.853` min (`RMSE 12.766`) vs constant baseline `35.131` min (`-74.8%`); **`21.2×` batched CPU speedup** (`3276.3` vs `154.4` fields/s); weak eikonal residual `0.123`; TorchScript diff `0.0`. Marked `PARTIAL` because MAE `8.853` > `2.5` min kill threshold (screening surrogate only). |
| `PosteriorGenerator` + SMC (Model 7) | Conditional Flow Matching (`15,653` params) + Defensive SMC | **`KEPT`** | Exact conjugate Gaussian toy check: `mu_abs_err=0.0128`, `var_abs_err=0.0021`, `ESS_ratio=0.710`. Vs plain PF (`N=24`): IoU **`0.812` vs `0.189`**, MAE **`0.068` vs `0.428`**, 90% cov `0.899`, `ESS/s=4884` vs `8007`. Cloud-gap recovery IoU: `0.10→0.952`, `0.35→0.867`, `0.65→0.622`. TorchScript diff `0.0`. |

## Honest Limitations

- `onnx`/`onnxscript` missing offline (`onnx_exported: false`); Rust `tract` / `engine.wasm` pending Rust toolchain & M2 engine crate.
- `EikonalOperator` trained on `160` scenarios at `16×16` grid; needs larger corpus and multi-resolution training to reach `<= 2.5` min MAE.
- All outputs are synthetic (`simulated-trained` / `physics-validated`), not real-wildfire validation.
