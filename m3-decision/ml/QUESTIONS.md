# m3-decision/ml Open Questions

## Q1. `tract` (Rust) vs `onnxruntime` CPU inference
- **Context:** ML Rule v2 #6 specifies CPU inference via `ONNX/tract` parity-tested.
- **Environment:** `tract` CLI is not installed on this Windows host; `onnx==1.24.0`, `onnxruntime==1.32.0`, and `onnxscript==0.7.2` are installed locally.
- **Approach:** Models export real `.onnx` graphs validated with `onnx.checker.check_model` and parity-tested offline against PyTorch on CPU via `onnxruntime` (`max_abs_diff <= 1e-4`). If `m4-platform` later deploys `tract`, the exported `.onnx` opset files are ready to validate with `tract`.

## Q2. Committing `.onnx` / `.pt` binaries under monorepo `.gitignore`
- **Context:** Root `.gitignore` excludes `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.npz`, `*.npy`, and repo rules state "No large binaries in git. Use a manifest + generator script."
- **Approach:** `m3-decision/ml` does not override root `.gitignore`. Instead, `tools/train_all.py` deterministically regenerates `.pt` / `.onnx` weights and writes SHA-256 checksums into `artifacts/MANIFEST.json`; all JSON/CSV/MD/PNG evidence bundles are committed under `artifacts/`.

## Q3. Real engine & `ArrivalFields` integration
- **Context:** Until Part C integration, `m2-physics` and `m1-data` are stubbed inside `src/witness_ml/stubs/` (`stub_engine.py`, `stub_arrival.py`).
- **Question for team:** Confirm exact Python/CLI binding signature for `m2-physics` `init`/`step` and whether `ArrivalFields.npz` quantile arrays from M1 static risk (`inf`) should be replaced or masked when M2 spread quantiles are available.

## Q4. Objective `J` weights
- **Context:** `CONTRACT_v0.1.md` §11 defines `J` without freezing scalar weights across `burned_ha`, `assets_lost`, `water_units`, `line_cells`, and `travel_km`.
- **Temporary standalone approach:** Configurable weights live under `scenario.objective_weights` in `configs/t0_cpu.yaml` and `configs/t1_gpu.yaml` (tagged `[ASSUMPTION]`).
