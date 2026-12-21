# QUESTIONS — `m2-physics/ml`

1. **Missing `m2-physics/spec/physics.md` and `m2-physics/spec/rng.md`:** Not present on branch `m1/ml2-models`. `toy_planner.py` uses a documented elliptical wind/slope ROS scaling `[ASSUMPTION]` until canonical specs land.
2. **Missing Rust toolchain (`cargo`/`rustc`):** Rust `tract` inference & `engine.wasm` cannot be compiled on this host; PyTorch TorchScript CPU parity is verified instead (`onnx_exported: false` due to missing `onnx`/`onnxscript` offline).
3. **Branch scope:** `m2-physics/ml/` was added cleanly without modifying `m3-decision/` or overwriting any M1/M4 files or tags. Ready to move to an `m2/ml2-models` branch once reviewed.
