# QUESTIONS — `m1-data/ml`

1. **`onnx` / `onnxscript` packages missing locally**
   - `onnxruntime 1.31.0` is installed, but neither `onnx` nor `onnxscript` is installed on this host, so `torch.onnx.export` cannot emit `.onnx` files strictly offline without installing packages.
   - **Current handling:** `export.py` performs real ONNX export + `onnxruntime` CPU parity automatically whenever `onnx` is installed; otherwise it exports deterministic TorchScript (`model.pt`) + `weights.pt` + SHA-256 checksums, verifies eager-vs-TorchScript parity (`max_abs_diff < 1e-5`), and records `onnx_exported: false` honestly in `metrics.json` and `model_card.md`.
2. **`m2-physics/spec/rng.md` not yet present**
   - `contracts/CONTRACT_v0.1.md` §12 points to `m2-physics/spec/rng.md`.
   - **Current handling:** `toy_sim.py` uses a local counter-based `splitmix64` RNG (`[ASSUMPTION]`) solely to generate standalone training/evaluation sequences offline.
3. **Real event datasets**
   - No real-world wildfire event files are bundled in git; the corpus factory exposes a separate `real/` namespace loader tagged `real` ready for external verified event ingestion.
4. **Compute tier `T1` (GPU)**
   - This host has CPU only (`cuda=False`, 16 cores). `T1` FireMAE (30–100M params) is config-instantiated and parameter/FLOPs-verified, while full training runs use `T0` CPU-safe configs.
