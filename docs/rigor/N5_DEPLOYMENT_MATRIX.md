# N5 — Compression, Export & Deployment Readiness Matrix (`docs/rigor/N5_DEPLOYMENT_MATRIX.md`)

> **Date:** 2026-12-20
> **Branch:** `kairos/rigor-gap-gates` (read-only audit; no blind conversion of checkpoints performed).
> **Physics-only fallback:** **`YES`** — `m2-physics/py/engine.py` runs purely on the Python standard library with zero ML dependencies or weight files.

## 1. Runtime & Toolchain State (Measured Locally vs GitHub Actions CI)

| Runtime / Tool | Local Host (Windows, Py 3.11.9) | GitHub Actions CI (`ubuntu-latest`) |
| --- | :---: | :---: |
| `torch` | `2.14.1+cpu` (no CUDA) | `torch<2.15` (`m1-data`), latest CPU (`m2`/`m3`) |
| `onnx` | **Missing** | Installed in `m3-decision` job |
| `onnxruntime` | `1.31.0` | Installed in `m3-decision` job |
| `cargo` / `rustc` | **Missing** | `stable` installed in `m3-decision` job (`witness-cut` builds & passes) |
| `engine.wasm` | Mock JS bridge in `m4-platform/ui/` | Not built yet (awaiting M2 WASM artifact) |
| Quantization (`int8`/`fp16`) | Not enabled / not parity-tested | Not enabled / not parity-tested |

## 2. Per-Model Deployment Status (14 Registry Entries)

| Model | Version | Provenance | Verdict | Local `.pt` | Local TorchScript | Local `.onnx` | Storage Classification | Parity Test |
| --- | :---: | --- | :---: | :---: | :---: | :---: | --- | --- |
| `firemae` | `1.0.0` | `simulated-trained` | `DROPPED` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU (CI pins `torch<2.15`) |
| `firemae_v2` | `2.0.0` | `simulated-trained` | `KEPT` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU (norm embedded) |
| `data_defect` | `1.0.0` | `simulated-trained` | `PARTIAL` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU |
| `regime_encoder` | `1.0.0` | `simulated-trained` | `PARTIAL` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU |
| `fire_np` | `1.0.0` | `simulated-trained` | `KEPT` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU |
| `diff_eikonal` | `1.0.0` | `physics-validated` | `VALIDATED` | N/A | N/A | N/A | Solver (no weights required) | Autograd finite-diff (`6.0e-05`) |
| `eikonal_operator` | `1.0.0` | `simulated-trained` | `PARTIAL` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU (`diff=0.0`) |
| `eikonal_operator_v2` | `2.0.0` | `simulated-trained` | `PARTIAL` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU (`diff=0.0`) |
| `posterior_generator_smc` | `1.0.0` | `simulated-trained` | `KEPT` | Yes | Yes | No | Git-ignored local `.pt`; metadata committed | TorchScript CPU |
| `model_8_alphafire` | `1.0.0` | `simulated-trained` | `SURVIVE` | Yes | No | No | Git-ignored `m3-decision/ml/work/weights/`; `MANIFEST.json` committed | ONNX ORT CPU passes in CI |
| `model_9_world_model` | `1.0.0` | `simulated-trained` | `SURVIVE` | Yes | No | No | Git-ignored `m3-decision/ml/work/weights/`; `MANIFEST.json` committed | ONNX ORT CPU passes in CI |
| `model_10_adversarial` | `1.0.0` | `simulated-trained` | `SURVIVE` | Yes | No | No | Git-ignored `m3-decision/ml/work/weights/`; `MANIFEST.json` committed | ONNX ORT CPU passes in CI |
| `model_11_mappo` | `1.0.0` | `simulated-trained` | `KILL/MARGINAL` | Yes | No | No | Git-ignored `m3-decision/ml/work/weights/`; `MANIFEST.json` committed | ONNX ORT CPU passes in CI |
| `distilled_policy` | `1.0.0` | `simulated-trained` | `KILL/MARGINAL` | Yes | No | No | Git-ignored `m3-decision/ml/work/weights/`; `MANIFEST.json` committed | ONNX ORT CPU passes in CI |

## 3. Export Contract & `torch.jit.trace` Modernization Plan

- Reusable 5-stage contract: (1) PyTorch reference → (2) ONNX opset 17 export → (3) ONNX Runtime CPU parity (`max_abs_diff <= 1e-4`) → (4) optional INT8 dynamic quantization with task-metric check → (5) Rust `tract`/WASM integration.
- **Migration note:** `m1-data/ml/export.py` currently calls `torch.jit.trace`, which was removed in PyTorch `2.16.0+cpu`. CI intentionally pins `"torch<2.15"` for `m1-data/ml` until `export.py` is migrated to `torch.export` (or ONNX once `onnx` is declared for M1) and parity-verified across all 5 M1 models. Do **not** remove the `"torch<2.15"` CI pin prematurely.
