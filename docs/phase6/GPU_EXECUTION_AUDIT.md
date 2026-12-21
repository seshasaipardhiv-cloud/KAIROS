# Phase 6 — Real GPU Execution & PyTorch Build Audit (G6)

**Gate Verdict:** `PARTIAL` (GPU hardware verified; CUDA PyTorch wheel identified; installation/execution intentionally deferred to avoid mutating global CPU-only runtime)
**Truthful Execution Label:** `CPU-only verified (RTX 5050 Laptop GPU detected, CUDA PyTorch not installed)`

## 1. Local Hardware & Runtime Inspection

| Property | Measured Value |
| --- | --- |
| GPU Hardware Detected | `NVIDIA GeForce RTX 5050 Laptop GPU` |
| Driver Version | `610.74` |
| CUDA UMD Version | `13.3` |
| Total VRAM | `8,151 MiB` |
| Free VRAM at Audit | `7,910 MiB` |
| Global Python PyTorch | `2.14.1+cpu` |
| `torch.version.cuda` | `null` |
| `torch.cuda.is_available()` | `false` |
| `.venv-kairos-train` PyTorch | Not installed |
| `gpu_inference_verified` | **`false`** |
| `gpu_training_verified` | **`false`** |

## 2. Compatible Blackwell Wheel Probe

Probing the official PyTorch CUDA 12.8 wheel index (`https://download.pytorch.org/whl/cu128/torch/`) confirmed availability of:

- **Wheel:** `torch-2.11.0+cu128-cp311-cp311-win_amd64.whl`
- **Size:** **`2,625.6 MiB`** (~2.63 GiB)
- **Installed:** `false`
- **Reason Deferred:** Keeping the active runtime lean and offline-safe without downloading 2.63 GiB or mutating the global CPU-only PyTorch environment (`2.14.1+cpu`) used by existing reproducible CPU tests.

## 3. Strict Honesty Rules Enforced

1. The Master Console status card (`2 · Execution Mode`) explicitly states:
   `CPU-only verified (RTX 5050 Laptop GPU detected, CUDA PyTorch not installed)`.
2. No Phase 6 timing, training, or inference metric is attributed to GPU execution.
3. All Phase 6 runs completed cleanly on CPU in `72.18 s` (and all 480 Track B PF runs in `11.36 s` total).

## 4. Reproducible Path to Upgrade G6 (`PARTIAL` → `PASS`)

To verify real GPU execution cleanly in an **isolated** venv (without touching global CPU PyTorch):

```powershell
# Only when online & approving ~2.63 GiB download:
.\.venv-kairos-train\Scripts\pip.exe install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv-kairos-train\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Once verified, run deterministic CUDA parity checks against CPU reference outputs and update `gpu_inference_verified` / `gpu_training_verified` only from logged execution artifacts.
