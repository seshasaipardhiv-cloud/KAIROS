# GPU Training Environment (`docs/public_data/GPU_TRAINING_ENVIRONMENT.md`)

> **Date:** 2026-12-20
> **Measured directly on local host.**

## Hardware & Isolated Environment

| Property | Measured Value |
| --- | --- |
| Physical GPU | `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,151 MiB` total, `7,910 MiB` free at check) |
| Driver / CUDA UMD | Driver `610.74` / CUDA UMD `13.3` |
| CPU | `Intel(R) Core(TM) 7 240H` (`10` cores / `16` logical) |
| System RAM | `15.71 GiB` total (`1.83 GiB` free at initial audit) |
| Free Disk (`C:\`) | `109.87 GiB` |
| Existing KAIROS runtime | Python `3.11.9`, `torch 2.14.1+cpu` (`cuda_available=False`) — **preserved untouched** |
| Isolated training venv | `.venv-kairos-train/` created (Python `3.11.9`, `pip 24.0`) |
| Available official CUDA wheels | `torch==2.9.1+cu128` (`2,862.1 MB`, Blackwell `sm_120` compatible) and `cu130` indices verified reachable |

## CUDA Installation Attempt Outcome

- Initial attempt (`torch + torchvision` without pinned versions) fell back to `torchvision-0.1.6` due to unmatched `cu128` metadata and was cancelled.
- Second attempt pinned exact `torch==2.9.1+cu128` (`2,862.1 MB`); connection dropped and resumed at `1.0 MB / 2,862.1 MB`.
- Measured live bandwidth from `curl.exe` range probes during this session:
  - PyTorch wheel index (`cu128`): **`141 KB/s`** (~`5.6 hours` for `2.86 GB`)
  - HuggingFace (`eo4wildfires.tar.gz`): **`71 KB/s`** (~`97 hours` for `25.47 GB`)
  - Zenodo (`Sen2Fire.zip`): **`33 KB/s`** (~`53 hours` for `6.35 GB`)
  - AWS S3 (`noaa-global-hourly-pds`): **`38 KB/s`**
- **Action taken:** Created reproducible offline-ready installer [setup_cuda_venv.ps1](../../scripts/public_data/setup_cuda_venv.ps1) inside `scripts/public_data/` and wrote GPU AMP (`bf16`/`fp16` + gradient accumulation) training scripts for P1/P2. Completed real-data **P5 (FPA-FOD)** training on CPU with LightGBM/XGBoost right now without blocking on the 2.86 GB wheel.
- **CUDA smoke test:** **`NOT RUN`** (CUDA wheel download deferred due to measured `141 KB/s` link). Re-run `powershell -File scripts/public_data/setup_cuda_venv.ps1` once broadband bandwidth is available.
