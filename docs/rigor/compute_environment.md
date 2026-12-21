# KAIROS Compute Environment Audit (`docs/rigor/compute_environment.md`)

> **Date:** 2026-12-20
> **Measured directly on local host (no packages installed, no downloads performed).**

## Summary Verdict

- **Physical GPU available:** **YES** (`NVIDIA GeForce RTX 5050 Laptop GPU`, `8,151 MiB` VRAM)
- **PyTorch CUDA available in current environment:** **NO** (`torch 2.14.1+cpu`, `cuda_available=False`, `cuda_version=None`, `device_count=0`)
- **CPU fallback capability:** **YES** (all M1, M2, M3, M4 offline workflows run on CPU)
- **Realistic compute tier available today:** **`T0` (CPU-only)** until a CUDA-enabled PyTorch wheel compatible with CUDA UMD `13.3` / Blackwell is installed in a separate environment.

## Exact Measured Hardware & Software

| Property | Measured Value |
| --- | --- |
| Operating system | `Microsoft Windows 11 Home` (`10.0.26300`, AMD64) |
| CPU | `Intel(R) Core(TM) 7 240H` (`10` physical cores / `16` logical processors) |
| System RAM (total) | `16,470,736 KB` (`15.71 GiB`) |
| System RAM (free at audit snapshot) | `1,917,464 KB` (`1.83 GiB`) — tight for large in-memory batch jobs |
| Dedicated GPU | `NVIDIA GeForce RTX 5050 Laptop GPU` |
| Dedicated VRAM (`nvidia-smi`) | `8,151 MiB` (`0 MiB` used at audit, `56 °C`, `57 W` cap) |
| GPU Driver / CUDA UMD | Driver `610.74` (`32.0.16.1074`) / CUDA UMD `13.3` |
| Integrated GPU | `Intel(R) Graphics` |
| Python | `3.11.9` (`MSC v.1938 64 bit (AMD64)`) |
| PyTorch | `2.14.1+cpu` (`cuda_available: False`, `cuda_version: None`, `device_count: 0`, `mps: False`) |
| Local missing toolchains | `cargo`, `rustc`, `julia`, `zig`, `mojo`, `make`, `duckdb`, `onnx`, `onnxscript` |
| GitHub Actions CI (`ubuntu-latest`) | CPU-only runners; Python `3.13` (`m1-data`) and `3.11` (`m2`/`m3`/`m4`/`integration`), Rust `stable`, Node `22` |

## Implications for Gap Gates (N1–N5)

- **N1/N2/N3/N4 gap tests** must run on **CPU (`T0`)** using existing artifacts and lightweight baselines.
- **T1 GPU training** is physically possible on the `8,151 MiB` laptop GPU once a matching CUDA PyTorch build is installed, but is **not usable today**.
- Low free RAM snapshot (`1.83 GiB`) requires small batch sizes / streaming evaluation on this host.
