# KAIROS — Reproducibility Guide

> **Note:** This submission phase ran zero new training or test campaigns. Every command below references existing verified repository scripts. Historical test counts are cited from recorded verification logs.

## 1. Frozen Snapshot
- **Branch:** `kairos/rigor-gap-gates`
- **Base integration commit:** `4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`
- **Contract:** `contracts/CONTRACT_v0.1.md` (frozen; `row 0 = north`, `wind_to_deg`, `run_hash = sha256(state_t<i1 || arrival_min<f4)`).
- **Determinism:** Authoritative SplitMix64 RNG in `m2-physics/spec/rng.md` (`noise(42, 1, 2, 3) == 7251016025068861108`, `1,024/1,024` golden vectors matched between M2 and M3).

## 2. Recorded Historical Verification Results
| Subsystem | Command | Recorded Result |
|---|---|---|
| M2 Reference Physics | `cd m2-physics; python -m unittest discover -s tests -q` | `19 passed` (stdlib only) |
| M1 ML | `cd m1-data/ml; python -m pytest -q` | `25 passed` (recorded on `kairos/integration`) |
| M2 ML | `cd m2-physics/ml; python -m pytest -q` | `6 passed` |
| M3 Core | `cd m3-decision; python -m pytest -q tests` | `57 passed, 2 skipped` (3 require Rust binary) |
| M4 Platform | `cd m4-platform; python -m pytest -q` | `22 passed` |
| Rigor Suite | `python -m pytest -q rigor/tests/test_rigor.py` | `10 passed` |
| Phase 4 Checkpoints | `checkpoint_manifest.csv` / `phase4_verify.py` | `53/53` Phase 4 SHA-256 + `5/5` reload OK |
| GitHub Actions CI | PR #2 (`kairos/integration` → `main`, run `50524557459`) | `6/6` jobs green |

## 3. Reproducing Public-Data Pipelines (Requires Network)
```powershell
# P2 Sen2Fire (HTTP 206 Range via ZIP64 CD, CRC32-verified)
python scripts/public_data/fetch_sen2fire_range.py --n-scene1 22 --n-scene2 22 --n-scene3 14 --n-scene4 14 --workers 4 --seed 4040
python scripts/public_data/train_phase4_sen2fire.py --downsample 4 --epochs 16 --batch-size 4 --seeds 42,101,202

# P1 EO4Wildfires (streamed .tar.gz prefix + h5py)
python scripts/public_data/stream_eo4wildfires_prefix.py --max-mb 180 --max-seconds 360
python scripts/public_data/train_phase4_eo4w_fusion.py --size 64 --epochs 20 --seeds 42,101,202

# P5 FPA-FOD v2 (unbiased 16-stratum offset sampling, 1992-2024)
python scripts/public_data/download_fpa_fod_v2.py --n-blocks 16 --block-size 100 --workers 4
python scripts/public_data/train_fpa_fod_v2.py --seeds 42,101,202

# P6 Weather v2 (24 NOAA ISD stations + Open-Meteo Previous Runs CC BY 4.0)
python scripts/public_data/download_weather_v2.py --workers 3
python scripts/public_data/train_weather_n3_v2.py

# P6 GEFS v12 GRIB2 (requires .venv-kairos-train with eccodes 2.50.1)
.venv-kairos-train\Scripts\python.exe scripts/public_data/eval_gefs_multidate.py
```

## 4. Checkpoints & External Files Excluded from Source ZIP
All `.pt` binary weights are indexed with exact sizes and SHA-256 hashes in [manifests/checkpoint_manifest.csv](manifests/checkpoint_manifest.csv). Raw satellite/weather archives reside locally under `data/public/` (excluded from the submission ZIP to keep it lightweight and license-compliant). `data/external_user_dataset/` remains reserved and untouched.
