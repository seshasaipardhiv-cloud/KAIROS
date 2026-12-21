# KAIROS — Quick Start Guide

An external evaluator can inspect, validate, and run KAIROS **100% offline on CPU** without a GPU or network access.

## 1. Prerequisites
- **Python 3.11** (verified on Windows 11 with `Intel Core 7 240H`, `16 GB` RAM).
- **Minimal physics-only mode:** Python stdlib ONLY (no third-party packages, no weights!).
- **Full ML / analysis mode:** `numpy`, `scipy`, `matplotlib`, `pandas`, `pyarrow`, `openpyxl`, `h5py`, `scikit-learn`, `lightgbm`, `xgboost`, `torch` (CPU), `jsonschema`, `pytest`.
- **Optional:** `.venv-kairos-train/` with `eccodes 2.50.1` + `cfgrib 0.9.15.1` (for GRIB2 decoding), `duckdb` (M1 provenance tests), `onnx` (M3 export parity), `cargo`/`rustc` (Rust `witness-cut` binary).

## 2. Fastest 60-Second Evaluator Path
```powershell
# 1. Open the self-contained offline replay UI in any browser (zero network)
Start-Process m4-platform\dist\replay.html

# 2. Validate a contract Trace.npz artifact
python m4-platform\tools\witness_validate.py m2-physics\fixtures\calm-circle\trace.npz

# 3. Inspect frozen metrics & manifests
Get-Content submission\results\consolidated_experiment_ledger.csv | Select-Object -First 20
```

## 3. Reading Path
1. [README.md](../README.md) — Repository overview
2. [paper/KAIROS_RESEARCH_PAPER.md](paper/KAIROS_RESEARCH_PAPER.md) — Full 22-section manuscript
3. [presentation/KAIROS_FINAL_PRESENTATION.pptx](presentation/KAIROS_FINAL_PRESENTATION.pptx) (or `.pdf`) — 18-slide final deck
4. [FINAL_RESULTS_AND_CONTRIBUTIONS.md](FINAL_RESULTS_AND_CONTRIBUTIONS.md) — Frozen ledger, negative findings & contributions
5. [demo/DEMO_WALKTHROUGH.md](demo/DEMO_WALKTHROUGH.md) — 10-step system walkthrough
6. [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — Explicit scientific & deployment boundaries
