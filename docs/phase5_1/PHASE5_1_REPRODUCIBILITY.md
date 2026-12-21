# KAIROS Phase 5.1 — Reproducibility & Manifest Guide

**Branch:** `kairos/phase5-reliability-closure` (branched from `762c5258483942b2ff4c95dc3c4f61096133103f`)  
**Compute:** CPU-only (`torch 2.14.1+cpu`, `lightgbm 4.7.0`, `xgboost 3.2.0`, `sklearn 1.9.1`, `pandas 3.0.6`). Physical RTX 5050 Laptop GPU is present but PyTorch inside this environment is CPU-only — **no GPU training occurred in Phase 5.1**.

## 1. Exact Reproduction Commands (Offline Except Optional Zenodo Probe)

```powershell
# 1. Audit both user-supplied instruction CSVs (pass local paths; paths are NEVER recorded!)
python -u scripts/phase5_1/audit_instruction_datasets.py --ds1 <path_to_wildfire_propagation_dynamics.csv> --ds2 <path_to_wildfire_simulation_instruct_1.csv>

# 2. Fair 4-track comparison + Rothermel vector parity + PPC ablation + Conformal repair + fixed sensitivity
python -u scripts/phase5_1/run_reliability_and_physics.py

# 3. Genuine multi-step closed-loop VOI (6 policies x 12 events) + exact 6-unit Shapley (8 eval events) + ops sensitivity + 10-mode taxonomy
python -u scripts/phase5_1/run_closed_loop_voi_and_shapley.py

# 4. Generate 5 Phase 5.1 diagnostic plots
python -u scripts/phase5_1/generate_phase5_1_plots.py

# 5. Assemble offline dashboard bundle for m4-platform/dist/kairos_master.html
python -u scripts/phase5_1/build_phase5_1_dashboard_data.py

# 6. Run automated test suites
python -m pytest -q rigor/tests/test_rigor.py kairos_phase5/tests/test_phase5.py kairos_phase5_1/tests/test_phase5_1.py
python -m unittest discover -s m2-physics/tests -q
```

## 2. Optional Online Metadata Probe

```powershell
# Read-only Zenodo API probe (requires internet; NOT required offline!)
python -u scripts/phase5_1/probe_zenodo.py
```

## 3. Preserved Artifacts & Checksums

- **Phase 5 Checkpoints (reused directly, NOT overwritten):** `experiments/phase5/models/SHA256SUMS.txt` (`8` files; all `.pt` verified on load; local `.pkl` excluded from Git per `.gitignore`).
- **Instruction Dataset SHA-256 Identities (raw 66.3 MB CSVs NOT committed to Git):**
  - `wildfire_propagation_dynamics.csv`: `9BA574EABD4491EA2552D77007E8216B4CF21A36571E975CC95F1B588E20F117`
  - `wildfire_simulation_instruct (1).csv`: `58270B39E661EB0BFC712E58D23B8CF0E9143BDD2617D2C07027F0141D19C203`
- **Historical Phase 5 Baseline:** Preserved untouched in `docs/phase5/` and `experiments/phase5/`. All Phase 5.1 corrections live additively in `docs/phase5_1/`, `kairos_phase5_1/`, `scripts/phase5_1/`, and `experiments/phase5_1/`.
- **BLIND Protection:** `BLIND01` and `BLIND02` (`THE BLACKOUT`) remain untouched and excluded from all training, tuning, calibration, and feature selection.
