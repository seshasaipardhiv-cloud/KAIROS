# INTERFACE — `m1-data/ml`

## Purpose

Self-supervised spatiotemporal backbone (**FireMAE**) and data-intelligence models (**DataDefectModel**, **RegimeEncoder**, **FireNP**), standalone toy propagator (`toy_sim.py`), deterministic corpus factory, non-ML baselines, evaluation/calibration/ablation/scaling tooling, and offline export/parity checks.

All models are tagged **`simulated-trained`**, run deterministically on CPU, include OOD scoring / physics fallback, and never bypass safety gates or contract validators.

## Inputs Consumed

- `contracts/CONTRACT_v0.1.md` (frozen v0.1)
- `m1-data/src/witness_data/` (reuses M1's synthetic generator, terrain slopes, deterministic NPZ writer, and validators)
- `m1-data/ml/toy_sim.py` (standalone contract-compatible wildfire propagator)
- Optional real-event namespace under `corpus/<name>/real/` (kept strictly separate from `simulated/`)

## Outputs Produced

- `KILL_CRITERIA.md`, `PRIOR_ART.md`, `SURVIVAL_TABLE.md`, `REPORT.md`, `QUESTIONS.md`
- `models/firemae/{size}/config.json` (+ checkpoint weights when trained locally, gitignored if large)
- `artifacts/<model>/`: `model_card.md`, `train_manifest.json`, `metrics.json`, `ablation.json`, `calibration.png`, `scaling_curve.json` (FireMAE & FireNP), `checksums.sha256`
- `results/survival_table.json` & `SURVIVAL_TABLE.md`

## How to Run (Offline)

```bash
make -C m1-data/ml test
make -C m1-data/ml conformance
make -C m1-data/ml corpus
make -C m1-data/ml train-all
```

On Windows without `make` (run from `m1-data/ml/`):

```powershell
python -m pytest -q tests
python -m unittest discover -s tests -p "test_conformance.py" -v
python tools/run_all.py --out artifacts --tier T0
```
