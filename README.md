# KAIROS

Monorepo for the KAIROS project.

## Repository Layout

| Path | Owner | Notes |
| --- | --- | --- |
| `contracts/` | All 4 members | Frozen `CONTRACT_v0.1.md`. Change only by PR with all 4 approvals. |
| `m1-data/` | Member 1 | Data module (use manifest + generator script — no large binaries in git). |
| `m2-physics/` | Member 2 | Physics module. |
| `m3-decision/` | Member 3 | Decision module. |
| `m4-platform/` | Member 4 | Platform module. |
| `integration/` | All 4 members | Empty until Part C. |
| `CODEOWNERS` | All 4 members | Placeholder handles until replaced with real GitHub usernames. |

## Working Rules

- **Branches:** One branch per task named `m{N}/{short-topic}`. Never push directly to `main`.
- **Pull requests & review ring:** PR into `main` with 1 review from the next member in the ring (`M1 -> M2 -> M3 -> M4 -> M1`). Reviews check **contract conformance** and **offline compliance** only. Changes under `contracts/` require approval from all 4 members.
- **Commits:** Commit small and often; push after every green test. Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- **Milestones:** Tag each module milestone as `m{N}-v0.1`, `m{N}-v0.2`, ...
- **Cross-module requests:** Never edit another member's folder. Open an issue labelled `contract-change` or `request`.
- **Offline verification:** Every module must pass both commands from a clean clone, offline:
  ```bash
  make -C m{N}-<name> test
  make -C m{N}-<name> conformance
  ```
- **CI:** Path-filtered per module folder; any change under `contracts/` runs all four modules.
- **Secrets & data:** No secrets and no large binaries in git. Use a manifest plus a generator script for datasets.

## Quick Start (Unified `kairos/integration` Branch)

1. **Dependencies (offline Python 3.11 environment):**
   - Core/ML: `numpy`, `scipy`, `matplotlib`, `jsonschema`, `pyarrow`, `pandas`, `pytest`, `PyYAML`, `torch` (CPU), `scikit-learn`, `lightgbm`, `xgboost`, `onnxruntime`.
   - Optional/subsystem-specific: `duckdb` (for `m1-data` provenance tests), `onnx` (for `m3-decision/ml` export-parity test), `cargo`/`rustc` (for `m3-decision/rust` `witness-cut` binary and M2 Rust builds), `julia`, `make`.
2. **Models & Artifacts:**
   - Unified registry & availability: [KAIROS_MODEL_REGISTRY.json](KAIROS_MODEL_REGISTRY.json) and [KAIROS_MODEL_AVAILABILITY.md](KAIROS_MODEL_AVAILABILITY.md) (all M1, M2, and M3 models with provenance tags, checksums, and verdicts).
   - M1/M2 trained weights & TorchScript CPU artifacts live under `m1-data/ml/artifacts/` and `m2-physics/ml/artifacts/` (`ok=51, fail=0` SHA-256 verified).
   - All 5 M3 `.pt` checkpoints are regenerated offline under git-ignored `m3-decision/ml/work/weights/` (`regen_pt_manifest.json`); regenerating `.onnx` requires `onnx` + `onnxscript` (`python m3-decision/ml/tools/train_all.py --tier T0`).
   - All ML models are tagged `simulated-trained`; no real-world wildfire validation dataset is present.
3. **Run Tests Offline (Windows PowerShell / cross-platform Python):**
   ```powershell
   # M1 ML (25 passed)
   cd m1-data/ml; python -m pytest -q
   # M2 Physics Reference Engine (19 passed, pure stdlib)
   cd m2-physics; python -m unittest discover -s tests -v
   # M2 ML (6 passed)
   cd m2-physics/ml; python -m pytest -q
   # M3 Core (57 passed, 2 skipped; 3 tests require unbuilt Rust witness-cut binary)
   cd m3-decision; python -m pytest -q tests
   # M3 ML (16 passed when ignoring onnx test_s8_export_parity.py)
   cd m3-decision/ml; python -m pytest -q --ignore=tests/test_s8_export_parity.py tests
   # M4 Platform (22 passed)
   cd m4-platform; python -m pytest -q
   # M1 Data (30 passed when ignoring 3 duckdb-dependent provenance tests)
   cd m1-data; python -m pytest -q --ignore=tests/test_conformance.py --ignore=tests/test_regressions.py --ignore=tests/test_s5_provenance.py --ignore=ml
   ```
4. **Validate Contract Files & Launch Platform Replay:**
   ```powershell
   python m4-platform/tools/witness_validate.py <file.npz|file.json>
   ```
   See [KAIROS_GITHUB_INTEGRATION_REPORT.md](KAIROS_GITHUB_INTEGRATION_REPORT.md) and [KAIROS_SYSTEM_INTEGRATION_MAP.md](KAIROS_SYSTEM_INTEGRATION_MAP.md) for merge provenance, cross-module interoperability notes, and full verification status.

## GitHub Setup Checklist

Before pushing and collaborating:

1. Replace `@m1-owner` … `@m4-owner` in [CODEOWNERS](CODEOWNERS) with real GitHub usernames.
2. Create the GitHub repository and add it as `origin`:
   ```bash
   git remote add origin <repo-url>
   git push -u origin main
   ```
3. Configure branch protection on `main`:
   - Require pull request reviews before merging (1 approval; enforce code owner review for `contracts/`).
   - Require status checks from CI to pass.
   - Disallow direct pushes / force pushes.
4. Create repository issue labels: `contract-change` and `request`.
