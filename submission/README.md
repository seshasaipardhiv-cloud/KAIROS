# KAIROS Final Submission Package (`submission/`)

Complete, frozen, offline-reproducible submission bundle for **KAIROS: An Evidence-Scoped Wildfire Digital Twin**.

- **Branch / Base Commit:** Frozen snapshot from `kairos/rigor-gap-gates` @ `4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`.
- **Post-snapshot updates:** Subsequent Phase 6 analyses, M3 ML regeneration (`c9366cb` / `m3-decision/ml/artifacts/MANIFEST.json`), offline `m3-decision/rust` crate vendoring, and audit remediation live in `docs/phase6/`, `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json`, and `KAIROS_FINAL_SUBMISSION_MANIFEST.csv`.

## Contents
| Path | Description |
|---|---|
| [QUICK_START.md](QUICK_START.md) | 60-second offline evaluator path |
| [FINAL_RESULTS_AND_CONTRIBUTIONS.md](FINAL_RESULTS_AND_CONTRIBUTIONS.md) | Principal contributions matrix, authoritative results, negative findings & reconciliations |
| [REPRODUCIBILITY_GUIDE.md](REPRODUCIBILITY_GUIDE.md) | Exact scripts, recorded test results, and excluded binary policy |
| [DATA_AND_MODEL_ATTRIBUTION.md](DATA_AND_MODEL_ATTRIBUTION.md) | Licenses (`CC BY 4.0`, `CC BY-SA 4.0`, US Gov PD) and citations |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | Explicit scientific & deployment boundaries |
| [paper/KAIROS_RESEARCH_PAPER.md](paper/KAIROS_RESEARCH_PAPER.md) | Full 22-section research manuscript (+ `.pdf`) |
| [presentation/KAIROS_FINAL_PRESENTATION.pptx](presentation/KAIROS_FINAL_PRESENTATION.pptx) | 18-slide final presentation (+ `.pdf`) |
| [architecture/](architecture/) | 7-layer architecture & contract data/inference flow diagrams (PNG + SVG) |
| [model_cards/](model_cards/) | Consolidated inventory + individual model cards (core + Phase 3 + Phase 4) |
| [results/](results/) | Consolidated experiment ledger (JSON + CSV), 8-sheet catalog XLSX, authentic plots |
| [demo/DEMO_WALKTHROUGH.md](demo/DEMO_WALKTHROUGH.md) | 10-step walkthrough & replay guide |
| [manifests/](manifests/) | Dataset manifest, 89-file checkpoint SHA-256 manifest, Sen2Fire reconciliation |
