# KAIROS — Contribution Inventory (`kairos/full-project-integration`)

**Integration Date:** `2026-12-21` | **Starting Branch / HEAD:** `kairos/unified-integration` @ `d15e456a5cc641067ff4067888e91e419dcf41df` (which preserves Phase 5.1 `4c31ccaa904a057e04095ffbbb5c02b4bd69765f` intact as its ancestor) | **Destination Branch:** `kairos/full-project-integration` (**local only, not pushed**).

## Complete Remote & Local Branch Accounting (`13` Branches)

| Source Branch | Latest SHA | Relationship vs Phase 5.1 (`4c31cca`) | Key Components | Integration Status | Conflicts / Blockers | Final Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `origin/main` | `27dd0bd` | Ancestor | Frozen `CONTRACT_v0.1.md`, repo scaffolding, CI baseline | Already present | None (`main` untouched) | **Included** |
| `origin/m1/data-pipeline` | `31d505e` | Ancestor | L1 data pipeline, provenance, cleaning, conformal & trust audits | Already present | 3 local test files require `duckdb` (absent locally) | **Included** |
| `origin/m1/ml2-models` | `714771e` | Ancestor (tag `m1-ml2-v1.0`) | `FireMAE v1/v2`, `DataDefectModel`, `RegimeEncoder`, `FireNP`, export parity | Already present | Preserved v1 + v2 untouched | **Included** |
| `origin/m2/physics-world-model` | `0b62d78` | **4 new commits** (`6ed0144`, `2b4c3c2`, `c68161a`, `0b62d78`; tags `m2-v0.1`, `m2-v0.2`, `m2-v1.0`) | Offline Rust reality engine (S5), Rust arrival-field planner (S6), Rust particle filter (S7), Track B S8 eval (`192` rows), vendored Cargo crates | **Newly integrated** (merge `e85978a`) | Auto-merged `.gitignore`; `cargo`/`rustc` absent on this Windows host (Linux/CI verified) | **Included** (honest arrival-MAE & low-ESS findings preserved) |
| `origin/m3/witness-core` | `5cbf66e` | **1 new commit** (third-pass audit `B-01..B-37`) | Min-cut/dual-graph `rust/cut`, Julia HiGHS oracle (`2,000/2,000` 0 disagreements), Kani proofs (`3/3`), hardened Python policy/assignment/replan/contract | **Newly integrated** (merge `665d575`) | 5 Python tests require built `witness-cut` binary (absent on Windows host) | **Included** |
| `origin/m3/ml-dispatcher` | `e21d7f5` | **1 new commit** (edge-case audit `#1–#23`, regenerated T0 artifacts) | `AlphaFire`, `WorldModel`, `Adversarial`, `MAPPO`, `Distilled`, dynamic-batch ONNX export, `test_regressions.py` | **Newly integrated** (merge `d15e456`) | Flips verdicts vs `8d3eff9` (M10 `KILL/MARGINAL`, M11 & Distilled `SURVIVE`); both preserved | **Included** |
| `origin/m4/platform-foundation` | `d5b1fe7` | Ancestor (PR #1 open) | `witness-validate`, CRN harness, offline UI, `replay.html`, twist drills | Already present | PR #1 left open untouched | **Included** |
| `origin/kairos/integration` | `4ef4128` | Ancestor (PR #2 open) | Unified M1–M4 merge, NPZ bytes fix, RNG parity fix, CI green | Already present | PR #2 left open untouched | **Included** |
| `origin/kairos/rigor-gap-gates` | `50bea39` | Ancestor (PR #3 open) | 8 `rigor/` modules, Phase 3/4 public multimodal reports, `submission/`, `THE BLACKOUT` | Already present | PR #3 left open untouched | **Included** |
| `origin/kairos/phase5-multievent-integration` | `762c525` | Ancestor (PR #5 open) | 42-event corpus, `kairos_phase5/`, L1–L7 contract, `kairos_master.html` | Already present | PR #5 left open untouched | **Included** |
| `origin/kairos/phase5-reliability-closure` | `4c31cca` | Baseline (PR #4 open) | Rothermel-matched `fast_rothermel.py`, calibrated hybrid, PPC/conformal repair, VOI/Shapley, segregated 2-CSV instruction layer | Baseline | PR #4 left open untouched | **Included** |
| `origin/kairos/phase5-real-event-validation` | `612d36e` | 2 commits (`55cb5f1`, `612d36e`) | `kairos_phase5_2/`, `361` real EU events (`PT-FireSprd v2.0` + `NW Europe`), inverse-crime audit, frozen zero-retraining eval, dashboard Phase 5.2 section | Already present on `d15e456` | Raw Zenodo archives Git-ignored (`240 MB` > `100 MB` limit) | **Included** |
| `origin/kairos/unified-integration` | `d15e456` | HEAD at start | Link-all branch uniting all 12 prior remote branches | Base of this branch | None | **Included** |

## Explicitly Excluded Contributions / Files
- **`wildfire_multimodal_instruct.csv`:** Completely excluded (`0` occurrences verified via `git grep` and unit test). Only `wildfire_propagation_dynamics.csv` and `wildfire_simulation_instruct (1).csv` are retained in the segregated `INSTRUCTIONAL TEXT` layer.
- **Large raw third-party/public archives & virtual environments:** `data/public/` (`760.28 MB`), `data/real_progression/` (`557.85 MB`, contains `240.17 MB` ZIP exceeding GitHub's `100 MB` limit), `.venv-kairos-train/` (`127.34 MB`), `KAIROS_FINAL_SUBMISSION.zip` (`8.26 MB`), `m4-platform/work/`, and local-only `data/blackout/` (`17.50 MB`), `data/external_user_dataset/README_RESERVED.md`, and 6 local `.pkl` files (`~3.5 MB`) remain preserved untouched on disk and excluded from Git.
- **No branch deleted, no force-push, no PR closed, `main` unchanged (`27dd0bd`).**
