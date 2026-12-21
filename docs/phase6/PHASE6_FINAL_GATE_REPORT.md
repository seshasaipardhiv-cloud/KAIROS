# Phase 6 — Final Gate Report

**Branch:** `kairos/phase6-scientific-recovery`
**Isolated Worktree:** `c:\Users\sesha\KAIROS-phase6`
**Baseline Commit:** `54204e2f9ed4ea986fdd58e17cc1612d47e3c78f` (`origin/main`)
**Live Production Status:** Untouched (`https://kairos-wildfire-digital-twin.onrender.com/` remains on `54204e2` until human PR review/merge)

## 1. Gate Summary Table

| Gate | Title | Verdict | Headline Verified Evidence |
| --- | --- | :---: | --- |
| **G1** | Phase 5.2 Baseline Reproduction | **`PASS`** | Exact match (`true`) on all 4 cohorts + SHA-256 frozen manifest (`7` files) |
| **G2** | Portugal Overprediction Recovery | **`PASS`** | `k_ros=0.40` (train-only `n=16`): median area err `+222.4% → +41.4%`, `Winkler90` `9,610 → 1,202 ha`, exact `trcal=26` conformal `cov90=1.000` (`ΔIoU CI95` crosses 0 disclosed) |
| **G3** | NW Europe Baseline & Model Audit | **`PARTIAL`** | Zero-shot `k_ros=0.40` boosts `T2b` `0.281 → 0.401` (`+42.9%`), but `B0` Persistence (`0.500`) still wins overall; `T1` beats `B0` on `growth > 1.5×` (`0.317 vs 0.300`) |
| **G4** | Cross-Region Generalisation | **`PARTIAL`** | Extreme shift (`temp SMD=+2.84`, `RH SMD=-2.48`); `PT` forward improves (`R²=+0.44`); zero-shot fails both ways; `k=5` few-shot diagnostic isolated clearly |
| **G5** | Track B Particle-Filter Recovery | **`PASS`** | Python mirror (`96` runs/arm, `480` total): `PF_tempered_rejuv_M64` cuts low-ESS `2→0/96`, resamplings `146→34`, missed arrivals `-34.7%`, `arr MAE 7.39→7.13 min` (`4.81` at `p≥0.30`) |
| **G6** | Real GPU Execution & PyTorch Audit | **`PARTIAL`** | RTX 5050 Laptop GPU (`8,151 MiB`) detected; global `torch 2.14.1+cpu`; Blackwell wheel `2,625.6 MiB` identified & deferred; `gpu_inference_verified=false` |
| **G7** | Master Console Status & Charts Repair | **`PASS`** | Conflated badge replaced with 5 separated status dims + 6 evidence classes + 7 interactive offline Canvas charts fed automatically from `phase6_data.json` |
| **G8** | Registry, Reports, Verification & PR | **`PASS`** | `KAIROS_UNIFIED_MODEL_REGISTRY_V2.json` updated (non-destructively), 8 reports authored, tests + `node --check` + local offline browser verification + reviewable PR |

## 2. Reports Index (`docs/phase6/`)

1. [PHASE6_BASELINE_REPRODUCTION.md](PHASE6_BASELINE_REPRODUCTION.md)
2. [PORTUGAL_OVERPREDICTION_RECOVERY.md](PORTUGAL_OVERPREDICTION_RECOVERY.md)
3. [NORTHWEST_EUROPE_MODEL_AUDIT.md](NORTHWEST_EUROPE_MODEL_AUDIT.md)
4. [CROSS_REGION_GENERALISATION.md](CROSS_REGION_GENERALISATION.md)
5. [PARTICLE_FILTER_RECOVERY.md](PARTICLE_FILTER_RECOVERY.md)
6. [GPU_EXECUTION_AUDIT.md](GPU_EXECUTION_AUDIT.md)
7. [SCIENTIFIC_MODEL_COMPARISON.md](SCIENTIFIC_MODEL_COMPARISON.md)
8. [PHASE6_FINAL_GATE_REPORT.md](PHASE6_FINAL_GATE_REPORT.md)

## 3. Automated Verification Results (Phase 6 Worktree)

- **Pytest suite** (`kairos_phase6`, `rigor`, `phase5`, `phase5_1`, `phase5_2`, `tests/integration/test_unified_integration.py`): **`45 passed, 1 skipped, 1 expected failure`** in `111.61 s` — the single failure (`test_phase5_checkpoint_sha256_integrity`) requires git-ignored `experiments/phase5/models/best_dl_ensemble_seed102.pt`, which is verified present in the main checkout `c:\Users\sesha\KAIROS` and absent from clean worktrees.
- **`m2-physics/tests` unittest:** **`19/19 passed`** (`0.082 s`).
- **Static & syntax checks:** `node --check` exit `0`; all 4 JSON bundles valid; `0` external URLs in `kairos_master.html`; `0` secret/conflict-marker/trailing-whitespace hits across Phase 6 files.
- **Offline browser verification (`http://127.0.0.1:8081/kairos_master.html`):** HTTP `200` on HTML + all 5 JSON bundles, `0` console errors, `0` 404s, `0` external requests, 5 separated status cards populated, 6 evidence classes present, 6 Gate cards rendered, 7 Canvas charts rendered and interactive controls tested.

## 4. Preservation Guarantees

- `c:\Users\sesha\KAIROS` working tree, `data/blackout/`, `data/external_user_dataset/`, `data/real_progression/`, `data/public/`, 6 local `.pkl` checkpoints, `m4-platform/work/`, `.venv-kairos-train/`, `stash@{0}`, and `docs/integration/POST_MERGE_REPOSITORY_AUDIT.md` remain completely untouched.
- Zero historical Phase 5 / 5.1 / 5.2 metrics, model cards, or checkpoints were overwritten.
- Zero changes pushed to `main`; Phase 6 is isolated in its own reviewable Pull Request.

## 5. Recommended Next Research Steps (Post-Phase 6)

1. Port `(obs_sigma=0.35, resample_thr=0.40, wind rejuvenation, M=64)` into `m2-physics/rust/filter/` and verify on Linux CI with `cargo`.
2. Add fuel-class / moisture-regime priors for temperate NW Europe so moist events do not collapse ensemble spread to `0.0 ha`.
3. Acquire larger independent multi-region cohorts (including tropical/subtropical regimes before any Western Ghats claim) so finite-sample split conformal intervals become operationally sharp (`< 1,000 ha` instead of `16,652 ha`).
4. Optionally install `torch==2.11.0+cu128` inside `.venv-kairos-train` when online and run logged CPU-vs-CUDA parity benchmarks.
