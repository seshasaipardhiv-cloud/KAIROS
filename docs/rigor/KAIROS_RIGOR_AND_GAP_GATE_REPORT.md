# KAIROS Scientific Rigor & Deep-Learning Gap-Gate Report

> **Branch:** `kairos/rigor-gap-gates` (local branch off `origin/kairos/integration` @ `4ef4128`; **not committed, not pushed**).
> **PR #2 (`kairos/integration` → `main`):** Untouched (`OPEN`, 6/6 CI green). **PR #1:** Untouched (`OPEN`).
> **No new N1–N4 neural networks were trained during this execution.**

## A. Baseline Inventory

Full inventory recorded in [baseline_inventory.md](baseline_inventory.md). Key findings:
- **Models & solvers:** `14` registry entries (`13` ML models + `DiffEikonal`) plus pure-stdlib `m2-physics/py/engine.py`.
- **Extended (not duplicated):** `m1-data/src/witness_data/predict/calibration.py:split_conformal_risk_control` (binary conformal), `m4-platform` LOO credit concept (upgraded to real evaluator + exact Shapley `<= 8`), `m3-decision/witness_m3/pathing.py` cost/slope rules (extended to time-dependent fire-arrival reachability).
- **Newly added (previously missing):** `rigor/ppc.py`, `rigor/voi.py`, `rigor/scenario_grammar.py`, `rigor/failure_taxonomy.py`, `rigor/deployment.py`.

## B. Compute & Data Readiness

- **Compute ([compute_environment.md](compute_environment.md)):** Physical GPU **YES** (`NVIDIA GeForce RTX 5050 Laptop GPU`, `8,151 MiB` VRAM, Driver `610.74`, CUDA UMD `13.3`), but installed PyTorch is **`2.14.1+cpu`** (`cuda_available=False`). Effective current tier: **`T0` CPU-only** (`Intel Core 7 240H`, `15.71 GiB` total RAM, `1.83 GiB` free at snapshot).
- **Paired forecast–observation data ([paired_data_audit.md](paired_data_audit.md)):** **`NO`** — `0` real wildfire events, `0` real `.nc/.tif/.parquet/.geojson` files, `0` forecast `init_time`/`valid_time` pairs; `m1-data/data/` and `m1-data/ml/real/` do not exist; `Dinesh.md` does not exist.

## C. Gap-Gate Survival Table

Pre-registered criteria live in [N1_KILL_CRITERIA.md](N1_KILL_CRITERIA.md), [N2_KILL_CRITERIA.md](N2_KILL_CRITERIA.md), [N3_KILL_CRITERIA.md](N3_KILL_CRITERIA.md), and [N4_KILL_CRITERIA.md](N4_KILL_CRITERIA.md). Exact JSON metrics live in [gap_gate_results.json](results/gap_gate_results.json).

| Candidate | Gap Test | Data Ready | Verdict | Key Measured Evidence | Next Action |
| --- | --- | :---: | :---: | --- | --- |
| **N1** | Residual predictability | **NO** (0 real events) | **`BLOCKED`** *(real)* | Synthetic diagnostic only (`16` train / `12` eval events): `MAE` `115.63 -> 79.15 min` (`+31.54%`, 95% CI `[10.99, 68.99]`), **but** within-event `R²_res = -1.5392 [-2.4851, -0.6284]` (mean-shift dominates). | Wait for real wildfire event perimeters; do **not** train real-event N1 on synthetic data. |
| **N2** | CPU sampler latency | **YES** (local `PosteriorGenerator` `weights.pt`) | **`KILL`** | Loaded real `PosteriorGenerator` (`12` steps, `16` particles, `16x16` grid) + `run_defensive_smc`: cold `22.66 ms`, warm median `17.78 ms`, **warm P95 `19.97 ms` ≤ `40.0 ms`** T0 budget (`m3-decision/ml/configs/t0_cpu.yaml:91`); `IoU=0.426` vs plain PF `0.328`. | **Do NOT build N2 distillation.** Re-benchmark only if grid grows to `64x64+` or a tighter budget is added to `replan.py`. |
| **N3** | Ensemble miscalibration | **NO** (0 real pairs) | **`BLOCKED`** *(learned)* | Synthetic PPC (`20` events, `ASSUMED` GP truth): uniform i.i.d. `cov90 = 0.362 [0.321, 0.418]` (KS `p=0.011`, U-shaped rank hist) vs `ASSUMED` GP fallback `cov90 = 0.804 [0.757, 0.859]` (KS `p=0.517`). | Wait for real paired NWP forecast–observation data; label any GP fallback strictly **`ASSUMED`**. |
| **N4** | Suppression-proxy relationship | **NO** (0 real logs; no `Dinesh.md`) | **`BLOCKED`** *(real)* | Synthetic check (`12` eval events): negative control `rho = -0.0113`, planted road suppression `rho = -0.5195` (non-causal). | Wait for real perimeter + operational proxy data; never claim causality from proxies. |
| **N5** | Deployment inventory | **YES** (read-only audit) | **Audited** | `14` registry entries: `13` local `.pt`, `8` local TorchScript, `0` local `.onnx` (M3 ONNX parity passes in CI); `physics_only_fallback_available = True`. | Migrate `m1-data/ml/export.py` off `torch.jit.trace` when ready; keep `"torch<2.15"` pin until then. |

## D. Rigor Feature Status (All 8 Implemented & Tested)

| Feature | Module | Status | Key Test / Demo Evidence |
| --- | --- | :---: | --- |
| 1. Posterior predictive checks | `rigor/ppc.py` | Implemented & tested | Distinguishes calibrated (`cov90` in `[0.80, 0.96]`), overconfident (`<0.50`), and underdispersed (`>0.98`) ensembles; event-blocked KS; [n3_ppc_rank_hist.png](plots/n3_ppc_rank_hist.png). |
| 2. Counterfactual unit credit | `rigor/credit.py` | Implemented & tested | Exact Shapley `<= 8` units (`efficiency_residual = 0.0`, dummy unit credit `= 0.0`); explicitly labelled LOO fallback for `> 8` units; CRN. |
| 3. Conformal posterior sets | `rigor/conformal_posterior.py` | Implemented & tested | Wraps M1 `split_conformal_risk_control` (binary) + event-level arrival-time intervals; rejects overlapping events. |
| 4. Sensitivity analysis | `rigor/sensitivity.py` | Implemented & tested | Paired CRN perturbations (`±20%` spread, `+5 min` latency, `±10%` speed, `±10%` wind); non-mutating; [sensitivity_tornado.png](plots/sensitivity_tornado.png). |
| 5. Decision-unit VOI | `rigor/voi.py` | Implemented & tested | Returns `0.0` for useless sensor; blocks future-data leakage (`t_avail > t_dec`); secondary KL optional. |
| 6. Reproducible scenario grammar | `rigor/scenario_grammar.py` | Implemented & tested | Version `kairos-scenario-grammar-v1.0`, strict `train`/`tune`/`eval`/`stress` seed isolation, C-contiguous `CONTRACT_v0.1` conventions. |
| 7. Reachability analysis | `rigor/reachability.py` | Implemented & tested | Matches exhaustive Bellman-Ford reference identically; respects slope/barrier/fire-arrival safety margin; emits JSON `ui_overlay`. |
| 8. Failure-mode taxonomy | `rigor/failure_taxonomy.py` | Implemented & tested | Multi-label + dominant cause across all 5 modes (`data_provenance`, `observation_inference`, `planning`, `dispatch_execution`, `luck_stochastic` via strict CRN oracle delta). |

## E. Deployment Status (N5)

See [N5_DEPLOYMENT_MATRIX.md](N5_DEPLOYMENT_MATRIX.md). Physics-only pure-stdlib execution (`m2-physics/py/engine.py`) works with zero ML packages or weights (`19/19` tests passing). All local `.pt` weights are git-ignored; ONNX parity for M3 runs in GitHub Actions CI.

## F. Exact Verification Results

| Command | Result | Exit |
| --- | --- | :---: |
| `python -m pytest -v rigor/tests/test_rigor.py` | **10 passed** (2.72s) | `0` |
| `python rigor/run_gap_gates.py` | Wrote JSON + 2 plots cleanly | `0` |
| `cd m2-physics; python -m unittest discover -s tests -q` | **19 passed** (0.038s, physics-only) | `0` |
| `cd m1-data/ml; python -m pytest -q tests/test_conformance.py tests/test_firemae_recovery.py` | **5 passed** (3.10s) | `0` |
| `cd m2-physics/ml; python -m pytest -q` | **6 passed** (1.52s) | `0` |
| `git diff --check` | Clean (no whitespace/conflict errors) | `0` |
| Secret & personal-path scan (`rigor/`, `docs/rigor/`) | `20` files scanned, `secret_hits=0`, `path_hits=0` | `0` |

## G. Limitations & Recommended Next Steps

1. **Kill N2 now** — full-step `PosteriorGenerator` + SMC (`19.97 ms` P95) already beats the `40.0 ms` T0 CPU budget by >2×.
2. **Keep N1, N3, and N4 strictly `BLOCKED` / deferred** until genuine real-world wildfire event perimeters, paired NWP forecast–observation datasets (`init_time`, `valid_time`, CRS), and operational suppression logs are ingested into `m1-data/data/` / `m1-data/ml/real/`.
3. **Claim boundaries preserved:** simulated-trained ≠ real-world validated; synthetic fine-scale truth tests recovery only; conformal coverage is marginal under exchangeability (not a field guarantee); N4 never establishes causality.
4. **Do not begin training N1–N4** until real data arrive and this gap-gate report is reviewed.
