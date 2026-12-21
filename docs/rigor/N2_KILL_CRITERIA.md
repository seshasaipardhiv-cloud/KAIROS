# N2 Kill Criteria — Few-Step Distilled Posterior Sampler

> **Status:** Pre-registered **before** executing the N2 latency benchmark (`2026-12-20`).

1. **Scientific hypothesis:** The existing `PosteriorGenerator` (`m2-physics/ml/models/posterior_generator.py`) + defensive SMC sampler is too slow on **CPU (`T0`)** to meet the project's real decision-step latency budget.
2. **Exact gap being tested:** Does full-step sampling + SMC exceed the repository's documented CPU latency budget?
3. **Baseline methods & real budget discovered:**
   - Full-step sampler: `PosteriorGenerator` (`m2-physics/ml/models/posterior_generator.py`, `15,653` params, `8` denoising/flow steps) + `run_defensive_smc` (`m2-physics/ml/smc.py`).
   - Simple baseline: `run_plain_pf` (`m2-physics/ml/smc.py`, plain particle filter).
   - **Discovered repository latency budget:** `m3-decision/ml/configs/t0_cpu.yaml:91` sets `eval.latency_budget_ms: 40.0` ms per decision step on T0 CPU. *(Note: `m3-decision/witness_m3/replan.py` has **no** separate wall-clock replan budget — only trigger thresholds and `cooldown_steps: 2`.)* We do **not** invent a separate replan budget.
4. **Dataset and inclusion criteria:** Fixed deterministic conditioning cases generated via `rigor/scenario_grammar.py` (fixed grid/observation masks across `clear`, `partial_cloud`, and `all_cloud` regimes), reproducible seeds.
5. **Split strategy:** Benchmark uses fixed held-out conditioning cases (no training performed).
6. **Primary metric:** Warm **P95** wall-clock sampling latency (`ms`) on T0 CPU for a posterior batch (`n_samples = 16`, `n_particles = 24`) compared directly against `40.0 ms`.
7. **Secondary metrics:** Cold-start latency (`ms`), warm median latency (`ms`), peak Python heap allocation (`tracemalloc`), samples/sec, effective sample size per second (`ESS/s`), IoU, arrival MAE, empirical 90% coverage.
8. **Pre-registered pass threshold (justifies considering N2 distillation):** Warm **P95 latency `> 40.0 ms`** on T0 CPU **at realistic inference sample count (`n=16`–`32`)** *while* achieving better IoU/MAE than `run_plain_pf` (meaning the slowness is a genuine bottleneck worth distilling).
9. **Kill threshold:** Warm **P95 latency `<= 40.0 ms`** on T0 CPU with acceptable distributional quality (e.g. `ESS_ratio >= 0.30` and beating `run_plain_pf` on IoU/MAE). If the full-step sampler already meets the real CPU budget, **KILL N2**.
10. **Uncertainty estimation method:** Repeat timing across `25` warm runs per conditioning case (after `3` cold/warmup runs); report median, IQR, P95, and max.
11. **Data leakage checks:** Fixed seeds, zero parameter fitting, identical observations fed to both `PosteriorGenerator` and `run_plain_pf`.
12. **Compute requirements:** T0 CPU (`Intel Core 7 240H`), PyTorch `2.14.1+cpu`.
13. **Known identifiability limitations:** Latency is measured for the current `15,653`-param T0 model on synthetic grid size (`16x16` and `32x32`); larger T1 architectures (`30M–100M` params) or `64x64+` grids would require re-benchmarking.
14. **Conditions under which N2 must NOT be built:** Full-step `PosteriorGenerator` + SMC already satisfies the `40.0 ms` T0 CPU budget (with adequate `ESS/s` and quality) at current operational sizes.
