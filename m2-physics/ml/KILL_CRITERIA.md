# KILL_CRITERIA — `m2-physics/ml` (Written BEFORE Training)

> **Rule:** Physics stays the judge. Every learned component is evaluated strictly against a committed non-ML reference solver/baseline on **scenario-disjoint** splits (`simulated-trained`).

## Model 6 — `DiffEikonal` (Differentiable Physics Solver — NOT ML-trained)

- **Baseline:** `toy_planner.mtt_dijkstra` (exact discrete anisotropic 8-neighbor shortest-path solver).
- **Numerical checks (Pass/Fail):**
  1. Isotropic uniform ROS analytical error (`d(x, ign) / R`).
  2. Finite-difference gradient check (cosine similarity >= `0.95` or max rel error documented).
  3. Monotonicity & positivity (`T >= 0`, `T(ign) = 0`).
  4. Resolution convergence check (`12x12` vs `24x24`).
  5. Relaxation temperature bias curve (`tau in {0.02, 0.08, 0.25, 0.8}`).
- **Gradient uses:**
  - (a) ROS multiplier calibration vs black-box evolutionary/random-search baseline at **equal wall-clock**.
  - (b) Relaxed fireline placement (`s in [0, 1]`) rounded to discrete feasible line; report relaxation gap.

## Model 5 — `EikonalOperator` (Neural Anisotropic Eikonal Operator)

- **Baseline:** `toy_planner.mtt_dijkstra` (exact accuracy & batched CPU throughput).
- **Metrics:** Arrival MAE (min), RMSE, weak eikonal residual, batched CPU throughput (`fields/sec` vs Dijkstra).
- **Minimum margin to KEEP:** Test arrival MAE <= `2.5` min **AND** batched CPU throughput **> `1.0x`** Dijkstra planner at that error.
- **Stop rule:** Mark **`PARTIAL`** if accurate but slower than Dijkstra on CPU, or **`DROPPED`** if inaccurate and slower.

## Model 7 — `PosteriorGenerator` (Conditional Flow Matching) + SMC Correction

- **Baseline:** Plain prior particle filter (exact physics likelihood on observed cells only) at **equal compute/particle budget**.
- **Metrics:**
  1. Exact-posterior toy unbiasedness check (mean/var error vs analytical posterior).
  2. Effective sample size (`ESS`), `ESS/sec`.
  3. Active-fire `IoU`, arrival MAE, 90% interval coverage vs plain particle filter.
- **Minimum margin to KEEP:** Passes exact-posterior check AND matches/beats plain particle filter on IoU or arrival MAE at equal compute without violating unobserved-cell neutrality.
- **Stop rule:** Mark **`PARTIAL`** if generator improves samples/guidance without beating plain PF on ESS/s or MAE; **`DROPPED`** if worse across all metrics.
