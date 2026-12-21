# Model 6 — `DiffEikonal` (Differentiable Physics Solver)

- **Type:** Differentiable physics solver (NOT ML-trained)
- **Verdict:** **`VALIDATED`**
- **Finite-diff gradient rel error:** `0.00006` (autograd `-62.6831` vs fd `-62.6869`)
- **Temp bias (`tau=0.02` vs Dijkstra):** MAE `0.2422` min, signed bias `-0.2422` min
- **Calibration vs black-box (equal wall-clock):** GD err `0.0568` (40 steps) vs BB err `0.0068` (161 evals)
- **Fireline placement relaxation gap:** `-0.017` assets (saved `6.0` vs no line)
