# N3 Kill Criteria — Forecast-Error Ensemble Generator

> **Status:** Pre-registered **before** executing the N3 gap test (`2026-12-20`).

1. **Scientific hypothesis:** The existing uniform-perturbation weather ensemble produces poorly calibrated spatial/temporal uncertainty relative to true correlated weather errors.
2. **Exact gap being tested:** Does posterior predictive checking (`rigor/ppc.py`) expose systematic miscalibration (U-shaped / dome-shaped rank histogram, coverage error, weak spread–skill correlation, ignored spatial/temporal error correlation) in the uniform-perturbation ensemble?
3. **Baseline methods:**
   - Primary baseline: Existing uniform-perturbation ensemble (independent i.i.d. perturbations per tick/cell).
   - Non-learned correlated fallback (`ASSUMED` error structure, **not** empirically learned): Gaussian-process (RBF kernel) correlated-error generator (`rigor/ppc.py`).
   - Learned N3 model: **Forbidden** while `paired_data_audit.md` reports `NO` real paired forecast–observation data.
4. **Dataset and inclusion criteria:**
   - **Real paired forecast–observation data:** **NONE available** (`paired_data_audit.md`). Learned N3 is therefore **`BLOCKED`**.
   - **Synthetic PPC gap test (`ASSUMED` error structure):** Held-out synthetic events where true weather errors follow (a) i.i.d. uniform (control), and (b) spatially/temporally correlated GP errors (stress case).
5. **Event-disjoint split strategy:** Complete event/scenario separation; rank histograms and coverage aggregated with event-blocked resampling.
6. **Primary metric:** Event-blocked rank-histogram uniformity ($\chi^2$ p-value / normalized entropy or KS distance from `Uniform(0, 1)` on randomized PIT values) and empirical 90% interval coverage error `|cov90 - 0.90|`.
7. **Secondary metrics:** Interval width, spread–skill correlation (Spearman/Pearson), spatial & temporal error autocorrelation, downstream planning-objective delta (`Delta J`).
8. **Pre-registered pass threshold (for real-data gate once paired data arrive):**
   - Uniform-perturbation ensemble exhibits **`|cov90 - 0.90| > 0.08`** OR **PIT KS p-value `< 0.01`** on event-blocked held-out pairs **AND** a correlated generator closes `>= 50%` of the coverage/PIT gap.
   - **Real-world N3 pass:** `UNSET` / **`BLOCKED`** (requires genuine paired forecast–observation data with `init_time`, `valid_time`, observed wind/moisture, and CRS).
9. **Kill threshold:** Existing uniform-perturbation ensemble satisfies `|cov90 - 0.90| <= 0.05` AND event-blocked PIT KS p-value `>= 0.05` (adequately calibrated).
10. **Uncertainty estimation method:** Event-level cluster bootstrap (`n_boot=1000`) — never treating neighbouring pixels as independent observations.
11. **Data leakage checks:** Zero parameter fitting on evaluation events; GP correlation length/scale explicitly tagged `ASSUMED`, not fit to test outcomes.
12. **Compute requirements:** T0 CPU (`< 15 s`).
13. **Known identifiability limitations:** Synthetic correlated-error experiments verify that our PPC *detects* miscalibration — they do **not** establish the true error structure of real meteorological forecasts.
14. **Conditions under which N3 must NOT be built:**
    - Paired real forecast–observation data are absent (current state: **`BLOCKED`** for learned N3).
    - Existing uniform-perturbation ensemble is already adequately calibrated under event-blocked PPC.
