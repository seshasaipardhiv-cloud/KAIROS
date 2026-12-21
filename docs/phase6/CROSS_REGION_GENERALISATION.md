# Phase 6 — Cross-Region Generalisation & Distribution Shift (G4)

**Gate Verdict:** `PARTIAL` (severe distribution shift quantified; zero-shot transfer fails in both directions; `k=5` few-shot diagnostic helps weakly)
**Evidence Scope:** `PT-FireSprd v2.0 (n=50)` ↔ `NW Europe VIIRS (n=24)` area-growth tabular diagnostic (`log(area_1 / area_0)`)

## 1. Climate, Scale & Target Distribution Shift (`PT` vs `NWE`)

| Feature | PT Mean | NWE Mean | SMD (`PT − NWE`) | KS Statistic | Severity |
| --- | ---: | ---: | ---: | ---: | --- |
| `temp_0` (°C) | 28.429 | 9.852 | **`+2.837`** | **`0.898`** | Extreme |
| `rh_0` (%) | 29.647 | 68.890 | **`-2.483`** | **`0.858`** | Extreme |
| `log_dt_h` | 1.407 | 2.425 | **`-1.396`** | **`0.652`** | Severe |
| `log_area_0` | 3.243 | 4.781 | **`-1.009`** | 0.438 | Severe |
| `target_log_growth` | 2.018 | 0.889 | **`+0.813`** | 0.387 | Large |
| `ws_0` (m/s) | 4.305 | 3.811 | `+0.245` | 0.265 | Mild |

Portugal fires are **hot, dry, small-initial-area, short-interval, fast-growing** Mediterranean events (`28.4°C`, `29.6% RH`). Northwest Europe fires are **cool, humid, large-initial-area, long-interval, slower-growing** temperate events (`9.9°C`, `68.9% RH`). With `KS = 0.898` on temperature and `0.858` on relative humidity, the two covariate distributions are nearly disjoint.

## 2. Transfer Matrix (MAE of `log(area_1 / area_0)`, ↓ better)

| Experiment | Split (`train→test`) | `k` Few-Shot | `Persist=0` MAE | Train-Med MAE | Model MAE | Model `R²` | Beats Train-Med | Beats `Persist=0` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `pt_forward_raw_ridge_a5` | `26→24` | 0 | 1.8437 | 1.1896 | 1.1919 | `+0.1928` | NO | YES |
| **`pt_forward_std_ridge_a10`** | `26→24` | **0** | 1.8437 | 1.1896 | **0.9461** | **`+0.4405`** | **YES** | **YES** |
| `pt_to_nwe_raw_ridge_a5` | `50→24` | 0 | **0.8886** | 0.9199 | 0.9578 | `-0.7746` | NO | NO |
| `pt_to_nwe_std_ridge_a10` | `50→24` | 0 | **0.8886** | 0.9199 | 1.5268 | `-2.4925` | NO | NO |
| `pt_to_nwe_shrunken_a50` | `50→24` | 0 | **0.8886** | 0.9199 | 1.2909 | `-1.4796` | NO | NO |
| `pt_to_nwe_core3_phys_a20` | `50→24` | 0 | **0.8886** | 0.9199 | 1.0808 | `-1.0183` | NO | NO |
| `pt_to_nwe_fewshot_k5_diag`\* | `50→19` | **5\*** | 0.7333 | 0.8590 | 0.7160 | `-0.7002` | YES | YES |
| `nwe_to_pt_raw_ridge_a5` | `24→24` | 0 | 1.8437 | 1.3921 | 1.5758 | `-0.6442` | NO | YES |
| `nwe_to_pt_std_ridge_a10` | `24→24` | 0 | 1.8437 | 1.3921 | 1.9489 | `-1.1954` | NO | NO |
| `nwe_to_pt_shrunken_a50` | `24→24` | 0 | 1.8437 | 1.3921 | 1.3758 | `-0.5324` | YES | YES |
| `nwe_to_pt_fewshot_k5_diag`\* | `24→19` | **5\*** | 1.8325 | 1.3881 | 1.0231 | **`+0.0994`** | YES | YES |

*\*Explicit separation:* `fewshot_k5_diag` exposes 5 target-region events for target-domain adaptation and evaluates on the remaining `n_test = 19` events. It is **NOT** zero-shot transfer.

## 3. Core Scientific Findings

1. **In-region forward-time modeling improved:** Standardizing features + stronger Ridge regularization (`α=10`) lifted `PT forward-time` from `R² = +0.1928` (`MAE 1.1919`, worse than train median) to **`R² = +0.4405` (`MAE 0.9461`)**.
2. **Standardization worsens extrapolated zero-shot transfer:** `std_ridge_a10` **degraded** both `PT→NWE` (`R² -0.77 → -2.49`) and `NWE→PT` (`R² -0.64 → -1.20`) because linear weights extrapolated nearly `±2.5–2.8 SD` on `temp_0` and `rh_0` into unseen regimes.
3. **Heavy shrinkage (`α=50`) helps partially only on `NWE→PT`** (`1.3758` vs train median `1.3921`, `R² = -0.5324` still strongly negative).
4. **Zero-shot `PT→NWE` fails across all four model variants:** None beat `Persistence = 0` (`0.8886`) or even the source train median (`0.9199`).
5. **`k=5` few-shot diagnostic gives directional signal**, especially `NWE→PT` (`MAE 1.0231` vs `1.8325`, `R² = +0.0994`), confirming the shift is largely a target-domain intercept/slope mismatch rather than absence of predictive structure — though `n_test=19` is too small for strong generalization claims.

## 4. Implication for Western Ghats / Unseen Biomes

Do **not** deploy Portugal- or Europe-trained empirical growth regressors zero-shot to the Western Ghats or any tropical/subtropical biome. Domain shift in temperature, RH, fuel moisture, and fire-regime intervals is guaranteed to break uncalibrated linear extrapolation.
