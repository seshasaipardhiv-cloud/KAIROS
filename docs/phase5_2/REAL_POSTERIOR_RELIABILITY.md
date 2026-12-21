# KAIROS Phase 5.2 — Real-Event Posterior Reliability & Calibration

**Evidence Class:** **`DERIVED`** diagnostics on **`REAL RECONSTRUCTED PROGRESSION`** (`PT-FireSprd v2.0`) and **`REAL SATELLITE-DERIVED OBSERVATION`** (`NW Europe`), compared directly against Phase 5.1/5.2 synthetic results (`SIMULATED`).

---

## 1. Synthetic vs Out-of-Family vs Real-Event Coverage Collapse (Nominal `0.90`)

| Cohort | Evidence Class | `n` Events | Empirical Area / Arrival 90% Cov | Mean Width | Calibration Verdict |
|---|---|---:|---:|---:|---|
| Phase 5.1 `eval` *(in-family M2)* | `SIMULATED` | `8` | **`0.9584`** *(cell arrival)* | `137.9 min` | Slightly overdispersed |
| Phase 5.1 `stress` *(in-family shifted)* | `SIMULATED` | `4` | `0.8332` *(cell arrival)* | `51.1 min` | Modestly under `0.90` |
| Phase 5.2 **OOF structural mismatch** | `SIMULATED` (OOF) | `28` | **`0.5657`** *(min `0.113`!)* | — | **SEVERE UNDERCOVERAGE** |
| **`PT cal 2022`** | `RECONSTRUCTED` | `10` | **`0.4000`** *(area CI)* | `1,350.3 ha` | **SEVERE UNDERCOVERAGE** |
| **`PT eval 2023–2024`** | `RECONSTRUCTED` | `24` | **`0.1250`** *(area CI)* | `770.9 ha` | **COLLAPSE (3/24 inside!)** |
| **`NW Europe`** | `OBSERVED` VIIRS | `24` | `0.7500` *(area CI)* | `1,957.9 ha` | Under `0.90` **& overly wide** (`~7×` med. fire!) |

---

## 2. Diagnostic Trap Caught: Why `ringCov90` Looked High (`0.9566`) While `areaCov90` Collapsed (`0.125`)

On `PT-FireSprd v2.0`:
- True median `a1` = **`191.7 ha`**, yet `M=24` Rothermel generic shrub prior produced **`q05` median = `295.8 ha`** and **`q95` median = `754.8 ha`** (`+165%` median area bias!).
- Because the predicted burned blob was **far too large**, it swallowed the true newly burned ring early inside `[0, Δt]`, producing an **artificially high `ringCov90 = 0.9566`** even while **87.5% (`21/24`) of actual final areas fell BELOW `q05`!**
- **Takeaway:** Interval-censored ring inclusion alone MUST NEVER be reported without paired area-error / interval-width / sharpness diagnostics!

---

## 3. Why Event-Level Real Conformal Calibration Is NOT Claimed

- `PT cal 2022` has only **`n_cal = 10`** real events, with systematic **`+137%` positive area bias** and `0.400` raw coverage — and `PT eval` (`2023–2024`, median `186 ha`) differs sharply in event size distribution from `PT cal` (`2022`, median `2,832 ha`!).
- Applying a finite-sample split-conformal quantile under this severe bias & non-exchangeable size shift would yield **either invalid coverage or operationally useless multi-thousand-hectare bands**.
- **Therefore, Phase 5.2 explicitly reports exploratory real-event reliability intervals and makes ZERO real-world 90% coverage guarantee claim.**
