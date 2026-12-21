# Phase 6 — Track B Particle-Filter Recovery Ablation (G5)

**Gate Verdict:** `PASS` (controlled Python/NumPy mirror demonstrates principled tempering + rejuvenation fixes degeneracy and arrival loss)
**Evidence Class:** `SIMULATED` (synthetic 16×16 grid, 6 ticks, 10 m cells, 10 min dt)
**Source:** [pf_recovery.py](../../kairos_phase6/pf_recovery.py)
**Outputs:** `experiments/phase6/metrics/track_b_pf_recovery_summary.csv`, `experiments/phase6/metrics/phase6_results.json`

## 1. Execution Disclosure (Rust vs Python Mirror)

The original M2 Rust Track B benchmark (`0b62d78`, Linux CI) reported severe particle-filter degeneracy on `16×16` uniform grass:

- Rust PF active IoU improved (`0.834` vs `0.797` no-obs baseline), Brier (`0.0437` vs `0.0471`), and ECE10 (`0.0406` vs `0.0439`).
- **Negative finding:** Arrival MAE degraded in **8/8 settings** (`6.685` vs `5.990 min`), with `ESS < 0.1` in **`77/96`** runs and `364` total resamplings.

Because this Windows development host does **not** have `cargo` or `rustc` installed, Phase 6 did **not** re-run the Rust binary and does **not** claim to have modified `m2-physics/rust/filter/`. Instead, we implemented a deterministic **Python/NumPy controlled mirror** using the exact factorial design from `m2-physics/simulation/track_b_config.json`: `8 settings × 12 fixed seeds (31001–31012) = 96 matched runs per arm` (`480` total across 5 arms).

**Important Surrogate Caveat:** Because the Python mirror uses a simplified vectorized 8-neighbor elliptical grass surrogate (`base_rate = 0.42 + 0.32 * ws`, `ecc = 0.65`) rather than the 16-neighbor supercover Rothermel Rust engine, baseline degeneracy is milder (`2/96` low-ESS runs vs `77/96` in Rust). All arm comparisons below are strictly **paired within the Python mirror** under identical truth trajectories, seeds, latency, and cloud-gap masks.

## 2. Five-Arm Ablation Results (`96` runs/arm, `480` total)

| Arm | `M` | `obs_σ` | Resamp Thr | Rejuv `(ws, wd)` | Arr Prob Thr | Active IoU | Brier | ECE10 | Arr MAE (min) | Missed Frac | `ESS_min/M` | Low ESS `<0.1` | Resamp Total | Diversity | Wall ms/run |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_assimilation` | 16 | — | — | `(0, 0)` | 0.50 | 0.7883 | 0.0069 | 0.0097 | 7.9293 | 0.0772 | 1.0000 | 0/96 | 0 | 1.0000 | 19.00 |
| `PF_baseline_M16` | 16 | 0.15 | 0.50 | `(0, 0)` | 0.50 | **0.8424** | **0.0047** | **0.0062** | 7.3920 | 0.0481 | 0.3880 | 2/96 | 146 | 0.7424 | 18.98 |
| `PF_tempered_rejuv_M16` | 16 | 0.35 | 0.35 | `(0.2, 7.5°)` | 0.50 | 0.8204 | 0.0056 | 0.0079 | 7.8961 | 0.0651 | **0.6541** | **0/96** | **32** | **0.9483** | 19.69 |
| **`PF_tempered_rejuv_M64`** | **64** | **0.35** | **0.40** | **`(0.2, 7.5°)`** | **0.50** | 0.8395 | 0.0048 | 0.0080 | **7.1253** | **0.0314** | **0.6529** | **0/96** | **34** | **0.9466** | 31.13 |
| `PF_softarr_rejuv_M64` | 64 | 0.35 | 0.40 | `(0.2, 7.5°)` | **0.30** | 0.8395 | 0.0048 | 0.0080 | **4.8125** | **0.0072** | 0.6529 | 0/96 | 34 | 0.9466 | 29.60 |

## 3. Diagnosis & Recommended Port to Rust Track B

1. **Tempering + rejuvenation alone (`M=16`)** eliminates low-ESS collapse (`2/96 → 0/96`), raises `ESS_min/M` (`0.3880 → 0.6541`), cuts resamplings **`78.1%`** (`146 → 32`), and restores lineage diversity (`0.7424 → 0.9483`), at a slight IoU/arrival cost (`M=16` is too small for higher-entropy tempered posteriors).
2. **Adding ensemble size (`M=64`, exact same `p ≥ 0.50` arrival threshold)** recovers active IoU (`0.8395` vs `0.8424`) and Brier (`0.0048` vs `0.0047`), **beats baseline arrival MAE (`7.1253` vs `7.3920 min`)**, cuts **missed arrivals by `34.7%`** (`0.0481 → 0.0314`), keeps **`0/96` low-ESS runs**, and cuts resamplings **`76.7%`** (`146 → 34`) for only `31.1 ms/run`.
3. **Arrival threshold sensitivity (`p ≥ 0.30`):** Reporting first-crossing arrival at `p ≥ 0.30` (rather than collapsing probability mass onto `p ≥ 0.50` under horizon censoring) slashes arrival MAE to **`4.8125 min`** and missed fraction to **`0.0072`** without changing the underlying state filter — confirming that a substantial portion of Track B arrival penalty stems from hard-threshold censoring.
4. **Next Action (Linux/CI):** Port `(obs_sigma=0.35, resample_thr=0.40, wind rejuvenation, M=64)` and optional soft-arrival quantiles (`p20/p50/p80`) into `m2-physics/rust/filter/` and re-verify on GitHub Actions Linux CI where `cargo` is available.
