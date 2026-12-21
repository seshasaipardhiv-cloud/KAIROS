# BLACKOUT Temporal Leakage Verification Report

Generated UTC: `2026-12-21T09:20:59.095164+00:00` | Status: **ALL PASSED** (`10/10` checks).

## Controls Enforced
1. Central feature pipeline (`build_asof_checkpoint_features`) immediately enforces `available_step <= cutoff_step` AND `event_step <= cutoff_step` before any aggregation, weather interpolation, or SMC step.
2. Packets with `event_step > cutoff_step` (impossible chronology) are explicitly logged and excluded.
3. `BLIND01` and `BLIND02` are inference-only: never passed to training, hyperparameter search, calibration, blend weight selection, or threshold tuning.
4. `scenario_id` (`0..119`) is strictly a GroupKFold identifier in Model 1 (never a feature).
5. Raw `moisture` / `fuel_density` imputation medians are computed strictly on training folds.

## Inference-Time Leakage vs. Model-Selection Independence
- **Inference-time zero-leakage (VERIFIED 10/10, `max_abs_diff = 0.0`):** Every `BLIND01` and `BLIND02` checkpoint strictly excludes all packets with `available_step > cutoff` or `event_step > cutoff`.
- **Model-selection independence (NUANCED DISCLOSURE):** No `BLIND01`/`BLIND02` data entered training, tuning, calibration, or selection. However, within `CAL01`, Run 1 (`task-1628`) diagnostics at cutoff `t=66` were inspected before launching Run 2 (`task-1645`) to fix the `obs_nudge_gain=0.45` false-alarm bug and allow `logistic_baseline` in Model 1. Therefore `CAL01` `t=66` is a **development diagnostic checkpoint**, not an untouched final test set, and single-scenario `CAL01` validation does not guarantee out-of-scenario accuracy.

## Zero-Leakage Mutation Test Results (BLIND01 & BLIND02)
For every scenario & checkpoint, all packets with `available_step > cutoff` were overwritten with extreme values (`thermal=0.99`, `wind=±25 m/s`), and 5 bogus impossible-chronology packets (`available_step=cutoff, event_step=cutoff+5`) were injected. Every output probability map was compared against baseline:

| Scenario | Cutoff | Future Thermal Mutated | Bogus Future Events | Future Weather Mutated | Max Abs Diff | Passed |
|---|---:|---:|---:|---:|---:|---|
| `BLIND01` | 18 | 14,735 | 5 | 958 | `0.0e+00` | PASS |
| `BLIND01` | 30 | 11,728 | 5 | 787 | `0.0e+00` | PASS |
| `BLIND01` | 42 | 9,025 | 5 | 600 | `0.0e+00` | PASS |
| `BLIND01` | 54 | 5,855 | 5 | 405 | `0.0e+00` | PASS |
| `BLIND01` | 66 | 2,603 | 5 | 177 | `0.0e+00` | PASS |
| `BLIND02` | 18 | 14,768 | 5 | 965 | `0.0e+00` | PASS |
| `BLIND02` | 30 | 11,766 | 5 | 787 | `0.0e+00` | PASS |
| `BLIND02` | 42 | 9,012 | 5 | 613 | `0.0e+00` | PASS |
| `BLIND02` | 54 | 5,872 | 5 | 410 | `0.0e+00` | PASS |
| `BLIND02` | 66 | 2,635 | 5 | 169 | `0.0e+00` | PASS |
