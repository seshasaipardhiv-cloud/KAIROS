# Rust Containment Planner vs. Exact Julia/JuMP Oracle — Gap Report

> Generated offline & deterministically by `julia/oracle/scripts/run_oracle_gap.jl`
> (`seed = 20261219`, `data_tag = simulated`, **measured** runtimes).

## Summary

| Metric | Value |
| --- | --- |
| Total random instances | 2000 |
| Both feasible | 1284 |
| Both infeasible | 716 |
| Rust infeasible / Oracle feasible | 0 |
| Rust feasible / Oracle infeasible | 0 |
| Independent verification failures (Rust / Oracle) | 0 / 0 |
| Stated relative gap threshold | 0.01% |
| Relative gap — median | 0.0 |
| Relative gap — p95 | 1.6597587847701475e-16 |
| Relative gap — worst | 2.375801172816518e-16 |
| Absolute gap — median | 0.0 s |
| Absolute gap — p95 | 7.105427357601002e-15 s |
| Absolute gap — worst | 1.4210854715202004e-14 s |
| Rust batch runtime (measured) | 0.1884 s |
| Julia/JuMP+HiGHS runtime (measured) | 30.5781 s |

## Instances Above Gap Threshold (0)

None.

## Feasibility Disagreements

### Rust Infeasible / Oracle Feasible (0)

None.

### Rust Feasible / Oracle Infeasible (0)

None.
