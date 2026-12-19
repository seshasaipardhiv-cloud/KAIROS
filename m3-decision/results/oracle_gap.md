# Rust Containment Planner vs. Exact Julia/JuMP Oracle — Gap Report

> Generated offline & deterministically by `julia/oracle/scripts/run_oracle_gap.jl`
> (`seed = 20261219`, `data_tag = simulated`, **measured** runtimes).

## Summary

| Metric | Value |
| --- | --- |
| Total random instances | 2000 |
| Both feasible | 1387 |
| Both infeasible | 613 |
| Rust infeasible / Oracle feasible | 0 |
| Rust feasible / Oracle infeasible | 0 |
| Independent verification failures (Rust / Oracle) | 0 / 0 |
| Stated relative gap threshold | 0.01% |
| Relative gap — median | 0.0% |
| Relative gap — p95 | 0.0% |
| Relative gap — worst | 0.0% |
| Absolute gap — median | 0.0 s |
| Absolute gap — p95 | 0.0 s |
| Absolute gap — worst | 0.0 s |
| Rust batch runtime (measured) | 0.1242 s |
| Julia/JuMP+HiGHS runtime (measured) | 32.6337 s |

## Instances Above Gap Threshold (0)

None.

## Feasibility Disagreements

### Rust Infeasible / Oracle Feasible (0)

None.

### Rust Feasible / Oracle Infeasible (0)

None.
