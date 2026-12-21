# Rust arrival-field planner benchmark

- **Command:** `cargo bench --offline --locked --bench arrival_fields`
- **Workload:** 32×32 uniform grid, 8 weather ticks, 8 ensemble members,
  one ignition; base wind speed 3 m/s toward 180 degrees; configured standard
  deviations of 0.2 m/s, 5 degrees, 0.01 moisture fraction, and 0.1 ROS
  log-sigma.
- **Measurement:** 100 Criterion samples; interval **127.24–127.48 ms**,
  midpoint **127.35 ms** per planner run.
- **Outliers:** 10 of 100 samples (8 high-mild, 2 high-severe).
- **Environment:** Linux x86_64; rustc 1.100.1; optimized Criterion benchmark
  profile. The benchmark excludes compilation time.

This is a repeatable local synthetic workload, not an operational fire
prediction or a cross-machine performance guarantee. To reproduce it, run:

```bash
cd m2-physics/rust/planner
cargo bench --offline --locked --bench arrival_fields
```
