# Rust Engine Benchmark

## Result

Criterion measured the `rollout/64x64/8-ticks` workload at **55.113 ms per
rollout**, with a reported interval of **55.014–55.213 ms**. There was one
high-mild outlier among 100 samples.

## Workload

- Grid: 64 × 64 cells, 10 m cell width.
- Weather: eight 10-minute ticks, 3 m/s wind toward the south.
- Fire: ellipse length-to-breadth ratio 2, 60-minute burn duration, one center
  ignition, spotting disabled.
- Benchmark target: `make -C m2-physics rust-bench`.
- Criterion: 3-second warmup; 100 samples.

The timed operation is one in-memory call to the Rust `run` function. Input
construction and NPZ file I/O are outside the timed loop.

## Environment and Limits

- CPU: AMD Ryzen 7 7840HS with Radeon 780M Graphics.
- Architecture: x86_64 Linux.
- Rust: `rustc 1.100.1`.
- Benchmark run: 2026-12-19.

This is one local synthetic workload measurement, not a performance guarantee
for other hardware, scenario sizes, or operational fire behavior. The result
does not validate the physical realism of the model.
