# INTERFACE — `m2-physics/ml`

- **Models 5–7 & Physics Solvers (standalone offline, CPU-only, contract v0.1 compatible):**
  - `toy_planner.mtt_dijkstra(ros_base, wind_xy, slope_xy, barrier_mask, ign_rc, cell_m) -> arrival_min (r, c) f32`
  - `diff_eikonal.DiffEikonal(n_iters, tau).forward(ros_field, wind_xy, barrier_mask, ign_mask, cell_m) -> arrival_min (r, c)` *(differentiable, autograd)*
  - `models.eikonal_operator.EikonalOperator.predict(features, cell_m) -> arrival_min (r, c) f32` *(ML-trained)*
  - `models.posterior_generator.PosteriorGenerator.sample(coarse_obs, obs_mask, ros_norm, n, seed) -> samples (n, r, c)` *(ML-trained, conditional flow matching with observed-only guidance)*
  - `smc.run_defensive_smc(...) -> {particles, weights, ess, arrival_fields}` *(statistical inference)*
- **Run offline (from `m2-physics/ml/`):**
  ```powershell
  python -m pytest -q tests
  python -m unittest discover -s tests -p "test_conformance.py" -v
  python tools/run_m2_all.py
  ```
- **Caveat:** `m2-physics/spec/physics.md`, `m2-physics/spec/rng.md`, and Rust `engine.wasm` are not yet present in this repository; `toy_planner.py` provides a documented standalone anisotropic reference (`[ASSUMPTION]`) until the Rust engine lands.
