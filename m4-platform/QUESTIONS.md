# QUESTIONS — `m4-platform`

Per WITNESS rules, ambiguities in `contracts/CONTRACT_v0.1.md` and cross-module requests are logged here instead of guessing silently.

## Open Spec Ambiguities (`contract-change` candidates)

1. **`Scenario.json` `config` sub-object schemas**
   - `contracts/CONTRACT_v0.1.md` §4 lists `config: {grid, fire, spotting, noise, objective}` with empty `{}` stubs.
   - Grid fields (`rows`, `cols`, `cell_m`, `dt_min`) are defined in §1.
   - **Question:** What are the exact required keys, types, and valid ranges for `config.fire`, `config.spotting`, `config.noise`, and `config.objective`?
   - **Current handling (`[ASSUMPTION]`):** Validator enforces required `config.grid.{rows, cols, cell_m, dt_min}` and allows additional typed fields under `fire`, `spotting`, `noise`, `objective`.

2. **`Trace.npz` `meta.json` storage location**
   - §8 lists `meta.json {seed, config_hash, run_hash}` inside the `Trace.npz` table.
   - **Question:** Is `meta.json` stored as a UTF-8 JSON scalar array key inside the `.npz` archive (e.g., `meta.json` or `meta_json`), or as a sidecar file (`meta.json` / `<trace>.meta.json`)?
   - **Current handling:** `witness-validate` accepts either an embedded `.npz` entry (`meta.json` or `meta_json`) or a sidecar file (`<stem>.meta.json` or `meta.json` in the same directory).

3. **`Observation.json` array serialization**
   - §9 describes `mask`, `values`, and `quality` as typed arrays of shape `(rows_c, cols_c)` inside `Observation.json`.
   - **Question:** Should these be serialized as nested JSON arrays, flat arrays + shape, base64 buffers, or companion `.npz` paths?
   - **Current handling:** Validator accepts nested JSON lists matching `(rows_c, cols_c)` and optionally a companion `.npz` reference string.

4. **`Metrics.json` objective `J` formula & units**
   - §11 specifies `J` as a float without defining the exact weighting formula, direction (minimize vs maximize), or normalization.
   - **Question:** What is the frozen formula for `J` and is lower-better or higher-better?
   - **Current handling (`[ASSUMPTION]`):** Mock generator uses a documented lower-is-better weighted sum (tagged `[ASSUMPTION]`) configurable via `scenario.config.objective`.

5. **`SimState.state` transitions and `Trace.npz` `units[..., 2]` (`state_id`) enum**
   - §5 defines `state` `{0 unburned, 1 burning, 2 burned, 3 contained, 4 non-burnable}`, but does not define the exact `units` `state_id` enum values or `contained` vs `burned` transition trigger.
   - **Current handling:** Validator checks `state` in `{0, 1, 2, 3, 4}` and treats `units` `state_id` as finite `f32`.

6. **RNG specification file missing (`m2-physics/spec/rng.md`)**
   - §12 points to `m2-physics/spec/rng.md`, which does not exist yet in the repository.
   - **Current handling:** M4 implements an isolated mock counter-based `splitmix64` RNG strictly for mock traces/tests (`[ASSUMPTION]`) and will swap in M2's canonical constants once `m2-physics/spec/rng.md` lands.

7. **Exact Arrow schema / file format**
   - Mission S1 references Arrow/NPZ validators, while `contracts/CONTRACT_v0.1.md` currently lists `.npz` and `.json` formats only.
   - **Current handling:** Validator also supports `.arrow`/`.ipc`/`.feather`/`.parquet` tabular inspection via `pyarrow` when provided (checking column presence and nullability for metrics/summary tables).

8. **`Scenario.json` `units[].count` minimum vs placeholder example**
   - `contracts/CONTRACT_v0.1.md` §4 shows a placeholder `"units": [{ "type": "...", "count": 0, "start_rc": [0, 0] }]`.
   - **Question:** Should `count: 0` be permitted or rejected as a misconfigured unit entry?
   - **Current handling:** `witness_platform/contracts/spec.py` enforces `"minimum": 1` for active unit entries, matching `m1-data` and `m3-decision/ml`.

9. **`Observation.json` unobserved cell encoding (`mask == 0`)**
   - `contracts/CONTRACT_v0.1.md` §9 states an unobserved or cloud-masked cell is never a no-fire label.
   - **Current handling:** `observation.schema.json` allows `null` in `values`, and `validate_observation()` enforces `mask == 0 -> value is null` and `mask == 1 -> finite value in [0, 1]`.

## Cross-Module Requests (`request` label candidates)

- **`CONTRIBUTING.md` (repo root):** S0 mentions `CONTRIBUTING.md` at repo root, which is outside `m4-platform/` and therefore not edited here. Please add via a root-level PR if desired.
- **`.github/workflows/ci.yml`:** Currently runs `make -C m4-platform test` and `conformance`; adding `offline-build` and `replay` checks is recommended once approved.
- **`m2-physics`:** Please deliver `m2-physics/spec/rng.md` and `engine.wasm` adhering to `ui/src/types.ts` / `witness_platform/generated/contract_types.ts`.
