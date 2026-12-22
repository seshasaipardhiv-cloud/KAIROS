# m1-data Open Questions / Ambiguities

Per workflow rules, ambiguities in `contracts/CONTRACT_v0.1.md` or downstream expectations are recorded here instead of silently guessing. Safe, non-breaking local defaults are documented for standalone execution until the team resolves them via PR or `contract-change` issue.

## Q1. `weather_meta.json` companion metadata
- **Context:** `CONTRACT_v0.1.md` §2 specifies `landscape_meta.json`, but §3 (`Weather.npz`) does not specify a companion `weather_meta.json`. The project rules require every field to carry provenance and a tag (`observed | derived | forecast | simulated`).
- **Temporary standalone approach:** `Weather.npz` contains strictly the 6 frozen contract keys; M1 additionally writes a companion `weather_meta.json` with the same schema as `landscape_meta.json`.
- **Question for team:** Should `weather_meta.json` be adopted into the next contract revision?

## Q2. `Scenario.json` `config` sub-keys
- **Context:** `CONTRACT_v0.1.md` §4 specifies `config: {grid, fire, spotting, noise, objective}` without listing required sub-keys inside each dict.
- **Temporary standalone approach:** `config.grid` carries `{rows, cols, cell_m, dt_min, crs, origin_x, origin_y}` and `fire`, `spotting`, `noise`, `objective` carry minimal `[ASSUMPTION]` dicts so M1 scenarios are valid JSON objects.
- **Question for team:** Please confirm required sub-keys expected by `m2-physics` and `m3-decision`.

## Q3. `fuel_id` taxonomy
- **Context:** `CONTRACT_v0.1.md` §2 defines `fuel_id: i16` without freezing a mapping from integer IDs to fuel classes (grass, shrub, timber, road, water, urban, etc.).
- **Temporary standalone approach:** Local `[ASSUMPTION]` table in `configs/fuels.yaml` (e.g. `0=non-burnable`, `1=grass`, `2=shrub`, `3=timber`, `4=litter`, `5=road`, `6=water`, `7=urban`).
- **Question for team:** Should M1 and M2 align on a shared fuel class table (e.g. Scott & Burgan 40 or Anderson 13)?

## Q4. `Observation.json` array encoding
- **Context:** `CONTRACT_v0.1.md` §9 describes `mask`, `values`, and `quality` as arrays with dtypes `u8` / `f32` inside `Observation.json`.
- **Temporary standalone approach:** In Python objects (`Observation` dataclass), arrays are C-contiguous NumPy `uint8` / `float32` of shape `(rows_c, cols_c)`. When serialized to `Observation.json`, they are encoded as nested JSON lists accompanied by `shape` and `dtypes` fields (plus optional companion `.npz` dump).
- **Question for team:** Confirm whether consumers prefer nested JSON lists, base64, or companion `.npz` arrays.

## Q5. `ArrivalFields.npz` quantile arrays when produced by M1 static risk model
- **Context:** S10 requests "ArrivalFields-compatible risk maps (`burn_prob`) as Landscape-aligned `.npz`", while `CONTRACT_v0.1.md` §10 lists `p20_min`, `p50_min`, `p80_min`, and `burn_prob` as required keys (all `(rows, cols)` `f32`). M1 does not run a fire-spread engine, so arrival times are unavailable.
- **Temporary standalone approach:** Fill `p20_min`, `p50_min`, `p80_min` with `float32(inf)` (matching the contract's `inf if unburned` sentinel) and populate `burn_prob` with calibrated risk probability in `[0, 1]`. Document this explicitly in `risk_meta.json` (`tag: "simulated"` when trained on synthetic stand-ins, otherwise `"derived"`).
- **Question for team:** Confirm whether `inf` or `NaN` is preferred by `m3-decision` / `m4-platform` for non-engine arrival quantiles.

## Q6. CI environment dependencies
- **Context:** `.github/workflows/ci.yml` runs `make -C m1-data test` and `make -C m1-data conformance` on `ubuntu-latest` Python 3.11 without running `pip install -r m1-data/requirements.txt`.
- **Constraint:** M1 may not edit `.github/workflows/ci.yml`.
- **Question for team:** Should CI install each module's `requirements.txt` (via a shared PR) so scientific tests (`numpy`, `scipy`, `pandas`, `duckdb`, `scikit-learn`) run in CI?

## Q7. Real-event external data licensing & offline staging
- **Context:** S8 requests loaders for PyroStack, GOFER, Global Fire Atlas, and VIIRS, and permits synthetic stand-ins marked `tag=simulated` when real datasets are unavailable offline.
- **Temporary standalone approach:** Loaders parse each dataset's schema/metadata (event ID, license, native scale, CRS) from local files; offline fixtures provide deterministic synthetic stand-ins explicitly marked `tag=simulated` and `license="SYNTHETIC-TEST-FIXTURE"`. No network fetches occur.
- **Question for team:** Please confirm which real event subsets (if any) will be pre-staged locally and their license redistribution rules for the final demo.

## Q8. `trust` map formula weights
- **Context:** S6 requires per-cell disagreement across independent estimates with a documented formula in `docs/`, without fixing exact weights or scale factors.
- **Temporary standalone approach:** Exponential decay on normalized mean absolute disagreement across independent estimates (documented and tagged `[ASSUMPTION]` in `docs/TRUST_FORMULA.md`).

## Q9. `Observation.json` `null` vs `m4-platform` `observation.schema.json`
- **Context:** `CONTRACT_v0.1.md` §9 mandates that an unobserved or cloud-masked cell (`mask == 0`) is NEVER coded as a no-fire label. `m1-data` keeps `NaN` in NumPy and serializes `null` in `Observation.json`. `origin/m4/platform-foundation` `observation.schema.json` currently requires `"values"` items to be `{"type": "number"}` (rejecting `null`).
- **Question for team:** Please update `m4-platform`'s `observation.schema.json` to `{"type": ["number", "null"]}` (or switch to companion `.npz` encoding per Q4) so masked cells never have to be misrepresented as `0`.

## Q10. `run_predict.py` synthetic target label
- **Context:** Without staged real wildfire perimeter histories (`Q7`) or `m2-physics` traces, `tools/run_predict.py` generates demo labels from `physics_hazard_index + N(0, 0.03)` (`tag=simulated`). That demo confirms pipeline wiring and calibration/conformal logic, NOT real-world predictive skill.
- **Action needed:** Replace demo labels with `m2-physics` trace outcomes or real-event masks once staged.
