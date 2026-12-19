# WITNESS Provisional Contract v0.1 (`m3-decision` Local)

> **Status:** PROVISIONAL (`[ASSUMPTION]`) — local to `m3-decision/schemas/`.
>
> **Why this file exists:** `contracts/CONTRACT_v0.1.md` is currently a frozen blank template (`TODO`s).
> Per Member 3 workflow rules, `contracts/` is **never** modified by a single member.
> This provisional contract captures the exact data interfaces `m3-decision` builds against standalone
> so S1–S9 run deterministically and offline. Once the team ratifies `contracts/CONTRACT_v0.1.md`,
> only the thin adapters in `witness_m3/contract.py` and `witness_m3/stubs/` should need updating.
>
> **Evidence tags:** Every serialized output carries `provenance` with `data_tag` in
> `{observed, derived, forecast, simulated}`. Stub outputs are **always** tagged `simulated` or `derived` —
> **never** `observed`.

---

## 1. Universal Coordinate Frame & Units `[ASSUMPTION]`

- **Grid dimensions:** Configured via `grid.rows` (`H`) and `grid.cols` (`W`). **Never hardcoded.**
- **Time step:** Configured via `time.dt_s` (seconds) and `time.horizon_steps` (`T`). **Never hardcoded.**
- **Cell size:** Configured via `grid.cell_size_m` (meters, square cells).
- **Axes & origin:** 2D rasters have shape `(H, W)` with index `(row, col)`, origin `(0, 0)` at top-left (north-west).
  `row` increases southward (+south), `col` increases eastward (+east).
- **Wind convention:** `wind_dir_deg` is meteorological **TO** direction clockwise from North in `[0, 360)`
  (`0° = N (-row)`, `90° = E (+col)`, `180° = S (+row)`, `270° = W (-col)`). Marked `[ASSUMPTION]` pending M1/M2 confirmation.
- **Units:**
  - Distance / length: meters (`m`)
  - Time: seconds (`s`)
  - Speed: meters per second (`m/s`)
  - Fuel load: `kg/m²`
  - Fireline intensity (Byram): `kW/m`
  - Slope: rise/run ratio (dimensionless, `>= 0`) or degrees (`slope_deg`)

## 2. Provenance Envelope `[ASSUMPTION]`

Every JSON output (`Actions`, `Metrics`, `ArrivalFields` metadata, `oracle_gap`, `tuning_log`, etc.) includes:

```json
{
  "provenance": {
    "contract_version": "provisional-0.1",
    "data_tag": "simulated",
    "source": "witness_m3.stubs.StubEngine",
    "generator": "m3-decision/witness_m3/...",
    "seed": 42,
    "config_hash": "<sha256-hex-of-canonical-config>",
    "deterministic": true,
    "notes": ["[ASSUMPTION] Provisional schema pending ratified CONTRACT_v0.1.md"]
  }
}
```

Allowed `data_tag` values: `"observed"`, `"derived"`, `"forecast"`, `"simulated"`.

## 3. Cell State Encoding `[ASSUMPTION]`

| Code | Name | Description |
| --- | --- | --- |
| `0` | `UNBURNED` | Burnable fuel present (unless `fuel == 0` / barrier) |
| `1` | `BURNING` | Actively burning |
| `2` | `BURNED` | Burned out (terminal — **no reburn**) |
| `3` | `BARRIER` | Non-burnable (water, rock, road, completed containment line) |

Invariants:
- Transitions are strictly monotone along `0 -> 1 -> 2` (or `0 -> 3` by unit line construction).
- No cell ever transitions from `2` (`BURNED`) back to `1` (`BURNING`) or `0` (`UNBURNED`).
- `fuel[r, c] >= 0.0` at every step.

## 4. Engine API (`init` / `step` / `Trace`) `[ASSUMPTION]`

```python
class EngineProtocol:
    def init(self, config: dict, seed: int) -> EngineState: ...
    def step(self, state: EngineState, actions: list[dict] | None = None) -> EngineState: ...
    def run_trace(self, config: dict, seed: int, actions_by_step: dict[int, list[dict]] | None = None) -> Trace: ...
```

### `Trace` / `Trace.npz` Arrays

| Key | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `state` | `(T+1, H, W)` | `uint8` | Cell state codes `{0, 1, 2, 3}` |
| `fuel` | `(T+1, H, W)` | `float32` | Remaining fuel load (`kg/m²`, `>= 0`) |
| `intensity_kw_m` | `(T+1, H, W)` | `float32` | Byram fireline intensity (`kW/m`, `>= 0`) |
| `arrival_time_s` | `(H, W)` | `float32` | First step time `t` cell became `BURNING`, or `np.inf` if never burned |
| `time_s` | `(T+1,)` | `float32` | Simulation timestamps (`0, dt_s, 2*dt_s, ...`) |
| `meta_json` | scalar | `str` (0-d unicode) | JSON string with `provenance`, `grid`, `dt_s`, `seed` |

Note: Per repo policy (`.gitignore` excludes `*.npz`), `.npz` trace files are generated on demand from deterministic configs + generator scripts rather than committed as binaries.

## 5. `ArrivalFields` Schema `[ASSUMPTION]`

Produced by `m2-physics` (or `witness_m3.stubs.StubArrivalFields`).

- `p20`: `(H, W)` `float32` — 20th percentile arrival time (`s`), `np.inf` if not reached in `<20%`? Defined as quantile over ensemble with unburned = `np.inf`.
- `p50`: `(H, W)` `float32` — median arrival time (`s`).
- `p80`: `(H, W)` `float32` — 80th percentile arrival time (`s`).
- `burn_prob`: `(H, W)` `float32` — fraction of ensemble members burning each cell, in `[0.0, 1.0]`.
- `metadata`: JSON dict matching `arrival_fields.schema.json` with `provenance.data_tag = "simulated"` (stub) or `"forecast"` (ensemble forecast).
- Invariant: elementwise `p20 <= p50 <= p80` (with `inf == inf` allowed), and `0.0 <= burn_prob <= 1.0`.

## 6. `Actions` JSON Schema `[ASSUMPTION]`

See `m3-decision/schemas/actions.schema.json`.
Per-episode log containing `provenance`, `grid`, `time`, and `steps`: array of `{step, time_s, actions: [...]}`.
Each unit action specifies:
- `unit_id` (str)
- `unit_type` (str)
- `action` in `{"IDLE", "MOVE", "SUPPRESS", "BUILD_LINE", "OBSERVE", "REFILL", "COOLDOWN", "WITHDRAW"}`
- `state` in `{"IDLE", "MOVING", "SUPPRESSING", "COOLDOWN", "REFILLING", "LOST"}`
- `from_cell`: `[row, col]`
- `to_cell`: `[row, col]`
- `target_cell`: `[row, col] | null`
- `reason`: str (human-readable provenance of decision, e.g. `"b3_head_attack"`, `"dual_cut_segment"`, `"regret_observe"`)

## 7. `Metrics.json` Schema `[ASSUMPTION]`

See `m3-decision/schemas/metrics.schema.json`.
Contains:
- `provenance` (`data_tag: "simulated"`, `seed`, `config_hash`)
- `policy_name` (str)
- `grid` (`rows`, `cols`, `cell_size_m`, `dt_s`, `horizon_steps`)
- `metrics`:
  - `burned_cells` (int)
  - `burned_area_m2` (float)
  - `burned_fraction` (float in `[0, 1]`)
  - `assets_exposed` (int)
  - `assets_burned` (int)
  - `asset_value_total` (float)
  - `asset_value_lost` (float)
  - `asset_value_saved` (float)
  - `line_cells_built` (int)
  - `cells_suppressed` (int)
  - `observe_actions` (int)
  - `withdraw_actions` (int)
  - `units_lost` (int)
  - `replan_count` (int)
  - `containment_time_s` (`float | null`)
  - `total_travel_cells` (int)
  - `peak_intensity_kw_m` (float)
  - `runtime_ms` (float — **measured**, never hardcoded target)

## 8. Error & Edge-Case Semantics `[ASSUMPTION]`

- Invalid negative `dt_s`, zero/negative grid dimensions, or out-of-bounds ignition/asset/unit coordinates raise `ValueError`.
- Infeasible containment instances return `feasible: false` and the best **partial** containment line explicitly flagged — never silently dropped or falsely marked feasible.
- Two units cannot reserve or occupy the same cell at the same step (except configured multi-unit depot/staging? No: strict unique cell reservation enforced by `ReservationTable`).
- No unit may operate with `capacity < 0` or bypass `cooldown` or enter an impassable cell (`slope > max_slope` or `barrier` without traversal flag).
