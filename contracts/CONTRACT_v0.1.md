# KAIROS Contract v0.1

> **Status:** FROZEN (`v0.1`)
>
> **Change Policy:** Changes to this file or anything under `contracts/` are allowed **only via PR with approvals from all 4 members** (`@m1-owner`, `@m2-owner`, `@m3-owner`, `@m4-owner`).
> To propose a change, open an issue labelled `contract-change` first.
>
> **Applies to:** `m1-data`, `m2-physics`, `m3-decision`, `m4-platform`, and `integration` (Part C).

---

## 1. Conventions

- **GRID** (from config, never hardcoded): `rows`, `cols`, `cell_m`, `dt_min`.
  - Row `0` = north.
  - Arrays are C-contiguous.
- **WIND:** stored as `wind_to_deg` (direction the air moves **toward**, `0=N` clockwise).
  - Meteorological `"from"` is converted once at load: `to = (from + 180) mod 360`.

---

## 2. `Landscape.npz` & `landscape_meta.json`

All arrays have shape `(rows, cols)` and are C-contiguous:

| Key | Dtype | Notes |
| --- | --- | --- |
| `elevation_m` | `f32` | Terrain elevation (m) |
| `slope_rad` | `f32` | Slope angle (rad) |
| `aspect_rad` | `f32` | Downslope azimuth (`0=N` clockwise, rad) |
| `fuel_id` | `i16` | Fuel class identifier |
| `fuel_load_kgm2` | `f32` | Fuel load (kg/m^2) |
| `canopy_cover` | `f32` | `[0, 1]` |
| `m_dead` | `f32` | Dead fuel moisture (fraction of dry weight) |
| `road_mask` | `u8` | Road mask |
| `water_mask` | `u8` | Water mask |
| `valid_mask` | `u8` | Valid cell mask |
| `asset_value` | `f32` | Asset value per cell |
| `trust` | `f32` | `[0, 1]` (`1` = fully trusted) |

Accompanying `landscape_meta.json` — per-layer metadata:

```json
{
  "<layer_name>": {
    "source": "...",
    "native_res_m": 0,
    "timestamp": "...",
    "quality": "...",
    "tag": "observed | derived | forecast | simulated"
  }
}
```

---

## 3. `Weather.npz`

`T` entries, one per `dt_min`:

| Key | Dtype | Notes |
| --- | --- | --- |
| `t_min` | `f64` | Time in minutes |
| `wind_speed_ms` | `f32` | Wind speed (m/s) |
| `wind_to_deg` | `f32` | Direction air moves toward (`0=N` clockwise) |
| `temp_c` | `f32` | Temperature (C) |
| `rh_pct` | `f32` | Relative humidity (%) |
| `precip_mm` | `f32` | Precipitation (mm) |

---

## 4. `Scenario.json`

```json
{
  "id": "...",
  "seed": 0,
  "config": {
    "grid": {},
    "fire": {},
    "spotting": {},
    "noise": {},
    "objective": {}
  },
  "ignitions": [{ "row": 0, "col": 0, "t_min": 0.0 }],
  "landscape_path": "...",
  "weather_path": "...",
  "units": [{ "type": "...", "count": 0, "start_rc": [0, 0] }]
}
```

- `seed`: `uint64`
- `config`: contains `grid`, `fire`, `spotting`, `noise`, `objective`, etc.

---

## 5. `SimState` (per tick)

| Field | Dtype | Notes |
| --- | --- | --- |
| `state` | `i8` | `{0: unburned, 1: burning, 2: burned, 3: contained, 4: non-burnable}` |
| `arrival_min` | `f32` | `inf` if unburned |
| `burnout_min` | `f32` | Burnout time (min) |
| `suppression` | `f32` | `[0, 1]` (`>= 1` acts as firebreak) |
| `ros_mult` | `f32` | Rate-of-spread multiplier |
| `moist_boost` | `f32` | Moisture boost |
| `fuel_remaining` | `f32` | Remaining fuel |

---

## 6. `Actions` (per tick, JSON list)

Each element:

```json
{
  "unit_id": 0,
  "kind": "move | build_line | drop | direct_attack | observe | hold",
  "cells": [[0, 0]],
  "amount": 0.0
}
```

Types: `unit_id: int`, `kind: move|build_line|drop|direct_attack|observe|hold`, `cells: [[r, c], ...]`, `amount: float`.

Engine semantics:

- `build_line` -> `suppression = 1` on `cells`
- `drop` -> `moist_boost` / `suppression` by `amount`
- `direct_attack` -> extinguish burning cells

---

## 7. Engine API (language-agnostic)

- `init(landscape, weather, scenario) -> state`
- `step(state, actions, tick) -> (state, events)`
- CLI:
  ```text
  engine run --scenario s.json [--actions a.json] --out trace.npz
  ```

---

## 8. `Trace.npz`

| Key | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `state_t` | `(T, rows, cols)` | `i8` | State tensor over time |
| `arrival_min` | `(rows, cols)` | `f32` | Arrival time (`inf` if unburned) |
| `units` | `(T, U, 5)` | `f32` | `[r, c, state_id, water, cooldown]` |
| `meta.json` | — | JSON | `{seed, config_hash, run_hash}` |

`run_hash = sha256` of little-endian bytes of `state_t` then `arrival_min`.

---

## 9. `Observation.json`

```json
{
  "sensor": "...",
  "t_min_acquired": 0.0,
  "latency_min": 0.0,
  "footprint_m": 0.0,
  "mask": "u8 array shape (rows_c, cols_c), 1=observed",
  "values": "f32 array shape (rows_c, cols_c)",
  "quality": "f32 array shape (rows_c, cols_c)"
}
```

Operator interface:

```text
observe(fine_active_mask(rows, cols) bool, t_min, sensor_cfg) -> Observation
```

> **Rule:** An unobserved or cloud-masked cell is **NEVER** a no-fire label.

---

## 10. `ArrivalFields.npz`

All arrays have shape `(rows, cols)` and dtype `f32`:

| Key | Required | Notes |
| --- | --- | --- |
| `p20_min` | Yes | 20th-percentile arrival time (min) |
| `p50_min` | Yes | 50th-percentile arrival time (min) |
| `p80_min` | Yes | 80th-percentile arrival time (min) |
| `burn_prob` | Yes | Burn probability |
| `path_betweenness` | Optional | Path betweenness |

---

## 11. `Metrics.json`

```json
{
  "burned_ha": 0.0,
  "t_contain_min": null,
  "water_units": 0.0,
  "line_cells": 0,
  "travel_km": 0.0,
  "assets_lost": 0.0,
  "J": 0.0,
  "run_hash": "..."
}
```

`t_contain_min` is numeric or `null`.

---

## 12. RNG

Counter-based `splitmix64`-style:

```text
noise(seed, cell_id, step, stream_id) -> uint64
```

Canonical specification lives in `m2-physics/spec/rng.md`.

---

## 13. Revision History

| Version | Date | Summary | Approvals |
| --- | --- | --- | --- |
| `0.1` | 2026-12-19 | Frozen v0.1 contract specification | All 4 members (`contract-change` PR required for edits) |
