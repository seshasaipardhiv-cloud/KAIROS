"""Readable reference fire engine implementing the M2 v0.1 specification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from npz import NpyArray, read_npz, write_npz
from physics import FUEL_TABLE, directional_spread_m_min, head_spread
from rng import uniform

UNBURNED = 0
BURNING = 1
BURNED = 2
CONTAINED = 3
NON_BURNABLE = 4

_NEIGHBORS = tuple(
    sorted(
        {
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
            (-2, -1), (-2, 1), (2, -1), (2, 1),
            (-1, -2), (-1, 2), (1, -2), (1, 2),
        }
    )
)


@dataclass
class SimulationState:
    scenario: dict[str, Any]
    rows: int
    cols: int
    cell_m: float
    dt_min: float
    landscape: dict[str, list[int | float]]
    weather: dict[str, list[int | float]]
    state: list[int]
    arrival_min: list[float]
    burnout_min: list[float]
    fuel_remaining: list[float]
    moist_boost: list[float]
    suppression: list[float]
    ignitions: list[dict[str, Any]]
    ignition_index: int
    units: list[list[float]]
    edge_progress: dict[tuple[int, int], float] = field(default_factory=dict)
    state_history: list[list[int]] = field(default_factory=list)
    arrival_history: list[list[float]] = field(default_factory=list)


def _numbers(arrays: dict[str, NpyArray], key: str) -> list[int | float]:
    try:
        return arrays[key].values()
    except KeyError as error:
        raise ValueError(f"missing required array: {key}") from error


def _check_shape(arrays: dict[str, NpyArray], key: str, shape: tuple[int, ...]) -> None:
    try:
        actual = arrays[key].shape
    except KeyError as error:
        raise ValueError(f"missing required array: {key}") from error
    if actual != shape:
        raise ValueError(f"{key} has shape {actual}; expected {shape}")


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _unit_rows(scenario: dict[str, Any], rows: int, cols: int) -> list[list[float]]:
    units: list[list[float]] = []
    for spec in scenario.get("units", []):
        count = spec.get("count")
        start = spec.get("start_rc")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("unit count must be a nonnegative integer")
        if not isinstance(start, list) or len(start) != 2:
            raise ValueError("unit start_rc must contain [row, col]")
        row, col = start
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in start):
            raise ValueError("unit start_rc coordinates must be integers")
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError("unit start_rc is outside the grid")
        units.extend([[float(row), float(col), 0.0, 0.0, 0.0] for _ in range(count)])
    return units


def init(
    landscape: dict[str, NpyArray],
    weather: dict[str, NpyArray],
    scenario: dict[str, Any],
) -> SimulationState:
    """Validate contract arrays and initialize a mutable simulation state."""
    try:
        grid = scenario["config"]["grid"]
        rows, cols = grid["rows"], grid["cols"]
    except (KeyError, TypeError) as error:
        raise ValueError("scenario.config.grid must define rows and cols") from error
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (rows, cols)):
        raise ValueError("grid rows and cols must be positive integers")
    cell_m = _finite_number(grid.get("cell_m"), "grid.cell_m")
    dt_min = _finite_number(grid.get("dt_min"), "grid.dt_min")
    if cell_m <= 0.0 or dt_min <= 0.0:
        raise ValueError("grid.cell_m and grid.dt_min must be positive")
    shape = (rows, cols)
    for name in (
        "fuel_id",
        "fuel_load_kgm2",
        "slope_rad",
        "aspect_rad",
        "m_dead",
        "valid_mask",
        "water_mask",
    ):
        _check_shape(landscape, name, shape)

    times = _numbers(weather, "t_min")
    if not times:
        raise ValueError("weather must contain at least one tick")
    for name in ("wind_speed_ms", "wind_to_deg"):
        _check_shape(weather, name, (len(times),))
    for index, value in enumerate(times):
        _finite_number(value, f"weather.t_min[{index}]")
        if index and value <= times[index - 1]:
            raise ValueError("weather.t_min must be strictly increasing")
        if index and not math.isclose(value - times[index - 1], dt_min, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("weather.t_min spacing must equal grid.dt_min")
    for index in range(len(times)):
        if _finite_number(_numbers(weather, "wind_speed_ms")[index], "wind_speed_ms") < 0.0:
            raise ValueError("wind_speed_ms must be nonnegative")
        _finite_number(_numbers(weather, "wind_to_deg")[index], "wind_to_deg")

    landscape_values = {name: _numbers(landscape, name) for name in (
        "fuel_id",
        "fuel_load_kgm2",
        "slope_rad",
        "aspect_rad",
        "m_dead",
        "valid_mask",
        "water_mask",
    )}
    if "road_mask" in landscape:
        _check_shape(landscape, "road_mask", shape)
        landscape_values["road_mask"] = _numbers(landscape, "road_mask")
        for idx, val in enumerate(landscape_values["road_mask"]):
            if val not in (0, 1):
                raise ValueError("road_mask values must be 0 or 1")
    n_cells = rows * cols
    states: list[int] = []
    loads: list[float] = []
    for index in range(n_cells):
        load = _finite_number(landscape_values["fuel_load_kgm2"][index], "fuel_load_kgm2")
        moisture = _finite_number(landscape_values["m_dead"][index], "m_dead")
        if load < 0.0 or moisture < 0.0:
            raise ValueError("fuel load and dead-fuel moisture must be nonnegative")
        fuel_id = landscape_values["fuel_id"][index]
        valid = bool(landscape_values["valid_mask"][index])
        water = bool(landscape_values["water_mask"][index])
        road = bool(landscape_values["road_mask"][index]) if "road_mask" in landscape_values else False
        if not valid or water or road or load == 0.0:
            states.append(NON_BURNABLE)
        else:
            if isinstance(fuel_id, bool) or not isinstance(fuel_id, int) or fuel_id not in FUEL_TABLE:
                raise ValueError(f"unknown synthetic fuel_id: {fuel_id}")
            states.append(UNBURNED)
        loads.append(load)
        _finite_number(landscape_values["slope_rad"][index], "slope_rad")
        _finite_number(landscape_values["aspect_rad"][index], "aspect_rad")
        if landscape_values["valid_mask"][index] not in (0, 1):
            raise ValueError("valid_mask values must be 0 or 1")
        if landscape_values["water_mask"][index] not in (0, 1):
            raise ValueError("water_mask values must be 0 or 1")

    seed = scenario.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 64:
        raise ValueError("scenario.seed must be an unsigned 64-bit integer")
    fire_config = scenario.get("config", {}).get("fire", {})
    if not isinstance(fire_config, dict):
        raise ValueError("scenario.config.fire must be an object")
    fire_duration = fire_config.get("burn_duration_min")
    if fire_duration is not None and _finite_number(fire_duration, "fire.burn_duration_min") <= 0.0:
        raise ValueError("fire.burn_duration_min must be positive")
    ellipse_lbr = _finite_number(fire_config.get("ellipse_lbr", 2.0), "fire.ellipse_lbr")
    if ellipse_lbr < 1.0:
        raise ValueError("fire.ellipse_lbr must be at least 1")
    spotting = scenario.get("config", {}).get("spotting", {})
    if not isinstance(spotting, dict):
        raise ValueError("fire.spotting must be an object")
    if spotting.get("enabled", False):
        probability = _finite_number(
            spotting.get("probability_per_cell_tick"), "spotting.probability_per_cell_tick"
        )
        maximum = _finite_number(spotting.get("max_distance_m"), "spotting.max_distance_m")
        if not 0.0 <= probability <= 1.0 or maximum < cell_m:
            raise ValueError("invalid spotting probability or max_distance_m")

    ignitions = scenario.get("ignitions", [])
    if not isinstance(ignitions, list):
        raise ValueError("scenario.ignitions must be a list")
    normalized_ignitions: list[dict[str, Any]] = []
    for ignition in ignitions:
        try:
            row, col = ignition["row"], ignition["col"]
            time = _finite_number(ignition["t_min"], "ignition.t_min")
        except (KeyError, TypeError) as error:
            raise ValueError("each ignition requires row, col, and t_min") from error
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (row, col)):
            raise ValueError("ignition coordinates must be integers")
        if not 0 <= row < rows or not 0 <= col < cols or time < 0.0:
            raise ValueError("ignition is outside the grid or before time zero")
        index = row * cols + col
        if states[index] == NON_BURNABLE:
            raise ValueError("ignition cannot target a non-burnable cell")
        normalized_ignitions.append({"index": index, "t_min": time})
    normalized_ignitions.sort(key=lambda item: (item["t_min"], item["index"]))

    return SimulationState(
        scenario=scenario,
        rows=rows,
        cols=cols,
        cell_m=cell_m,
        dt_min=dt_min,
        landscape=landscape_values,
        weather={name: _numbers(weather, name) for name in ("t_min", "wind_speed_ms", "wind_to_deg")},
        state=states,
        arrival_min=[math.inf] * n_cells,
        burnout_min=[math.inf] * n_cells,
        fuel_remaining=loads,
        moist_boost=[0.0] * n_cells,
        suppression=[0.0] * n_cells,
        ignitions=normalized_ignitions,
        ignition_index=0,
        units=_unit_rows(scenario, rows, cols),
    )


def _ray_cells(
    row: int, col: int, dr: int, dc: int
) -> list[tuple[int, int]]:
    """Return all grid cells touched by a center-to-center segment."""
    end_row, end_col = row + dr, col + dc
    x, y = col, row
    step_x = 1 if dc > 0 else -1 if dc < 0 else 0
    step_y = 1 if dr > 0 else -1 if dr < 0 else 0
    delta_x = abs(dc)
    delta_y = abs(dr)
    next_x = 0.5 / delta_x if delta_x else math.inf
    next_y = 0.5 / delta_y if delta_y else math.inf
    increment_x = 1.0 / delta_x if delta_x else math.inf
    increment_y = 1.0 / delta_y if delta_y else math.inf
    touched: list[tuple[int, int]] = []
    while (x, y) != (end_col, end_row):
        if math.isclose(next_x, next_y, rel_tol=0.0, abs_tol=1e-14):
            side_x = (y, x + step_x)
            side_y = (y + step_y, x)
            touched.extend((side_x, side_y))
            x += step_x
            y += step_y
            next_x += increment_x
            next_y += increment_y
            touched.append((y, x))
        elif next_x < next_y:
            x += step_x
            next_x += increment_x
            touched.append((y, x))
        else:
            y += step_y
            next_y += increment_y
            touched.append((y, x))
    return touched


def _blocked(state: SimulationState, row: int, col: int) -> bool:
    if not (0 <= row < state.rows and 0 <= col < state.cols):
        return True
    cell = row * state.cols + col
    return (
        state.state[cell] in (BURNED, CONTAINED, NON_BURNABLE)
        or state.suppression[cell] >= 1.0
    )


def _neighbors(state: SimulationState, source: int) -> list[tuple[int, int, int, float]]:
    row, col = divmod(source, state.cols)
    result = []
    for dr, dc in _NEIGHBORS:
        target_row, target_col = row + dr, col + dc
        if not (0 <= target_row < state.rows and 0 <= target_col < state.cols):
            continue
        target = target_row * state.cols + target_col
        if state.state[target] != UNBURNED:
            continue
        if any(_blocked(state, rr, cc) for rr, cc in _ray_cells(row, col, dr, dc)):
            continue
        distance = state.cell_m * math.hypot(dr, dc)
        result.append((target, target_row, target_col, distance))
    return result


def _ignite(state: SimulationState, cell: int, time: float, events: list[dict[str, Any]]) -> None:
    if state.state[cell] != UNBURNED:
        return
    state.state[cell] = BURNING
    state.arrival_min[cell] = time
    fuel_id = int(state.landscape["fuel_id"][cell])
    duration = state.scenario.get("config", {}).get("fire", {}).get("burn_duration_min")
    if duration is None:
        duration = FUEL_TABLE[fuel_id].burn_duration_min
    state.burnout_min[cell] = time + float(duration)
    events.append({"kind": "ignition", "cell": cell, "t_min": time})


def _apply_actions(
    state: SimulationState, actions: list[dict[str, Any]], events: list[dict[str, Any]]
) -> None:
    if not isinstance(actions, list):
        raise ValueError("actions for a tick must be a list")
    kinds = {"move", "build_line", "drop", "direct_attack", "observe", "hold"}
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("each action must be an object")
        kind = action.get("kind")
        if not isinstance(kind, str) or kind not in kinds:
            raise ValueError(f"unsupported action kind: {kind!r}")
        cells = action.get("cells", [])
        if not isinstance(cells, list):
            raise ValueError("action.cells must be a list")
        indices = []
        for coordinate in cells:
            if (
                not isinstance(coordinate, list)
                or len(coordinate) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in coordinate)
            ):
                raise ValueError("action cells must be integer [row, col] pairs")
            row, col = coordinate
            if not (0 <= row < state.rows and 0 <= col < state.cols):
                raise ValueError("action cell is outside the grid")
            indices.append(row * state.cols + col)
        amount = action.get("amount", 0.0)
        if kind == "drop":
            amount = _finite_number(amount, "action.amount")
            if not 0.0 <= amount <= 1.0:
                raise ValueError("drop amount must be in [0,1]")
        for cell in indices:
            if kind == "build_line" and state.state[cell] != NON_BURNABLE:
                state.suppression[cell] = 1.0
                state.state[cell] = CONTAINED
            elif kind == "drop" and state.state[cell] not in (CONTAINED, NON_BURNABLE):
                state.moist_boost[cell] = min(1.0, state.moist_boost[cell] + amount)
                state.suppression[cell] = min(1.0, state.suppression[cell] + amount)
            elif kind == "direct_attack" and state.state[cell] == BURNING:
                state.suppression[cell] = 1.0
                state.state[cell] = CONTAINED
                state.fuel_remaining[cell] = 0.0
            if kind in ("build_line", "drop", "direct_attack"):
                events.append({"kind": kind, "cell": cell})


def _spot(
    state: SimulationState,
    tick: int,
    start_time: float,
    events: list[dict[str, Any]],
    wind_speed: float = 0.0,
    wind_to: float = 0.0,
) -> None:
    config = state.scenario.get("config", {}).get("spotting", {})
    if not config.get("enabled", False):
        return
    probability = float(config["probability_per_cell_tick"])
    max_distance = float(config["max_distance_m"])
    seed = state.scenario.get("seed", 0)
    sources = [cell for cell, code in enumerate(state.state) if code == BURNING and state.suppression[cell] < 1.0]
    for source in sources:
        if uniform(seed, source, tick, 1) >= probability:
            continue
        distance = state.cell_m + uniform(seed, source, tick, 2) * (max_distance - state.cell_m)
        u_dir = uniform(seed, source, tick, 3)
        bearing = ((wind_to + (u_dir - 0.5) * 90.0) % 360.0) if wind_speed > 0.0 else (u_dir * 360.0)
        row, col = divmod(source, state.cols)
        target_row = round(row - distance * math.cos(math.radians(bearing)) / state.cell_m)
        target_col = round(col + distance * math.sin(math.radians(bearing)) / state.cell_m)
        if 0 <= target_row < state.rows and 0 <= target_col < state.cols:
            target = target_row * state.cols + target_col
            if state.state[target] == UNBURNED and state.suppression[target] < 1.0:
                _ignite(state, target, start_time, events)
                events.append({"kind": "spot", "source": source, "cell": target, "t_min": start_time})


def _maximum_head_rate(state: SimulationState, wind_speed: float, wind_to: float) -> float:
    maximum = 0.0
    for cell, code in enumerate(state.state):
        if code != BURNING or state.suppression[cell] >= 1.0:
            continue
        fuel_id = int(state.landscape["fuel_id"][cell])
        rate, _ = head_spread(
            fuel_id,
            float(state.landscape["fuel_load_kgm2"][cell]),
            float(state.landscape["m_dead"][cell]) + state.moist_boost[cell],
            wind_speed,
            wind_to,
            float(state.landscape["slope_rad"][cell]),
            float(state.landscape["aspect_rad"][cell]),
        )
        maximum = max(maximum, rate)
    return maximum


def step(
    state: SimulationState, actions: list[dict[str, Any]], tick: int
) -> tuple[SimulationState, list[dict[str, Any]]]:
    """Advance one weather tick and return the state and ordered events."""
    if isinstance(tick, bool) or not isinstance(tick, int) or not 0 <= tick < len(state.weather["t_min"]):
        raise ValueError("tick is outside the weather timeline")
    events: list[dict[str, Any]] = []
    _apply_actions(state, actions, events)
    start_time = float(state.weather["t_min"][tick])
    end_time = start_time + state.dt_min
    wind_speed = float(state.weather["wind_speed_ms"][tick])
    wind_to = float(state.weather["wind_to_deg"][tick])
    # Expire burnouts due at or before start_time before launching spotting embers.
    for cell, code in enumerate(state.state):
        if code == BURNING and state.burnout_min[cell] <= start_time:
            state.state[cell] = BURNED
            state.fuel_remaining[cell] = 0.0
            events.append({"kind": "burnout", "cell": cell, "t_min": start_time})
    _spot(state, tick, start_time, events, wind_speed=wind_speed, wind_to=wind_to)
    # Include scheduled ignitions and newly spotted cells in CFL maximum head rate.
    maximum = _maximum_head_rate(state, wind_speed, wind_to)
    idx_ig = state.ignition_index
    while idx_ig < len(state.ignitions) and state.ignitions[idx_ig]["t_min"] <= end_time:
        cell = state.ignitions[idx_ig]["index"]
        if state.state[cell] == UNBURNED and state.suppression[cell] < 1.0:
            rate, _ = head_spread(
                int(state.landscape["fuel_id"][cell]),
                float(state.landscape["fuel_load_kgm2"][cell]),
                float(state.landscape["m_dead"][cell]) + state.moist_boost[cell],
                wind_speed,
                wind_to,
                float(state.landscape["slope_rad"][cell]),
                float(state.landscape["aspect_rad"][cell]),
            )
            maximum = max(maximum, rate)
        idx_ig += 1
    substeps = max(5, math.ceil(maximum * state.dt_min / (0.5 * state.cell_m)))
    sub_dt = state.dt_min / substeps
    fire_config = state.scenario.get("config", {}).get("fire", {})
    ellipse_lbr = float(fire_config.get("ellipse_lbr", 2.0))

    for substep in range(substeps):
        sub_start = start_time + substep * sub_dt
        sub_end = min(end_time, sub_start + sub_dt)
        while (
            state.ignition_index < len(state.ignitions)
            and state.ignitions[state.ignition_index]["t_min"] <= sub_end
        ):
            ignition = state.ignitions[state.ignition_index]
            _ignite(state, ignition["index"], ignition["t_min"], events)
            state.ignition_index += 1
        for cell, code in enumerate(state.state):
            if code == BURNING and state.burnout_min[cell] <= sub_start:
                state.state[cell] = BURNED
                state.fuel_remaining[cell] = 0.0
                events.append({"kind": "burnout", "cell": cell, "t_min": sub_start})

        candidates: dict[int, float] = {}
        sources = [
            cell for cell, code in enumerate(state.state)
            if code == BURNING and state.suppression[cell] < 1.0
        ]
        for source in sources:
            active_start = max(sub_start, state.arrival_min[source])
            active_end = min(sub_end, state.burnout_min[source])
            active_duration = active_end - active_start
            if active_duration <= 0.0:
                continue
            fuel_id = int(state.landscape["fuel_id"][source])
            row, col = divmod(source, state.cols)
            moisture = float(state.landscape["m_dead"][source]) + state.moist_boost[source]
            for target, target_row, target_col, distance in _neighbors(state, source):
                bearing = math.degrees(math.atan2(target_col - col, row - target_row)) % 360.0
                rate = directional_spread_m_min(
                    fuel_id,
                    float(state.landscape["fuel_load_kgm2"][source]),
                    moisture,
                    wind_speed,
                    wind_to,
                    float(state.landscape["slope_rad"][source]),
                    float(state.landscape["aspect_rad"][source]),
                    bearing,
                    ellipse_lbr,
                )
                if rate <= 0.0:
                    continue
                key = (source, target)
                progress = state.edge_progress.get(key, 0.0)
                remaining_distance = max(0.0, 1.0 - progress) * distance
                time_needed = remaining_distance / rate
                if time_needed <= active_duration:
                    candidates[target] = min(
                        candidates.get(target, math.inf), active_start + time_needed
                    )
                else:
                    state.edge_progress[key] = min(
                        1.0, progress + rate * active_duration / distance
                    )
        for target in sorted(candidates):
            _ignite(state, target, candidates[target], events)

        for cell, code in enumerate(state.state):
            if code == BURNING:
                initial_load = float(state.landscape["fuel_load_kgm2"][cell])
                duration = state.burnout_min[cell] - state.arrival_min[cell]
                remaining_fraction = max(
                    0.0, 1.0 - (sub_end - state.arrival_min[cell]) / duration
                )
                state.fuel_remaining[cell] = initial_load * remaining_fraction

    for cell, code in enumerate(state.state):
        if code == BURNING and state.burnout_min[cell] <= end_time:
            state.state[cell] = BURNED
            state.fuel_remaining[cell] = 0.0
            events.append(
                {"kind": "burnout", "cell": cell, "t_min": state.burnout_min[cell]}
            )
    state.state_history.append(state.state.copy())
    state.arrival_history.append(state.arrival_min.copy())
    return state, events


def _trace_arrays(state: SimulationState) -> tuple[dict[str, NpyArray], dict[str, Any]]:
    rows, cols = state.rows, state.cols
    state_values = [value for frame in state.state_history for value in frame]
    state_bytes = NpyArray.from_values("|i1", (len(state.state_history), rows, cols), state_values)
    arrival = NpyArray.from_values("<f4", (rows, cols), state.arrival_min)
    unit_values = state.units * len(state.state_history)
    units = NpyArray.from_values(
        "<f4",
        (len(state.state_history), len(state.units), 5),
        (value for unit in unit_values for value in unit),
    )
    run_hash = hashlib.sha256(state_bytes.data + arrival.data).hexdigest()
    config_hash = hashlib.sha256(
        json.dumps(state.scenario.get("config", {}), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata = {
        "seed": state.scenario.get("seed", 0),
        "config_hash": config_hash,
        "run_hash": run_hash,
    }
    return {
        "state_t": state_bytes,
        "arrival_min": arrival,
        "units": units,
    }, metadata


def run(
    landscape: dict[str, NpyArray],
    weather: dict[str, NpyArray],
    scenario: dict[str, Any],
    actions_by_tick: list[list[dict[str, Any]]] | None = None,
) -> tuple[SimulationState, list[dict[str, Any]]]:
    state = init(landscape, weather, scenario)
    all_events: list[dict[str, Any]] = []
    actions_by_tick = actions_by_tick or []
    for tick in range(len(state.weather["t_min"])):
        actions = actions_by_tick[tick] if tick < len(actions_by_tick) else []
        state, events = step(state, actions, tick)
        all_events.extend(events)
    return state, all_events


def run_files(scenario_path: str | Path, output_path: str | Path, actions_path: str | Path | None = None) -> None:
    scenario_file = Path(scenario_path).resolve()
    scenario = json.loads(scenario_file.read_text(encoding="utf-8"))
    landscape_path = (scenario_file.parent / scenario["landscape_path"]).resolve()
    weather_path = (scenario_file.parent / scenario["weather_path"]).resolve()
    actions_by_tick: list[list[dict[str, Any]]] = []
    if actions_path is not None:
        actions_data = json.loads(Path(actions_path).read_text(encoding="utf-8"))
        if isinstance(actions_data, list):
            actions_by_tick = actions_data
        elif isinstance(actions_data, dict):
            actions_by_tick = [
                actions_data.get(str(tick), []) for tick in range(len(read_npz(weather_path)["t_min"].values()))
            ]
        else:
            raise ValueError("actions file must contain a tick-indexed list or object")
    state, _ = run(read_npz(landscape_path), read_npz(weather_path), scenario, actions_by_tick)
    arrays, metadata = _trace_arrays(state)
    write_npz(
        output_path,
        arrays,
        extra_members={"meta.json": json.dumps(metadata, sort_keys=True).encode("utf-8")},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="engine")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--scenario", required=True)
    run_parser.add_argument("--actions")
    run_parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        run_files(args.scenario, args.out, args.actions)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
