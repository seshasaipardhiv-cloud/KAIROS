"""Exact CONTRACT_v0.1.md §5/§6/§7 stub engine API wrapper.

Implements:
  - init(landscape, weather, scenario) -> SimState dict
  - step(state, actions, tick) -> (SimState dict, events list)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..contract_v01 import (
    CONTRACT_STATE_BURNED,
    CONTRACT_STATE_BURNING,
    CONTRACT_STATE_CONTAINED,
    CONTRACT_STATE_NON_BURNABLE,
    CONTRACT_STATE_UNBURNED,
    splitmix64_noise_stub,
    validate_contract_actions,
    validate_contract_scenario,
)


def init(
    landscape: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """§7: init(landscape, weather, scenario) -> SimState dict."""
    validate_contract_scenario(scenario)
    grid = scenario["config"]["grid"]
    exp_h, exp_w = int(grid["rows"]), int(grid["cols"])
    h, w = landscape["fuel_load_kgm2"].shape
    if (h, w) != (exp_h, exp_w):
        raise ValueError(f"Landscape shape {(h, w)} != scenario grid {(exp_h, exp_w)}")
    if len(weather.get("wind_speed_ms", ())) == 0 or len(weather.get("wind_to_deg", ())) == 0:
        raise ValueError("Weather wind arrays must be non-empty")
    if not np.all(np.isfinite(weather["wind_speed_ms"])) or not np.all(np.isfinite(weather["wind_to_deg"])):
        raise ValueError("Weather wind arrays must be finite")
    state = np.full((h, w), CONTRACT_STATE_UNBURNED, dtype=np.int8)
    arrival_min = np.full((h, w), np.inf, dtype=np.float32)
    burnout_min = np.full((h, w), np.inf, dtype=np.float32)
    suppression = np.zeros((h, w), dtype=np.float32)
    ros_mult = np.ones((h, w), dtype=np.float32)
    moist_boost = np.zeros((h, w), dtype=np.float32)
    fuel_remaining = np.ascontiguousarray(landscape["fuel_load_kgm2"], dtype=np.float32).copy()
    if np.any(~np.isfinite(fuel_remaining)):
        raise ValueError("Landscape fuel_load_kgm2 must be finite (no NaN/inf)")

    non_burn = (landscape["valid_mask"] == 0) | (landscape["water_mask"] == 1) | (fuel_remaining <= 0.0)
    state[non_burn] = CONTRACT_STATE_NON_BURNABLE
    fuel_remaining[non_burn] = 0.0

    for ign in scenario["ignitions"]:
        r, c, t0 = int(ign["row"]), int(ign["col"]), float(ign["t_min"])
        if 0 <= r < h and 0 <= c < w and state[r, c] == CONTRACT_STATE_UNBURNED and t0 <= 0.0:
            state[r, c] = CONTRACT_STATE_BURNING
            arrival_min[r, c] = np.float32(t0)

    return {
        "state": state,
        "arrival_min": arrival_min,
        "burnout_min": burnout_min,
        "suppression": suppression,
        "ros_mult": ros_mult,
        "moist_boost": moist_boost,
        "fuel_remaining": fuel_remaining,
        "_progress": np.zeros((h, w), dtype=np.float32),
        "_landscape": landscape,
        "_weather": weather,
        "_scenario": scenario,
    }


def step(
    sim_state: dict[str, Any],
    actions: list[dict[str, Any]] | None,
    tick: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """§7: step(state, actions, tick) -> (state, events) obeying §5/§6 semantics."""
    landscape = sim_state["_landscape"]
    weather = sim_state["_weather"]
    scenario = sim_state["_scenario"]
    grid = scenario["config"]["grid"]
    h, w = sim_state["state"].shape
    if tick < 0:
        raise ValueError(f"tick must be >= 0, got {tick}")
    if len(weather["wind_speed_ms"]) == 0:
        raise ValueError("weather arrays must be non-empty")
    dt_min = float(grid["dt_min"])
    cell_m = float(grid["cell_m"])
    if not (math.isfinite(dt_min) and dt_min > 0.0):
        raise ValueError(f"dt_min must be finite and > 0, got {dt_min}")
    if not (math.isfinite(cell_m) and cell_m > 0.0):
        raise ValueError(f"cell_m must be finite and > 0, got {cell_m}")
    t_now_min = float(tick) * dt_min
    t_next_min = float(tick + 1) * dt_min
    base_spread_mps = float(scenario["config"]["fire"].get("base_spread_mps", 0.25))
    seed = int(scenario["seed"])

    state = sim_state["state"].copy()
    arrival_min = sim_state["arrival_min"].copy()
    burnout_min = sim_state["burnout_min"].copy()
    suppression = sim_state["suppression"].copy()
    ros_mult = sim_state["ros_mult"].copy()
    moist_boost = sim_state["moist_boost"].copy()
    fuel_remaining = sim_state["fuel_remaining"].copy()
    progress = sim_state["_progress"].copy()
    events: list[dict[str, Any]] = []

    if actions:
        validate_contract_actions(actions)
        for act in actions:
            kind = act["kind"]
            amt = float(act["amount"])
            for rc in act["cells"]:
                r, c = int(rc[0]), int(rc[1])
                if not (0 <= r < h and 0 <= c < w):
                    continue
                if kind == "build_line":
                    if state[r, c] in (CONTRACT_STATE_UNBURNED, CONTRACT_STATE_CONTAINED):
                        suppression[r, c] = np.float32(1.0)
                        if state[r, c] == CONTRACT_STATE_UNBURNED:
                            state[r, c] = CONTRACT_STATE_CONTAINED
                            events.append({"tick": tick, "type": "line_built", "rc": [r, c]})
                elif kind == "drop":
                    if amt < 0.0 or not math.isfinite(amt):
                        raise ValueError(f"drop amount must be finite and >= 0, got {amt}")
                    if state[r, c] in (CONTRACT_STATE_NON_BURNABLE, CONTRACT_STATE_BURNED):
                        continue
                    moist_boost[r, c] = np.float32(moist_boost[r, c] + amt)
                    suppression[r, c] = np.float32(min(1.0, float(suppression[r, c]) + 0.5 * amt))
                    events.append({"tick": tick, "type": "drop", "rc": [r, c], "amount": amt})
                elif kind == "direct_attack":
                    if amt < 0.0 or not math.isfinite(amt):
                        raise ValueError(f"direct_attack amount must be finite and >= 0, got {amt}")
                    if state[r, c] == CONTRACT_STATE_BURNING and amt > 0.0:
                        suppression[r, c] = np.float32(min(1.0, float(suppression[r, c]) + amt))
                        fuel_remaining[r, c] = np.float32(max(0.0, float(fuel_remaining[r, c]) * (1.0 - min(1.0, amt))))
                        fuel_cap = float(landscape["fuel_load_kgm2"][r, c])
                        if float(suppression[r, c]) >= 1.0 or float(fuel_remaining[r, c]) <= 0.25 * max(fuel_cap, 1e-6):
                            fuel_remaining[r, c] = np.float32(0.0)
                            state[r, c] = CONTRACT_STATE_BURNED
                            burnout_min[r, c] = np.float32(t_now_min)
                            events.append({"tick": tick, "type": "extinguished", "rc": [r, c]})

    w_idx = min(int(tick), len(weather["wind_speed_ms"]) - 1)
    ws = float(weather["wind_speed_ms"][w_idx])
    wd = float(weather["wind_to_deg"][w_idx])
    rad = math.radians(wd)
    wx = math.sin(rad)
    wy = -math.cos(rad)

    fuel_init = np.maximum(landscape["fuel_load_kgm2"], 1e-6)
    burn_rate_per_min = fuel_init / 5.0  # [ASSUMPTION] 5 min stub burnout duration
    dp_accum = np.zeros((h, w), dtype=np.float32)

    for r, c in np.argwhere(state == CONTRACT_STATE_BURNING):
        rr, cc = int(r), int(c)
        # Spread from currently burning cell BEFORE burnout so dt_min >= 5.0 still propagates
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = rr + dr, cc + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                if state[nr, nc] != CONTRACT_STATE_UNBURNED or suppression[nr, nc] >= 1.0:
                    continue
                dist = math.hypot(dr, dc)
                dot = (dr * wy + dc * wx) / dist
                w_fac = max(0.25, 1.0 + 0.25 * ws * dot)
                damp = max(0.0, 1.0 - float(suppression[nr, nc])) * max(0.1, 1.0 - 0.5 * float(moist_boost[nr, nc]))
                cell_id = nr * w + nc
                u01 = (splitmix64_noise_stub(seed, cell_id, tick, 0) >> 11) * (1.0 / (1 << 53))
                jitter = 0.95 + 0.10 * u01
                dp = (base_spread_mps * float(ros_mult[nr, nc]) * w_fac * damp * jitter * (dt_min * 60.0)) / (dist * cell_m)
                dp_accum[nr, nc] = max(dp_accum[nr, nc], np.float32(dp))

        rem = float(fuel_remaining[rr, cc]) - float(burn_rate_per_min[rr, cc]) * dt_min
        if rem <= 1e-6:
            fuel_remaining[rr, cc] = 0.0
            state[rr, cc] = CONTRACT_STATE_BURNED
            burnout_min[rr, cc] = np.float32(t_next_min)
            events.append({"tick": tick, "type": "burnout", "rc": [rr, cc]})
        else:
            fuel_remaining[rr, cc] = np.float32(max(0.0, rem))

    progress += dp_accum
    for r, c in np.argwhere((state == CONTRACT_STATE_UNBURNED) & (progress >= 1.0)):
        rr, cc = int(r), int(c)
        state[rr, cc] = CONTRACT_STATE_BURNING
        arrival_min[rr, cc] = np.float32(t_next_min)
        events.append({"tick": tick, "type": "ignited", "rc": [rr, cc]})

    # Delayed ignitions from scenario (bounds-checked & allowed to record exact earlier t_ign)
    for ign in scenario["ignitions"]:
        r, c, t_ign = int(ign["row"]), int(ign["col"]), float(ign["t_min"])
        if not (0 <= r < h and 0 <= c < w):
            continue
        if t_now_min < t_ign <= t_next_min:
            if state[r, c] == CONTRACT_STATE_UNBURNED:
                state[r, c] = CONTRACT_STATE_BURNING
                arrival_min[r, c] = np.float32(t_ign)
                events.append({"tick": tick, "type": "scheduled_ignition", "rc": [r, c]})
            elif state[r, c] == CONTRACT_STATE_BURNING and t_ign < float(arrival_min[r, c]):
                arrival_min[r, c] = np.float32(t_ign)

    next_state = {
        "state": state,
        "arrival_min": arrival_min,
        "burnout_min": burnout_min,
        "suppression": suppression,
        "ros_mult": ros_mult,
        "moist_boost": moist_boost,
        "fuel_remaining": fuel_remaining,
        "_progress": progress,
        "_landscape": landscape,
        "_weather": weather,
        "_scenario": scenario,
    }
    return next_state, events
