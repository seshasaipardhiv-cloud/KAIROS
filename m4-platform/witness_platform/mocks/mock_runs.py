"""Deterministic mock wildfire run generator (strictly simulated, contract v0.1 compliant).

Generates Landscape.npz, landscape_meta.json, Weather.npz, Scenario.json,
Observation.json, ArrivalFields.npz, Trace.npz, and Metrics.json for strategies
B0..O-full with controllable effect sizes (including null and positive effects).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from witness_platform.contracts.validators import compute_run_hash, met_from_to_deg

MASK64 = (1 << 64) - 1

# Nine-rung ablation ladder [ASSUMPTION: mock strategy names/effect sizes for offline testing]
DEFAULT_STRATEGIES: tuple[str, ...] = (
    "B0",
    "B1",
    "B2",
    "O1",
    "O2",
    "O3",
    "O4",
    "O5",
    "O-full",
)

STRATEGY_EFFECT_DEFAULTS: dict[str, float] = {
    "B0": 0.00,      # Do-nothing / reactive baseline
    "B1": 0.04,      # Static dispatch
    "B2": 0.08,      # Heuristic nearest-front
    "O1": 0.13,      # + deterministic spread forecast
    "O2": 0.18,      # + posterior arrival fields
    "O3": 0.23,      # + risk-aware resource allocation
    "O4": 0.28,      # + observation scheduling (VOI)
    "O5": 0.33,      # + trust-weighted suppression
    "O-full": 0.38,  # Full closed-loop WITNESS policy
}


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def splitmix64_noise(seed: int, cell_id: int, step: int, stream_id: int = 0) -> int:
    """Mock counter-based splitmix64-style noise [ASSUMPTION pending m2-physics/spec/rng.md]."""
    mixed = splitmix64(seed & MASK64)
    mixed = splitmix64(mixed ^ (cell_id & MASK64))
    mixed = splitmix64(mixed ^ ((step * 0xD2B74407B1CE6E93) & MASK64))
    return splitmix64(mixed ^ ((stream_id * 0x9E3779B97F4A7C15) & MASK64))


def _u01(seed: int, cell_id: int, step: int, stream_id: int = 0) -> float:
    return (splitmix64_noise(seed, cell_id, step, stream_id) >> 11) * (1.0 / (1 << 53))


def _build_grid_defaults(grid: Mapping[str, Any] | None = None) -> dict[str, Any]:
    g = dict(grid or {})
    rows = int(g.get("rows", 24))
    cols = int(g.get("cols", 32))
    cell_m = float(g.get("cell_m", 45.0))
    dt_min = float(g.get("dt_min", 5.0))
    t_steps = int(g.get("t_steps", 20))
    return {"rows": rows, "cols": cols, "cell_m": cell_m, "dt_min": dt_min, "t_steps": t_steps}


def _make_scenario_bundle(
    scenario_id: str,
    seed: int,
    grid: Mapping[str, Any],
    wind_from_deg: float = 250.0,
    wind_speed_ms: float = 7.5,
    n_ignitions: int = 1,
    n_units: int = 4,
    m_dead_scale: float = 1.0,
    blocked_roads: bool = False,
) -> dict[str, Any]:
    rows, cols = grid["rows"], grid["cols"]
    cell_m, dt_min, t_steps = grid["cell_m"], grid["dt_min"], grid["t_steps"]
    rng = np.random.default_rng(splitmix64(seed ^ hash_str(scenario_id)) & 0xFFFFFFFF)

    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    yn = yy / max(1, rows - 1)
    xn = xx / max(1, cols - 1)
    elevation = np.ascontiguousarray(
        120.0 + 220.0 * np.sin(np.pi * xn) * np.cos(0.6 * np.pi * yn)
        + 35.0 * np.cos(2.0 * np.pi * xn) * np.sin(np.pi * yn),
        dtype=np.float32,
    )
    gy, gx = np.gradient(elevation, cell_m)
    slope = np.ascontiguousarray(np.arctan(np.hypot(gx, gy)), dtype=np.float32)
    aspect = (np.degrees(np.arctan2(-gx, gy)) % 360.0) * (np.pi / 180.0)
    aspect = np.ascontiguousarray(np.where(aspect.astype(np.float64) >= 2.0 * np.pi, 0.0, aspect), dtype=np.float32)

    fuel_id = np.ascontiguousarray(rng.integers(1, 5, size=(rows, cols), dtype=np.int16))
    fuel_load = np.ascontiguousarray(0.6 + 0.5 * fuel_id.astype(np.float32) + rng.uniform(-0.1, 0.2, (rows, cols)).astype(np.float32))
    canopy = np.ascontiguousarray(np.clip(rng.uniform(0.1, 0.9, (rows, cols)), 0.0, 1.0).astype(np.float32))
    m_dead = np.ascontiguousarray(np.clip(rng.uniform(0.06, 0.24, (rows, cols)) * m_dead_scale, 0.02, 0.6).astype(np.float32))

    road_mask = np.zeros((rows, cols), dtype=np.uint8)
    if not blocked_roads:
        road_mask[rows // 2, :] = 1
        road_mask[:, cols // 2] = 1
    water_mask = np.zeros((rows, cols), dtype=np.uint8)
    water_mask[max(0, rows - 2):, :max(1, cols // 8)] = 1
    valid_mask = np.ones((rows, cols), dtype=np.uint8)

    asset_value = np.ascontiguousarray(
        5.0 * np.exp(-(((xn - 0.72) ** 2 + (yn - 0.42) ** 2) / 0.04))
        + 3.0 * np.exp(-(((xn - 0.28) ** 2 + (yn - 0.72) ** 2) / 0.05)),
        dtype=np.float32,
    )
    trust = np.ascontiguousarray(np.clip(0.55 + 0.4 * rng.random((rows, cols)), 0.0, 1.0).astype(np.float32))

    landscape = {
        "elevation_m": elevation,
        "slope_rad": slope,
        "aspect_rad": aspect,
        "fuel_id": fuel_id,
        "fuel_load_kgm2": fuel_load,
        "canopy_cover": canopy,
        "m_dead": m_dead,
        "road_mask": np.ascontiguousarray(road_mask),
        "water_mask": np.ascontiguousarray(water_mask),
        "valid_mask": np.ascontiguousarray(valid_mask),
        "asset_value": asset_value,
        "trust": trust,
    }

    landscape_meta = {
        name: {
            "source": "witness-m4-mock-generator",
            "native_res_m": cell_m,
            "timestamp": "2026-12-19T00:00:00Z",
            "quality": "synthetic-mock",
            "tag": "simulated",
        }
        for name in landscape
    }

    wind_to = met_from_to_deg(wind_from_deg)
    t_arr = np.arange(t_steps, dtype=np.float64) * dt_min
    weather = {
        "t_min": np.ascontiguousarray(t_arr),
        "wind_speed_ms": np.ascontiguousarray(
            np.clip(wind_speed_ms + 1.2 * np.sin(t_arr / 25.0), 0.5, 25.0).astype(np.float32)
        ),
        "wind_to_deg": np.ascontiguousarray(
            ((wind_to + 8.0 * np.sin(t_arr / 30.0)) % 360.0).astype(np.float32)
        ),
        "temp_c": np.ascontiguousarray((28.0 + 4.0 * np.sin(t_arr / 40.0)).astype(np.float32)),
        "rh_pct": np.ascontiguousarray(np.clip(28.0 - 5.0 * np.sin(t_arr / 40.0), 5.0, 95.0).astype(np.float32)),
        "precip_mm": np.ascontiguousarray(np.zeros(t_steps, dtype=np.float32)),
    }

    ignitions = []
    for k in range(max(1, n_ignitions)):
        ir = int(np.clip(rows * (0.45 + 0.12 * (k - (n_ignitions - 1) / 2.0)), 1, max(1, rows - 2)))
        ic = int(np.clip(cols * (0.28 + 0.18 * (k % 2)), 1, max(1, cols - 2)))
        ignitions.append({"row": ir, "col": ic, "t_min": float(k * dt_min)})

    units_spec = [
        {"type": "crew", "count": max(1, n_units - (1 if n_units >= 2 else 0)), "start_rc": [max(0, rows // 2), max(0, 1)]},
    ]
    if n_units >= 2:
        units_spec.append({"type": "air", "count": 1, "start_rc": [max(0, 1), max(0, cols - 2)]})

    scenario = {
        "id": scenario_id,
        "seed": int(seed & MASK64),
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": cell_m, "dt_min": dt_min, "t_steps": t_steps},
            "fire": {"base_spread_prob": 0.48, "wind_gain": 0.04},  # [ASSUMPTION]
            "spotting": {"enabled": False, "prob": 0.0},
            "noise": {"rng": "mock-splitmix64"},
            "objective": {  # [ASSUMPTION: lower-is-better mock objective]
                "w_burned_ha": 1.0,
                "w_assets_lost": 6.0,
                "w_water": 0.15,
                "w_line_cells": 0.05,
                "w_travel_km": 0.25,
            },
        },
        "ignitions": ignitions,
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": units_spec,
    }
    return {
        "landscape": landscape,
        "landscape_meta": landscape_meta,
        "weather": weather,
        "scenario": scenario,
    }


def hash_str(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


def simulate_mock_run(
    scenario_id: str,
    strategy: str,
    seed: int,
    grid: Mapping[str, Any] | None = None,
    effect_size: float | None = None,
    wind_from_deg: float = 250.0,
    wind_speed_ms: float = 7.5,
    n_ignitions: int = 1,
    n_units: int = 4,
    m_dead_scale: float = 1.0,
    blocked_roads: bool = False,
    spotting: bool = False,
    obs_delay_min: float = 0.0,
    spread_bias: float = 1.0,
    unit_effectiveness: float = 1.0,
) -> dict[str, Any]:
    """Run a fast, deterministic mock wildfire + suppression simulation."""
    g = _build_grid_defaults(grid)
    bundle = _make_scenario_bundle(
        scenario_id=scenario_id,
        seed=seed,
        grid=g,
        wind_from_deg=wind_from_deg,
        wind_speed_ms=wind_speed_ms,
        n_ignitions=n_ignitions,
        n_units=n_units,
        m_dead_scale=m_dead_scale,
        blocked_roads=blocked_roads,
    )
    rows, cols, cell_m, dt_min, t_steps = g["rows"], g["cols"], g["cell_m"], g["dt_min"], g["t_steps"]
    landscape = bundle["landscape"]
    weather = bundle["weather"]
    scenario = bundle["scenario"]
    scenario["config"]["spotting"]["enabled"] = bool(spotting)

    eff = STRATEGY_EFFECT_DEFAULTS.get(strategy, 0.0) if effect_size is None else float(effect_size)
    # Apply unit effectiveness and observation delay penalty cleanly
    eff_adj = max(0.0, min(0.92, eff * unit_effectiveness * max(0.2, 1.0 - 0.01 * obs_delay_min)))
    if blocked_roads:
        eff_adj *= 0.82

    state = np.zeros((rows, cols), dtype=np.int8)
    state[landscape["water_mask"] > 0] = 4
    arrival_min = np.full((rows, cols), np.inf, dtype=np.float32)
    burn_age = np.zeros((rows, cols), dtype=np.int32)
    suppression = np.zeros((rows, cols), dtype=np.float32)

    state_t = np.zeros((t_steps, rows, cols), dtype=np.int8)
    total_units = max(1, n_units)
    units_arr = np.zeros((t_steps, total_units, 5), dtype=np.float32)
    # Initialize unit positions on non-water cells
    passable_pts = np.argwhere(landscape["water_mask"] == 0)
    unit_rc = np.zeros((total_units, 2), dtype=np.float32)
    for i in range(total_units):
        ur, uc = min(rows - 1, 2 + 2 * i), min(cols - 1, 2)
        if landscape["water_mask"][ur, uc] > 0 and passable_pts.size > 0:
            dists = (passable_pts[:, 0] - ur) ** 2 + (passable_pts[:, 1] - uc) ** 2
            best = passable_pts[int(np.argmin(dists))]
            ur, uc = int(best[0]), int(best[1])
        unit_rc[i, 0] = float(ur)
        unit_rc[i, 1] = float(uc)
    unit_water = np.full((total_units,), 10.0, dtype=np.float32)

    road_bonus = 1.0 - 0.1 * landscape["road_mask"].astype(np.float32)
    water_units = 0.0
    line_cells = 0
    travel_km = 0.0
    t_contain_min: float | None = None
    had_fire = False
    max_ign_t_min = max((float(ign["t_min"]) for ign in scenario["ignitions"]), default=0.0)

    # Base seed combines scenario_id and seed so CRN holds across strategies for same (scenario, seed)
    crn_seed = (seed ^ hash_str(scenario_id)) & MASK64

    for t in range(t_steps):
        cur_t_min = float(t * dt_min)
        # Apply scheduled ignitions
        for ign in scenario["ignitions"]:
            if abs(ign["t_min"] - cur_t_min) < 1e-6 or (t == 0 and ign["t_min"] <= 0.0):
                ir, ic = ign["row"], ign["col"]
                if state[ir, ic] == 0:
                    state[ir, ic] = 1
                    arrival_min[ir, ic] = cur_t_min
                    had_fire = True

        # Strategy places preventive firelines & directs units (deterministic given seed & strategy)
        burning_pts = np.argwhere(state == 1)
        if burning_pts.size > 0 and eff_adj > 0.0:
            mean_r = float(np.mean(burning_pts[:, 0]))
            mean_c = float(np.mean(burning_pts[:, 1]))
            for u in range(total_units):
                target_r = float(np.clip(mean_r + (u - total_units / 2.0), 0, rows - 1))
                target_c = float(np.clip(mean_c + 1.5, 0, cols - 1))
                step_r = float(np.clip(target_r - unit_rc[u, 0], -1.2, 1.2))
                step_c = float(np.clip(target_c - unit_rc[u, 1], -1.2, 1.2))
                unit_rc[u, 0] += step_r
                unit_rc[u, 1] += step_c
                travel_km += float(np.hypot(step_r, step_c) * cell_m / 1000.0)
                rr, cc = int(round(unit_rc[u, 0])), int(round(unit_rc[u, 1]))
                if state[rr, cc] == 0 and eff_adj > 0.05:
                    suppression[rr, cc] = min(1.0, suppression[rr, cc] + 0.5 + 0.6 * eff_adj)
                    line_cells += 1
                elif state[rr, cc] == 1 and eff_adj > 0.05 and unit_water[u] > 0.0:
                    spend = float(min(unit_water[u], 0.4 + 0.8 * eff_adj))
                    unit_water[u] = max(0.0, float(unit_water[u]) - spend)
                    water_units += spend
                    suppression[rr, cc] = 1.0
                    state[rr, cc] = 3
        elif burning_pts.size > 0:
            # Passive units still logged
            pass

        # Record unit states: [r, c, state_id, water, cooldown]
        for u in range(total_units):
            units_arr[t, u, 0] = unit_rc[u, 0]
            units_arr[t, u, 1] = unit_rc[u, 1]
            units_arr[t, u, 2] = 1.0 if (eff_adj > 0.0 and burning_pts.size > 0) else 0.0
            units_arr[t, u, 3] = float(unit_water[u])
            units_arr[t, u, 4] = 0.0

        state_t[t] = state

        # Spread step (common random numbers per (cell, t))
        w_rad = np.deg2rad(float(weather["wind_to_deg"][t]))
        wx, wy = float(np.sin(w_rad)), float(-np.cos(w_rad))  # row 0 = north
        ws = float(weather["wind_speed_ms"][t])
        next_state = state.copy()

        new_burning = np.argwhere(state == 1)
        for r_i, c_i in new_burning:
            r, c = int(r_i), int(c_i)
            burn_age[r, c] += 1
            if burn_age[r, c] >= 4:
                next_state[r, c] = 2  # burned
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                        continue
                    if state[nr, nc] != 0 or suppression[nr, nc] >= 1.0:
                        continue
                    norm = float(np.hypot(dr, dc))
                    align = (dr * wy + dc * wx) / norm
                    wind_factor = 1.0 + 0.06 * ws * max(-0.2, align)
                    moist_factor = float(np.clip(1.25 - 2.2 * landscape["m_dead"][nr, nc], 0.25, 1.3))
                    base_p = 0.34 * spread_bias * wind_factor * moist_factor * float(road_bonus[nr, nc])
                    # Policy slows spread via suppression / proactive targeting
                    eff_p = base_p * (1.0 - eff_adj) * (1.0 - 0.8 * float(suppression[nr, nc]))
                    eff_p = float(np.clip(eff_p, 0.0, 0.95))
                    u_rand = _u01(crn_seed, nr * cols + nc, t, stream_id=1)
                    if u_rand < eff_p:
                        next_state[nr, nc] = 1
                        if not np.isfinite(arrival_min[nr, nc]):
                            arrival_min[nr, nc] = float((t + 1) * dt_min)
                        had_fire = True

            if spotting and ws > 4.0:
                sp_u = _u01(crn_seed, r * cols + c, t, stream_id=2)
                if sp_u < 0.05 * spread_bias * (1.0 - 0.5 * eff_adj):
                    sr = int(np.clip(r + round(wy * 3.0), 0, rows - 1))
                    sc = int(np.clip(c + round(wx * 3.0), 0, cols - 1))
                    if state[sr, sc] == 0 and suppression[sr, sc] < 1.0:
                        next_state[sr, sc] = 1
                        if not np.isfinite(arrival_min[sr, sc]):
                            arrival_min[sr, sc] = float((t + 1) * dt_min)

        state = next_state
        if np.any(state == 1):
            t_contain_min = None
        elif had_fire and cur_t_min >= max_ign_t_min and t_contain_min is None:
            t_contain_min = float((t + 1) * dt_min)

    state_t = np.ascontiguousarray(state_t, dtype=np.int8)
    arrival_min = np.ascontiguousarray(arrival_min, dtype=np.float32)
    units_arr = np.ascontiguousarray(units_arr, dtype=np.float32)
    run_hash = compute_run_hash(state_t, arrival_min)
    cfg_hash = hashlib.sha256(
        json.dumps(scenario["config"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    burned_mask = np.isin(state_t[-1], [1, 2, 3])
    burned_ha = float(np.sum(burned_mask) * (cell_m * cell_m) / 10_000.0)
    assets_lost = float(np.sum(landscape["asset_value"][burned_mask]))
    w = scenario["config"]["objective"]
    J = float(
        w["w_burned_ha"] * burned_ha
        + w["w_assets_lost"] * assets_lost
        + w["w_water"] * water_units
        + w["w_line_cells"] * line_cells
        + w["w_travel_km"] * travel_km
    )

    metrics = {
        "burned_ha": round(burned_ha, 6),
        "t_contain_min": t_contain_min,
        "water_units": round(water_units, 6),
        "line_cells": int(line_cells),
        "travel_km": round(travel_km, 6),
        "assets_lost": round(assets_lost, 6),
        "J": round(J, 6),
        "run_hash": run_hash,
    }
    trace_meta = {
        "seed": int(seed & MASK64),
        "config_hash": cfg_hash,
        "run_hash": run_hash,
        "strategy": strategy,
        "scenario_id": scenario_id,
        "tag": "simulated",
    }

    # Build sparse mock Observation.json (explicitly masked; mask=0 MUST have value=null, never no-fire)
    rc = max(2, rows // 2)
    cc = max(2, cols // 2)
    obs_mask = np.ones((rc, cc), dtype=np.uint8)
    obs_values: list[list[float | None]] = [[None for _ in range(cc)] for _ in range(rc)]
    obs_quality = np.full((rc, cc), 0.85, dtype=np.float32)
    mid_t = min(t_steps - 1, t_steps // 2)
    for r in range(rc):
        for c in range(cc):
            if _u01(crn_seed, r * cc + c, mid_t, stream_id=3) < 0.25:
                obs_mask[r, c] = 0
                obs_quality[r, c] = 0.0
                obs_values[r][c] = None
            else:
                patch = state_t[mid_t, 2 * r:2 * r + 2, 2 * c:2 * c + 2]
                obs_values[r][c] = round(float(np.mean(patch == 1)) if patch.size else 0.0, 4)
    observation = {
        "sensor": "mock_coarse_ir",
        "t_min_acquired": float(mid_t * dt_min),
        "latency_min": float(dt_min),
        "footprint_m": float(cell_m * 2.0),
        "mask": obs_mask.tolist(),
        "values": obs_values,
        "quality": np.round(obs_quality, 4).tolist(),
    }

    # ArrivalFields mock posterior around arrival_min (water/invalid cells stay inf with burn_prob=0)
    non_burnable = (landscape["water_mask"] > 0) | (landscape["valid_mask"] == 0)
    finite = np.isfinite(arrival_min) & (~non_burnable)
    p20 = np.ascontiguousarray(np.where(finite, np.maximum(0.0, arrival_min * 0.82), np.inf), dtype=np.float32)
    p50 = np.ascontiguousarray(np.where(non_burnable, np.inf, arrival_min), dtype=np.float32)
    p80 = np.ascontiguousarray(np.where(finite, arrival_min * 1.18 + dt_min, np.inf), dtype=np.float32)
    burn_prob = np.ascontiguousarray(np.where(non_burnable, 0.0, np.where(finite, 0.78, 0.08)), dtype=np.float32)
    arrival_fields = {"p20_min": p20, "p50_min": p50, "p80_min": p80, "burn_prob": burn_prob}

    return {
        "bundle": bundle,
        "trace": {"state_t": state_t, "arrival_min": arrival_min, "units": units_arr},
        "trace_meta": trace_meta,
        "metrics": metrics,
        "observation": observation,
        "arrival_fields": arrival_fields,
    }


def generate_mock_dataset(
    out_dir: Path,
    n_scenarios: int = 12,
    seeds: Sequence[int] = (101, 102, 103),
    strategies: Sequence[str] = DEFAULT_STRATEGIES,
    grid: Mapping[str, Any] | None = None,
    effect_overrides: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Generate a full mock dataset directory (scenarios + per-strategy/seed runs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g = _build_grid_defaults(grid)
    overrides = dict(effect_overrides or {})
    scenarios_list: list[str] = []
    runs_manifest: list[dict[str, Any]] = []

    for s_idx in range(n_scenarios):
        scn_id = f"scn_{s_idx + 1:03d}"
        scenarios_list.append(scn_id)
        scn_dir = out_dir / "scenarios" / scn_id
        scn_dir.mkdir(parents=True, exist_ok=True)
        wind_from = 210.0 + (s_idx * 17.0) % 120.0
        wind_spd = 4.5 + (s_idx % 5) * 1.6
        n_ign = 1 + (1 if s_idx % 4 == 3 else 0)
        m_scale = 0.75 + 0.15 * (s_idx % 4)
        first_saved = False

        for strat in strategies:
            eff = overrides.get(strat, STRATEGY_EFFECT_DEFAULTS.get(strat, 0.0))
            for sd in seeds:
                res = simulate_mock_run(
                    scenario_id=scn_id,
                    strategy=strat,
                    seed=int(sd),
                    grid=g,
                    effect_size=eff,
                    wind_from_deg=wind_from,
                    wind_speed_ms=wind_spd,
                    n_ignitions=n_ign,
                    m_dead_scale=m_scale,
                )
                if not first_saved:
                    np.savez(scn_dir / "Landscape.npz", **res["bundle"]["landscape"])
                    (scn_dir / "landscape_meta.json").write_text(
                        json.dumps(res["bundle"]["landscape_meta"], indent=2) + "\n", encoding="utf-8"
                    )
                    np.savez(scn_dir / "Weather.npz", **res["bundle"]["weather"])
                    (scn_dir / "Scenario.json").write_text(
                        json.dumps(res["bundle"]["scenario"], indent=2) + "\n", encoding="utf-8"
                    )
                    (scn_dir / "Observation.json").write_text(
                        json.dumps(res["observation"], indent=2) + "\n", encoding="utf-8"
                    )
                    np.savez(scn_dir / "ArrivalFields.npz", **res["arrival_fields"])
                    first_saved = True

                run_dir = out_dir / "runs" / scn_id / strat / f"seed_{sd}"
                run_dir.mkdir(parents=True, exist_ok=True)
                trace_path = run_dir / "Trace.npz"
                metrics_path = run_dir / "Metrics.json"
                np.savez(
                    trace_path,
                    state_t=res["trace"]["state_t"],
                    arrival_min=res["trace"]["arrival_min"],
                    units=res["trace"]["units"],
                    meta_json=np.array(json.dumps(res["trace_meta"])),
                )
                metrics_path.write_text(json.dumps(res["metrics"], indent=2) + "\n", encoding="utf-8")
                runs_manifest.append(
                    {
                        "scenario_id": scn_id,
                        "strategy": strat,
                        "seed": int(sd),
                        "effect_size": eff,
                        "horizon_min": float(g["t_steps"] * g["dt_min"]),
                        "trace_path": str(trace_path.relative_to(out_dir)).replace("\\", "/"),
                        "metrics_path": str(metrics_path.relative_to(out_dir)).replace("\\", "/"),
                        "metrics": res["metrics"],
                    }
                )

    manifest = {
        "provenance": "simulated",
        "grid": g,
        "scenarios": scenarios_list,
        "strategies": list(strategies),
        "seeds": [int(s) for s in seeds],
        "runs": runs_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
