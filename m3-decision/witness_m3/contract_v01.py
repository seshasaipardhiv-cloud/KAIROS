"""Exact adapter & validators for the frozen repository contract `contracts/CONTRACT_v0.1.md`.

Maps `m3-decision`'s internal representations losslessly into the canonical formats:
  - Landscape.npz + landscape_meta.json (§2)
  - Weather.npz (§3)
  - Scenario.json (§4)
  - SimState (§5)
  - Actions per tick (§6)
  - Trace.npz with exact little-endian SHA-256 run_hash (§8)
  - Observation.json mask rule: unobserved cell is NEVER a no-fire label (§9)
  - ArrivalFields.npz with p20_min/p50_min/p80_min/burn_prob in minutes (§10)
  - Metrics.json with burned_ha/t_contain_min/water_units/line_cells/travel_km/assets_lost/J/run_hash (§11)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import build_slope_raster
from .contract import ArrivalFields, CellState
from .provenance import config_hash
from .simulator import EpisodeResult

# §5 SimState canonical i8 state codes
CONTRACT_STATE_UNBURNED = 0
CONTRACT_STATE_BURNING = 1
CONTRACT_STATE_BURNED = 2
CONTRACT_STATE_CONTAINED = 3
CONTRACT_STATE_NON_BURNABLE = 4

CONTRACT_ACTION_KINDS = frozenset({"move", "build_line", "drop", "direct_attack", "observe", "hold"})
VALID_TAGS = frozenset({"observed", "derived", "forecast", "simulated"})

# Unit state_id encoding for Trace.npz `units` array (T, U, 5) = [r, c, state_id, water, cooldown]
UNIT_STATE_TO_ID: dict[str, float] = {
    "IDLE": 0.0,
    "MOVING": 1.0,
    "SUPPRESSING": 2.0,
    "COOLDOWN": 3.0,
    "REFILLING": 4.0,
    "LOST": 5.0,
}

INTERNAL_ACTION_TO_KIND: dict[str, str] = {
    "MOVE": "move",
    "BUILD_LINE": "build_line",
    "SUPPRESS": "direct_attack",
    "OBSERVE": "observe",
    "IDLE": "hold",
    "COOLDOWN": "hold",
    "REFILL": "hold",
    "WITHDRAW": "move",
}


def wind_from_to_deg(wind_from_deg: float) -> float:
    """§1: Convert meteorological wind-FROM degrees to wind_to_deg = (from + 180) mod 360."""
    return float((float(wind_from_deg) + 180.0) % 360.0)


def compute_run_hash(state_t: np.ndarray, arrival_min: np.ndarray) -> str:
    """§8: sha256 of little-endian bytes of state_t (i8) followed by arrival_min (f32)."""
    st_le = np.ascontiguousarray(state_t, dtype="<i1")
    ar_le = np.ascontiguousarray(arrival_min, dtype="<f4")
    h = hashlib.sha256()
    h.update(st_le.tobytes(order="C"))
    h.update(ar_le.tobytes(order="C"))
    return h.hexdigest()


def _map_internal_cell_state_to_contract(state: np.ndarray) -> np.ndarray:
    out = np.zeros(state.shape, dtype=np.int8)
    out[state == CellState.UNBURNED] = CONTRACT_STATE_UNBURNED
    out[state == CellState.BURNING] = CONTRACT_STATE_BURNING
    out[state == CellState.BURNED] = CONTRACT_STATE_BURNED
    out[state == CellState.BARRIER] = CONTRACT_STATE_CONTAINED
    return np.ascontiguousarray(out, dtype=np.int8)


def build_contract_landscape(
    cfg: dict[str, Any],
    *,
    tag: str = "simulated",
    source: str = "m3-decision/synthetic_config",
    timestamp: str = "2026-12-19T00:00:00Z",
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Build exact §2 Landscape.npz arrays and landscape_meta.json dict."""
    if tag not in VALID_TAGS:
        raise ValueError(f"Invalid tag: {tag!r}")
    rows = int(cfg["grid"]["rows"])
    cols = int(cfg["grid"]["cols"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    shape = (rows, cols)

    slope_deg = build_slope_raster(cfg)
    slope_rad = np.ascontiguousarray(np.deg2rad(slope_deg), dtype=np.float32)
    elevation_m = np.ascontiguousarray(np.zeros(shape, dtype=np.float32))
    aspect_rad = np.ascontiguousarray(np.zeros(shape, dtype=np.float32))
    fuel_id = np.ascontiguousarray(np.ones(shape, dtype=np.int16))
    fuel_load = np.ascontiguousarray(
        np.full(shape, float(cfg.get("fuel_load_kg_m2", 1.2)), dtype=np.float32)
    )
    canopy_cover = np.ascontiguousarray(np.full(shape, 0.3, dtype=np.float32))  # [ASSUMPTION]
    m_dead = np.ascontiguousarray(np.full(shape, 0.12, dtype=np.float32))       # [ASSUMPTION]
    road_mask = np.ascontiguousarray(np.zeros(shape, dtype=np.uint8))
    water_mask = np.ascontiguousarray(np.zeros(shape, dtype=np.uint8))
    valid_mask = np.ascontiguousarray(np.ones(shape, dtype=np.uint8))
    asset_value = np.ascontiguousarray(np.zeros(shape, dtype=np.float32))
    trust = np.ascontiguousarray(np.ones(shape, dtype=np.float32))

    for r, c in cfg.get("roads", []):
        road_mask[int(r), int(c)] = 1
    for r, c in cfg.get("barriers", []):
        water_mask[int(r), int(c)] = 1
        fuel_load[int(r), int(c)] = 0.0
    for asset in cfg.get("assets", []):
        ar, ac = int(asset["cell"][0]), int(asset["cell"][1])
        asset_value[ar, ac] += float(asset["value"])

    arrays = {
        "elevation_m": elevation_m,
        "slope_rad": slope_rad,
        "aspect_rad": aspect_rad,
        "fuel_id": fuel_id,
        "fuel_load_kgm2": fuel_load,
        "canopy_cover": canopy_cover,
        "m_dead": m_dead,
        "road_mask": road_mask,
        "water_mask": water_mask,
        "valid_mask": valid_mask,
        "asset_value": asset_value,
        "trust": trust,
    }
    meta = {
        k: {
            "source": source,
            "native_res_m": cell_m,
            "timestamp": timestamp,
            "quality": "synthetic_stub",
            "tag": tag,
        }
        for k in arrays
    }
    validate_contract_landscape(arrays, meta, shape)
    return arrays, meta


def build_contract_weather(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build exact §3 Weather.npz arrays (one entry per dt_min)."""
    dt_min = float(cfg["time"]["dt_s"]) / 60.0
    horizon = int(cfg["time"]["horizon_steps"])
    t_len = horizon + 1

    t_min = np.ascontiguousarray(np.arange(t_len, dtype=np.float64) * dt_min)
    ws = float(cfg["weather"]["wind_speed_mps"])
    wd = float(cfg["weather"]["wind_dir_deg"])
    wind_speed_ms = np.full((t_len,), ws, dtype=np.float32)
    wind_to_deg = np.full((t_len,), wd, dtype=np.float32)
    temp_c = np.full((t_len,), 28.0, dtype=np.float32)     # [ASSUMPTION]
    rh_pct = np.full((t_len,), 30.0, dtype=np.float32)     # [ASSUMPTION]
    precip_mm = np.zeros((t_len,), dtype=np.float32)

    events = sorted(cfg.get("wind_events", []), key=lambda e: int(e["step"]))
    for ev in events:
        step = int(ev["step"])
        if 0 <= step < t_len:
            wind_speed_ms[step:] = float(ev["wind_speed_mps"])
            wind_to_deg[step:] = float(ev["wind_dir_deg"]) % 360.0

    weather = {
        "t_min": t_min,
        "wind_speed_ms": np.ascontiguousarray(wind_speed_ms),
        "wind_to_deg": np.ascontiguousarray(wind_to_deg),
        "temp_c": np.ascontiguousarray(temp_c),
        "rh_pct": np.ascontiguousarray(rh_pct),
        "precip_mm": np.ascontiguousarray(precip_mm),
    }
    validate_contract_weather(weather)
    return weather


def build_contract_scenario(
    cfg: dict[str, Any],
    *,
    landscape_path: str = "Landscape.npz",
    weather_path: str = "Weather.npz",
) -> dict[str, Any]:
    """Build exact §4 Scenario.json dict."""
    rows = int(cfg["grid"]["rows"])
    cols = int(cfg["grid"]["cols"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    dt_min = float(cfg["time"]["dt_s"]) / 60.0
    horizon = int(cfg["time"]["horizon_steps"])

    unit_groups: list[dict[str, Any]] = []
    for u in cfg.get("units", []):
        unit_groups.append(
            {
                "type": str(u["type"]),
                "count": 1,
                "start_rc": [int(u["cell"][0]), int(u["cell"][1])],
            }
        )

    scenario = {
        "id": str(cfg.get("scenario_id", "unnamed")),
        "seed": int(cfg["seed"]) & 0xFFFFFFFFFFFFFFFF,
        "config": {
            "grid": {
                "rows": rows,
                "cols": cols,
                "cell_m": cell_m,
                "dt_min": dt_min,
                "horizon_steps": horizon,
            },
            "fire": {
                "base_spread_mps": float(cfg.get("base_spread_mps", 0.25)),
                "fuel_load_kgm2": float(cfg.get("fuel_load_kg_m2", 1.2)),
                "heat_yield_kj_kg": float(cfg.get("heat_yield_kj_kg", 18000.0)),
            },
            "spotting": {"enabled": False},
            "noise": {"model": "counter_splitmix64_stub"},
            "objective": {"asset_loss_weight": 5.0, "area_loss_weight": 1.0},
        },
        "ignitions": [
            {"row": int(r), "col": int(c), "t_min": 0.0}
            for r, c in cfg["ignitions"]
        ],
        "landscape_path": landscape_path,
        "weather_path": weather_path,
        "units": unit_groups,
    }
    validate_contract_scenario(scenario)
    return scenario


def convert_actions_to_contract(actions_log: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Convert internal episode actions_log to §6 per-tick JSON lists."""
    unit_ids: dict[str, int] = {}
    ticks: list[list[dict[str, Any]]] = []
    for step in actions_log["steps"]:
        tick_list: list[dict[str, Any]] = []
        for act in step["actions"]:
            uid_str = str(act["unit_id"])
            if uid_str not in unit_ids:
                unit_ids[uid_str] = len(unit_ids)
            kind = INTERNAL_ACTION_TO_KIND.get(str(act["action"]), "hold")
            target = act.get("target_cell") or act.get("to_cell")
            if kind == "move":
                cells = [[int(act["to_cell"][0]), int(act["to_cell"][1])]]
                amount = 0.0
            elif kind in ("build_line", "direct_attack", "observe") and target is not None:
                cells = [[int(target[0]), int(target[1])]]
                amount = 1.0 if kind == "build_line" else float(act.get("suppression_effect", 1.0))
            else:
                cells = [[int(act["to_cell"][0]), int(act["to_cell"][1])]]
                amount = 0.0
            tick_list.append(
                {
                    "unit_id": int(unit_ids[uid_str]),
                    "kind": kind,
                    "cells": cells,
                    "amount": float(amount),
                }
            )
        validate_contract_actions(tick_list)
        ticks.append(tick_list)
    return ticks


def export_contract_trace(
    episode: EpisodeResult,
    out_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build (and optionally save) exact §8 Trace.npz arrays and meta.json."""
    state_t = _map_internal_cell_state_to_contract(episode.trace.state)
    arrival_min = np.ascontiguousarray(episode.trace.arrival_time_s / np.float32(60.0), dtype=np.float32)

    t_steps = state_t.shape[0]
    n_units = len(episode.units)
    units_arr = np.zeros((t_steps, n_units, 5), dtype=np.float32)
    dt_s = float(episode.metrics["grid"]["dt_s"])
    unit_index = {u.unit_id: i for i, u in enumerate(episode.units)}

    # Populate tick 0 from initial action from_cell if available, else final unit cell
    if episode.actions_log["steps"]:
        for act in episode.actions_log["steps"][0]["actions"]:
            ui = unit_index[act["unit_id"]]
            units_arr[0, ui, 0] = float(act["from_cell"][0])
            units_arr[0, ui, 1] = float(act["from_cell"][1])
            units_arr[0, ui, 2] = 0.0
            units_arr[0, ui, 3] = float(episode.units[ui].spec.capacity)
            units_arr[0, ui, 4] = 0.0

    for step in episode.actions_log["steps"]:
        t_idx = int(step["step"]) + 1
        if t_idx >= t_steps:
            break
        for act in step["actions"]:
            ui = unit_index[act["unit_id"]]
            units_arr[t_idx, ui, 0] = float(act["to_cell"][0])
            units_arr[t_idx, ui, 1] = float(act["to_cell"][1])
            units_arr[t_idx, ui, 2] = UNIT_STATE_TO_ID.get(str(act["state"]), 0.0)
            units_arr[t_idx, ui, 3] = float(act.get("capacity_remaining", 0.0))
            units_arr[t_idx, ui, 4] = float(act.get("cooldown_remaining_s", 0.0)) / max(dt_s, 1e-6)

    units_arr = np.ascontiguousarray(units_arr, dtype=np.float32)
    r_hash = compute_run_hash(state_t, arrival_min)
    meta = {
        "seed": int(episode.metrics["provenance"]["seed"]),
        "config_hash": str(episode.metrics["provenance"]["config_hash"]),
        "run_hash": r_hash,
        "tag": "simulated",
    }
    arrays = {
        "state_t": state_t,
        "arrival_min": arrival_min,
        "units": units_arr,
    }
    validate_contract_trace(arrays, meta)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            state_t=state_t,
            arrival_min=arrival_min,
            units=units_arr,
            **{"meta.json": np.array(json.dumps(meta, sort_keys=True))},
        )
    return arrays, meta


def export_contract_arrival_fields(
    af: ArrivalFields,
    out_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Convert ArrivalFields (seconds) to exact §10 ArrivalFields.npz (minutes, f32)."""
    arrays = {
        "p20_min": np.ascontiguousarray(af.p20 / np.float32(60.0), dtype=np.float32),
        "p50_min": np.ascontiguousarray(af.p50 / np.float32(60.0), dtype=np.float32),
        "p80_min": np.ascontiguousarray(af.p80 / np.float32(60.0), dtype=np.float32),
        "burn_prob": np.ascontiguousarray(af.burn_prob, dtype=np.float32),
    }
    validate_contract_arrival_fields(arrays)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrays)
    return arrays


def export_contract_metrics(episode: EpisodeResult) -> dict[str, Any]:
    """Build exact §11 Metrics.json dict from an EpisodeResult."""
    m = episode.metrics["metrics"]
    cell_m = float(episode.metrics["grid"]["cell_size_m"])
    _, meta = export_contract_trace(episode)
    burned_ha = float(m["burned_area_m2"]) / 10000.0
    t_contain_min = (
        float(m["containment_time_s"]) / 60.0 if m["containment_time_s"] is not None else None
    )
    travel_km = (float(m["total_travel_cells"]) * cell_m) / 1000.0
    assets_lost = float(m["asset_value_lost"])
    water_units = float(m["cells_suppressed"])
    line_cells = int(m["line_cells_built"])
    # Composite objective J (matching tuning loss convention: 5*assets_lost + burned_cells)
    j_val = float(5.0 * assets_lost + float(m["burned_cells"]))

    payload = {
        "burned_ha": burned_ha,
        "t_contain_min": t_contain_min,
        "water_units": water_units,
        "line_cells": line_cells,
        "travel_km": travel_km,
        "assets_lost": assets_lost,
        "J": j_val,
        "run_hash": meta["run_hash"],
    }
    validate_contract_metrics(payload)
    return payload


def apply_observation_mask(
    fine_active_mask: np.ndarray,
    obs_mask: np.ndarray,
    *,
    t_min_acquired: float,
    latency_min: float,
    footprint_m: float,
    sensor: str = "stub_sensor",
    quality_value: float = 1.0,
) -> dict[str, Any]:
    """§9 Observation operator preserving rule: unobserved cell is NEVER a no-fire label."""
    if fine_active_mask.shape != obs_mask.shape:
        raise ValueError("fine_active_mask and obs_mask shapes must match")
    mask_u8 = np.ascontiguousarray(obs_mask.astype(bool).astype(np.uint8))
    values = np.full(fine_active_mask.shape, np.nan, dtype=np.float32)
    values[mask_u8 == 1] = fine_active_mask[mask_u8 == 1].astype(np.float32)
    quality = np.zeros(fine_active_mask.shape, dtype=np.float32)
    quality[mask_u8 == 1] = float(quality_value)
    return {
        "sensor": sensor,
        "t_min_acquired": float(t_min_acquired),
        "latency_min": float(latency_min),
        "footprint_m": float(footprint_m),
        "mask": mask_u8,
        "values": values,
        "quality": quality,
    }


def splitmix64_noise_stub(seed: int, cell_id: int, step: int, stream_id: int) -> int:
    """§12 counter-based splitmix64-style stub [ASSUMPTION] pending m2-physics/spec/rng.md."""
    mask = 0xFFFFFFFFFFFFFFFF
    z = (
        (int(seed) & mask)
        ^ ((int(cell_id) * 0x9E3779B97F4A7C15) & mask)
        ^ ((int(step) * 0xBF58476D1CE4E5B9) & mask)
        ^ ((int(stream_id) * 0x94D049BB133111EB) & mask)
    ) & mask
    z = (z + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return int((z ^ (z >> 31)) & mask)


# --- Exact Contract v0.1 Validators ---


def validate_contract_landscape(
    arrays: dict[str, np.ndarray],
    meta: dict[str, dict[str, Any]],
    expected_shape: tuple[int, int] | None = None,
) -> None:
    specs = {
        "elevation_m": np.float32,
        "slope_rad": np.float32,
        "aspect_rad": np.float32,
        "fuel_id": np.int16,
        "fuel_load_kgm2": np.float32,
        "canopy_cover": np.float32,
        "m_dead": np.float32,
        "road_mask": np.uint8,
        "water_mask": np.uint8,
        "valid_mask": np.uint8,
        "asset_value": np.float32,
        "trust": np.float32,
    }
    shape = expected_shape
    for k, dt in specs.items():
        if k not in arrays:
            raise ValueError(f"Landscape.npz missing key {k!r}")
        arr = arrays[k]
        if arr.dtype != dt:
            raise ValueError(f"Landscape[{k}] dtype {arr.dtype} != {dt}")
        if not arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"Landscape[{k}] must be C-contiguous")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise ValueError(f"Landscape[{k}] shape {arr.shape} != {shape}")
        if k not in meta or meta[k].get("tag") not in VALID_TAGS:
            raise ValueError(f"landscape_meta[{k}] missing valid tag")


def validate_contract_weather(weather: dict[str, np.ndarray]) -> None:
    specs = {
        "t_min": np.float64,
        "wind_speed_ms": np.float32,
        "wind_to_deg": np.float32,
        "temp_c": np.float32,
        "rh_pct": np.float32,
        "precip_mm": np.float32,
    }
    n = None
    for k, dt in specs.items():
        if k not in weather:
            raise ValueError(f"Weather.npz missing key {k!r}")
        arr = weather[k]
        if arr.dtype != dt:
            raise ValueError(f"Weather[{k}] dtype {arr.dtype} != {dt}")
        if arr.ndim != 1:
            raise ValueError(f"Weather[{k}] must be 1D")
        if n is None:
            n = arr.shape[0]
        elif arr.shape[0] != n:
            raise ValueError(f"Weather[{k}] length {arr.shape[0]} != {n}")


def validate_contract_scenario(scenario: dict[str, Any]) -> None:
    for k in ("id", "seed", "config", "ignitions", "landscape_path", "weather_path", "units"):
        if k not in scenario:
            raise ValueError(f"Scenario.json missing key {k!r}")
    for sub in ("grid", "fire", "spotting", "noise", "objective"):
        if sub not in scenario["config"]:
            raise ValueError(f"Scenario.config missing {sub!r}")
    for ign in scenario["ignitions"]:
        for k in ("row", "col", "t_min"):
            if k not in ign:
                raise ValueError(f"Scenario ignition missing {k!r}")


def validate_contract_actions(actions: list[dict[str, Any]]) -> None:
    for act in actions:
        for k in ("unit_id", "kind", "cells", "amount"):
            if k not in act:
                raise ValueError(f"Contract action missing {k!r}")
        if not isinstance(act["unit_id"], int):
            raise ValueError("unit_id must be int")
        if act["kind"] not in CONTRACT_ACTION_KINDS:
            raise ValueError(f"Invalid contract action kind {act['kind']!r}")
        if not isinstance(act["cells"], list):
            raise ValueError("cells must be a list of [r, c]")
        float(act["amount"])


def validate_contract_trace(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    st = arrays["state_t"]
    ar = arrays["arrival_min"]
    un = arrays["units"]
    if st.dtype != np.int8 or st.ndim != 3:
        raise ValueError("state_t must be 3D i8")
    if ar.dtype != np.float32 or ar.shape != st.shape[1:]:
        raise ValueError("arrival_min must be 2D f32 matching (rows, cols)")
    if un.dtype != np.float32 or un.ndim != 3 or un.shape[0] != st.shape[0] or un.shape[2] != 5:
        raise ValueError("units must be (T, U, 5) f32")
    for k in ("seed", "config_hash", "run_hash"):
        if k not in meta:
            raise ValueError(f"Trace meta.json missing {k!r}")
    expected_hash = compute_run_hash(st, ar)
    if meta["run_hash"] != expected_hash:
        raise ValueError(f"Trace run_hash mismatch: {meta['run_hash']} != {expected_hash}")


def validate_contract_arrival_fields(arrays: dict[str, np.ndarray]) -> None:
    req = ("p20_min", "p50_min", "p80_min", "burn_prob")
    shape = None
    for k in req:
        if k not in arrays:
            raise ValueError(f"ArrivalFields.npz missing required key {k!r}")
        arr = arrays[k]
        if arr.dtype != np.float32 or arr.ndim != 2 or not arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"ArrivalFields[{k}] must be 2D C-contiguous f32")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise ValueError(f"ArrivalFields[{k}] shape mismatch")
    if np.any(arrays["p20_min"] > arrays["p50_min"]) or np.any(arrays["p50_min"] > arrays["p80_min"]):
        raise ValueError("ArrivalFields quantile order violated: p20_min <= p50_min <= p80_min")
    bp = arrays["burn_prob"]
    if np.any(bp < 0.0) or np.any(bp > 1.0):
        raise ValueError("burn_prob must lie in [0, 1]")


def validate_contract_metrics(payload: dict[str, Any]) -> None:
    req = ("burned_ha", "t_contain_min", "water_units", "line_cells", "travel_km", "assets_lost", "J", "run_hash")
    for k in req:
        if k not in payload:
            raise ValueError(f"Metrics.json missing key {k!r}")
    if payload["t_contain_min"] is not None and not math.isfinite(float(payload["t_contain_min"])):
        raise ValueError("t_contain_min must be finite numeric or null")
    if not isinstance(payload["line_cells"], int):
        raise ValueError("line_cells must be int")
    if not isinstance(payload["run_hash"], str) or len(payload["run_hash"]) != 64:
        raise ValueError("run_hash must be 64-char sha256 hex digest")
