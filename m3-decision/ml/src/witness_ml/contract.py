"""CONTRACT_v0.1.md validators for scenarios, actions, ArrivalFields, and metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_KINDS = ("move", "build_line", "drop", "direct_attack", "observe", "hold")
SCENARIO_SECTIONS = ("grid", "fire", "spotting", "noise", "objective")
REQUIRED_METRICS_KEYS = (
    "burned_ha",
    "t_contain_min",
    "water_units",
    "line_cells",
    "travel_km",
    "assets_lost",
    "J",
    "run_hash",
)


def validate_scenario(scenario: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in ("id", "seed", "config", "ignitions", "landscape_path", "weather_path", "units"):
        if k not in scenario:
            errs.append(f"Scenario missing '{k}'")
    seed = scenario.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed >= (1 << 64):
        errs.append(f"Scenario.seed must be uint64, got {seed!r}")
    cfg = scenario.get("config")
    if not isinstance(cfg, dict):
        errs.append("Scenario.config must be dict")
        return errs
    for sec in SCENARIO_SECTIONS:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            errs.append(f"Scenario.config.{sec} must be dict")
    g = cfg.get("grid", {})
    rows = int(g.get("rows", 0))
    cols = int(g.get("cols", 0))
    if rows <= 0 or cols <= 0:
        errs.append("Scenario.config.grid rows/cols must be positive")
    if float(g.get("cell_m", 0.0)) <= 0.0 or float(g.get("dt_min", 0.0)) <= 0.0:
        errs.append("Scenario.config.grid cell_m/dt_min must be positive")
    ignitions = scenario.get("ignitions", [])
    if not isinstance(ignitions, list) or not ignitions:
        errs.append("Scenario.ignitions must be non-empty list")
    else:
        for i, ig in enumerate(ignitions):
            if not isinstance(ig, dict) or not {"row", "col", "t_min"}.issubset(ig):
                errs.append(f"Scenario.ignitions[{i}] missing row/col/t_min")
                continue
            r, c = int(ig["row"]), int(ig["col"])
            if rows > 0 and cols > 0 and not (0 <= r < rows and 0 <= c < cols):
                errs.append(f"Scenario.ignitions[{i}] ({r},{c}) out of grid ({rows},{cols})")
            if float(ig["t_min"]) < 0.0:
                errs.append(f"Scenario.ignitions[{i}] t_min must be >= 0")
    units = scenario.get("units", [])
    if not isinstance(units, list) or not units:
        errs.append("Scenario.units must be non-empty list")
    else:
        for i, u in enumerate(units):
            if not isinstance(u, dict) or not {"type", "count", "start_rc"}.issubset(u):
                errs.append(f"Scenario.units[{i}] missing type/count/start_rc")
                continue
            sr, sc = int(u["start_rc"][0]), int(u["start_rc"][1])
            if rows > 0 and cols > 0 and not (0 <= sr < rows and 0 <= sc < cols):
                errs.append(f"Scenario.units[{i}] start_rc ({sr},{sc}) out of grid ({rows},{cols})")
            if int(u["count"]) <= 0:
                errs.append(f"Scenario.units[{i}] count must be positive")
    return errs


def validate_actions(actions: list[dict[str, Any]], rows: int, cols: int) -> list[str]:
    errs: list[str] = []
    for i, act in enumerate(actions):
        if not isinstance(act, dict):
            errs.append(f"actions[{i}] must be dict")
            continue
        for k in ("unit_id", "kind", "cells", "amount"):
            if k not in act:
                errs.append(f"actions[{i}] missing '{k}'")
        if act.get("kind") not in ACTION_KINDS:
            errs.append(f"actions[{i}].kind '{act.get('kind')}' not in {ACTION_KINDS}")
        for rc in act.get("cells", []):
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r < rows and 0 <= c < cols):
                errs.append(f"actions[{i}] cell ({r},{c}) out of bounds ({rows},{cols})")
        amt = float(act.get("amount", 0.0))
        if not np.isfinite(amt) or amt < 0.0:
            errs.append(f"actions[{i}].amount must be finite and >= 0, got {amt}")
    return errs


def validate_arrival_fields(arrs: dict[str, np.ndarray], shape: tuple[int, int]) -> list[str]:
    errs: list[str] = []
    for k in ("p20_min", "p50_min", "p80_min", "burn_prob"):
        if k not in arrs:
            errs.append(f"ArrivalFields missing '{k}'")
            continue
        a = arrs[k]
        if a.shape != shape or str(a.dtype) != "float32" or not a.flags["C_CONTIGUOUS"]:
            errs.append(f"ArrivalFields.{k} invalid shape/dtype/contiguity: {a.shape}, {a.dtype}")
    if "burn_prob" in arrs:
        bp = arrs["burn_prob"]
        if np.any(~np.isfinite(bp)) or float(bp.min()) < -1e-6 or float(bp.max()) > 1.0 + 1e-6:
            errs.append("ArrivalFields.burn_prob must be finite in [0, 1]")
    return errs


def validate_metrics(metrics: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in REQUIRED_METRICS_KEYS:
        if k not in metrics:
            errs.append(f"Metrics missing '{k}'")
    tc = metrics.get("t_contain_min")
    if tc is not None and not isinstance(tc, (int, float)):
        errs.append("Metrics.t_contain_min must be numeric or null")
    if not isinstance(metrics.get("run_hash"), str) or not metrics.get("run_hash"):
        errs.append("Metrics.run_hash must be non-empty string")
    return errs
