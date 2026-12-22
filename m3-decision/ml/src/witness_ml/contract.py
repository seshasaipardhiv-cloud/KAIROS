"""CONTRACT_v0.1.md validators for scenarios, actions, ArrivalFields, and metrics."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

ACTION_KINDS = ("move", "build_line", "drop", "direct_attack", "observe", "hold")
SCENARIO_SECTIONS = ("grid", "fire", "spotting", "noise", "objective")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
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
    for sk in ("id", "landscape_path", "weather_path"):
        if sk in scenario and (not isinstance(scenario[sk], str) or not scenario[sk].strip()):
            errs.append(f"Scenario.{sk} must be a non-empty string")
    seed = scenario.get("seed")
    if not _is_strict_int(seed) or seed < 0 or seed >= (1 << 64):
        errs.append(f"Scenario.seed must be uint64, got {seed!r}")
    cfg = scenario.get("config")
    if not isinstance(cfg, dict):
        errs.append("Scenario.config must be dict")
        return errs
    for sec in SCENARIO_SECTIONS:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            errs.append(f"Scenario.config.{sec} must be dict")
    g = cfg.get("grid", {})
    rows_raw, cols_raw = g.get("rows"), g.get("cols")
    cell_raw, dt_raw = g.get("cell_m"), g.get("dt_min")
    rows = rows_raw if _is_strict_int(rows_raw) else 0
    cols = cols_raw if _is_strict_int(cols_raw) else 0
    if rows <= 0 or cols <= 0:
        errs.append(f"Scenario.config.grid rows/cols must be positive ints, got ({rows_raw!r}, {cols_raw!r})")
    if not _is_strict_number(cell_raw) or not np.isfinite(float(cell_raw)) or float(cell_raw) <= 0.0:
        errs.append(f"Scenario.config.grid.cell_m must be finite positive number, got {cell_raw!r}")
    if not _is_strict_number(dt_raw) or not np.isfinite(float(dt_raw)) or float(dt_raw) <= 0.0:
        errs.append(f"Scenario.config.grid.dt_min must be finite positive number, got {dt_raw!r}")
    ignitions = scenario.get("ignitions", [])
    if not isinstance(ignitions, list) or not ignitions:
        errs.append("Scenario.ignitions must be non-empty list")
    else:
        seen_igs: set[tuple[int, int, float]] = set()
        for i, ig in enumerate(ignitions):
            if not isinstance(ig, dict) or not {"row", "col", "t_min"}.issubset(ig):
                errs.append(f"Scenario.ignitions[{i}] missing row/col/t_min")
                continue
            r, c, tm = ig["row"], ig["col"], ig["t_min"]
            if not _is_strict_int(r) or not _is_strict_int(c):
                errs.append(f"Scenario.ignitions[{i}] row/col must be ints, got ({r!r}, {c!r})")
                continue
            if rows > 0 and cols > 0 and not (0 <= r < rows and 0 <= c < cols):
                errs.append(f"Scenario.ignitions[{i}] ({r},{c}) out of grid ({rows},{cols})")
            if not _is_strict_number(tm) or not np.isfinite(float(tm)) or float(tm) < 0.0:
                errs.append(f"Scenario.ignitions[{i}] t_min must be finite >= 0, got {tm!r}")
                continue
            sig = (r, c, round(float(tm), 6))
            if sig in seen_igs:
                errs.append(f"Scenario.ignitions[{i}] duplicates earlier ignition {sig}")
            seen_igs.add(sig)
    units = scenario.get("units", [])
    if not isinstance(units, list) or not units:
        errs.append("Scenario.units must be non-empty list")
    else:
        for i, u in enumerate(units):
            if not isinstance(u, dict) or not {"type", "count", "start_rc"}.issubset(u):
                errs.append(f"Scenario.units[{i}] missing type/count/start_rc")
                continue
            if not isinstance(u["type"], str) or not u["type"].strip():
                errs.append(f"Scenario.units[{i}].type must be non-empty string")
            cnt = u["count"]
            if not _is_strict_int(cnt) or cnt <= 0:
                errs.append(f"Scenario.units[{i}] count must be positive int, got {cnt!r}")
            src = u["start_rc"]
            if not isinstance(src, (list, tuple)) or len(src) != 2 or not _is_strict_int(src[0]) or not _is_strict_int(src[1]):
                errs.append(f"Scenario.units[{i}].start_rc must be [row, col] ints, got {src!r}")
                continue
            if rows > 0 and cols > 0 and not (0 <= src[0] < rows and 0 <= src[1] < cols):
                errs.append(f"Scenario.units[{i}] start_rc ({src[0]},{src[1]}) out of grid ({rows},{cols})")
    return errs


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_actions(actions: list[dict[str, Any]], rows: int, cols: int) -> list[str]:
    errs: list[str] = []
    for i, act in enumerate(actions):
        if not isinstance(act, dict):
            errs.append(f"actions[{i}] must be dict")
            continue
        for k in ("unit_id", "kind", "cells", "amount"):
            if k not in act:
                errs.append(f"actions[{i}] missing '{k}'")
        uid = act.get("unit_id")
        if "unit_id" in act and (not _is_strict_int(uid) or uid < 0):
            errs.append(f"actions[{i}].unit_id must be non-negative int, got {uid!r}")
        kind = act.get("kind")
        if kind not in ACTION_KINDS:
            errs.append(f"actions[{i}].kind '{kind}' not in {ACTION_KINDS}")
        cells = act.get("cells")
        if "cells" in act and not isinstance(cells, (list, tuple)):
            errs.append(f"actions[{i}].cells must be list/tuple")
            cells = []
        elif cells is None:
            cells = []
        if kind in ("move", "build_line", "drop", "direct_attack") and len(cells) == 0:
            errs.append(f"actions[{i}].cells must be non-empty for kind '{kind}'")
        for ci, rc in enumerate(cells):
            if not isinstance(rc, (list, tuple)) or len(rc) != 2:
                errs.append(f"actions[{i}].cells[{ci}] must be [row, col] pair, got {rc!r}")
                continue
            r, c = rc[0], rc[1]
            if not _is_strict_int(r) or not _is_strict_int(c):
                errs.append(f"actions[{i}].cells[{ci}] coordinates must be ints, got {rc!r}")
                continue
            if not (0 <= r < rows and 0 <= c < cols):
                errs.append(f"actions[{i}] cell ({r},{c}) out of bounds ({rows},{cols})")
        amt = act.get("amount")
        if "amount" in act:
            if not _is_strict_number(amt):
                errs.append(f"actions[{i}].amount must be finite number, got {amt!r}")
            else:
                amt_f = float(amt)
                if not np.isfinite(amt_f) or amt_f < 0.0:
                    errs.append(f"actions[{i}].amount must be finite and >= 0, got {amt_f}")
                elif kind in ("drop", "direct_attack") and amt_f <= 0.0:
                    errs.append(f"actions[{i}].amount must be > 0 for kind '{kind}', got {amt_f}")
                elif kind in ("hold", "observe", "move", "build_line") and amt_f != 0.0:
                    errs.append(f"actions[{i}].amount must be 0.0 for kind '{kind}', got {amt_f}")
    return errs


def validate_arrival_fields(arrs: dict[str, np.ndarray], shape: tuple[int, int]) -> list[str]:
    errs: list[str] = []
    allowed = {"p20_min", "p50_min", "p80_min", "burn_prob", "path_betweenness"}
    extra = sorted(set(arrs) - allowed)
    if extra:
        errs.append(f"ArrivalFields has unexpected keys: {extra}")
    for k in ("p20_min", "p50_min", "p80_min", "burn_prob"):
        if k not in arrs:
            errs.append(f"ArrivalFields missing '{k}'")
            continue
        a = arrs[k]
        if a.shape != shape or str(a.dtype) != "float32" or not a.flags["C_CONTIGUOUS"]:
            errs.append(f"ArrivalFields.{k} invalid shape/dtype/contiguity: {a.shape}, {a.dtype}")
            continue
        if k != "burn_prob":
            if np.any(np.isnan(a)) or np.any(np.isneginf(a)) or np.any(a < -1e-6):
                errs.append(f"ArrivalFields.{k} must have no NaN/-inf/negative values")
    if all(k in arrs for k in ("p20_min", "p50_min", "p80_min")):
        p20, p50, p80 = arrs["p20_min"], arrs["p50_min"], arrs["p80_min"]
        if p20.shape == shape and p50.shape == shape and p80.shape == shape:
            if np.any(p20 > p50 + 1e-5) or np.any(p50 > p80 + 1e-5):
                errs.append("ArrivalFields quantiles must satisfy p20_min <= p50_min <= p80_min")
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
    for k in ("burned_ha", "water_units", "travel_km", "assets_lost"):
        if k in metrics:
            v = metrics[k]
            if not _is_strict_number(v) or not np.isfinite(float(v)) or float(v) < 0.0:
                errs.append(f"Metrics.{k} must be finite and >= 0, got {v!r}")
    if "J" in metrics:
        jv = metrics["J"]
        if not _is_strict_number(jv) or not np.isfinite(float(jv)):
            errs.append(f"Metrics.J must be finite number, got {jv!r}")
    if "line_cells" in metrics:
        lc = metrics["line_cells"]
        if not _is_strict_int(lc) or lc < 0:
            errs.append(f"Metrics.line_cells must be non-negative int, got {lc!r}")
    tc = metrics.get("t_contain_min")
    if tc is not None and (not _is_strict_number(tc) or not np.isfinite(float(tc)) or float(tc) < 0.0):
        errs.append(f"Metrics.t_contain_min must be finite >= 0 or null, got {tc!r}")
    rh = metrics.get("run_hash")
    if not isinstance(rh, str) or not _HEX64_RE.match(rh):
        errs.append(f"Metrics.run_hash must be 64-char lowercase hex SHA-256, got {rh!r}")
    return errs
