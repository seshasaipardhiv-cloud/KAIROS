"""S3: Contract-compliant Metrics.json computation and serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .contract import CellState, Trace, validate_against_schema
from .provenance import config_hash, make_provenance
from .units import Unit, UnitState


def compute_metrics(
    *,
    config: dict[str, Any],
    seed: int,
    policy_name: str,
    trace: Trace,
    units: list[Unit],
    runtime_ms: float,
    replan_count: int = 0,
    extra_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute contract-compliant Metrics dict from a finished episode."""
    h = int(config["grid"]["rows"])
    w = int(config["grid"]["cols"])
    cell_size_m = float(config["grid"]["cell_size_m"])
    dt_s = float(config["time"]["dt_s"])
    horizon = int(config["time"]["horizon_steps"])

    final_state = trace.state[-1]
    burned_mask = (final_state == CellState.BURNING) | (final_state == CellState.BURNED)
    burned_cells = int(np.sum(burned_mask))
    burned_area_m2 = float(burned_cells * cell_size_m * cell_size_m)
    burned_fraction = float(burned_cells / max(1, h * w))

    assets = config.get("assets", [])
    assets_exposed = len(assets)
    asset_value_total = float(sum(float(a["value"]) for a in assets))
    assets_burned = 0
    asset_value_lost = 0.0
    init_state = trace.state[0]
    for a in assets:
        r, c = int(a["cell"][0]), int(a["cell"][1])
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Asset {a.get('id', '?')} cell {[r, c]} out of bounds for {(h, w)}")
        bulldozed = (init_state[r, c] != CellState.BARRIER) and (final_state[r, c] == CellState.BARRIER)
        if burned_mask[r, c] or bulldozed:
            assets_burned += 1
            asset_value_lost += float(a["value"])
    asset_value_saved = max(0.0, asset_value_total - asset_value_lost)

    # First step with zero actively burning cells after fire has started (handles delayed ignitions)
    containment_time_s: float | None = None
    saw_burning = bool(np.any(trace.state[0] == CellState.BURNING))
    for t in range(1, trace.state.shape[0]):
        has_burning = bool(np.any(trace.state[t] == CellState.BURNING))
        if has_burning:
            saw_burning = True
        elif saw_burning:
            containment_time_s = float(trace.time_s[t])
            break

    peak_i = float(np.max(trace.intensity_kw_m))
    if not np.isfinite(peak_i):
        raise ValueError("Non-finite peak_intensity_kw_m detected in Trace")

    notes = [
        "[ASSUMPTION] Simulated metrics on StubEngine; measured runtime_ms is environment-dependent."
    ]
    if extra_notes:
        notes.extend(extra_notes)

    payload: dict[str, Any] = {
        "provenance": make_provenance(
            data_tag="simulated",
            source=f"witness_m3.policy:{policy_name}",
            generator="m3-decision/witness_m3/metrics.py",
            seed=seed,
            cfg_hash=config_hash(config),
            notes=notes,
        ),
        "policy_name": policy_name,
        "grid": {
            "rows": h,
            "cols": w,
            "cell_size_m": cell_size_m,
            "dt_s": dt_s,
            "horizon_steps": horizon,
        },
        "metrics": {
            "burned_cells": burned_cells,
            "burned_area_m2": burned_area_m2,
            "burned_fraction": burned_fraction,
            "assets_exposed": assets_exposed,
            "assets_burned": assets_burned,
            "asset_value_total": asset_value_total,
            "asset_value_lost": asset_value_lost,
            "asset_value_saved": asset_value_saved,
            "line_cells_built": int(sum(u.line_cells_built for u in units)),
            "cells_suppressed": int(sum(u.cells_suppressed for u in units)),
            "observe_actions": int(sum(u.observe_count for u in units)),
            "withdraw_actions": int(sum(u.withdraw_count for u in units)),
            "units_lost": int(sum(1 for u in units if u.state == UnitState.LOST)),
            "replan_count": int(replan_count),
            "containment_time_s": containment_time_s,
            "total_travel_cells": int(sum(u.travel_cells for u in units)),
            "peak_intensity_kw_m": peak_i,
            "runtime_ms": float(round(max(0.0, runtime_ms), 3)),
        },
    }
    validate_against_schema(payload, "metrics.schema.json")
    return payload


def write_metrics_json(payload: dict[str, Any], path: str | Path) -> Path:
    validate_against_schema(payload, "metrics.schema.json")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
