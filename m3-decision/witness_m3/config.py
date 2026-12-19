"""Configuration loading and validation (no hardcoded grid sizes or dt)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .contract import validate_against_schema

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_scenario(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    validate_scenario(cfg)
    return cfg


def validate_scenario(cfg: dict[str, Any]) -> None:
    import math

    validate_against_schema(cfg, "config.schema.json")
    h = int(cfg["grid"]["rows"])
    w = int(cfg["grid"]["cols"])
    for label, coords in (
        ("ignitions", cfg["ignitions"]),
        ("barriers", cfg.get("barriers", [])),
        ("depots", cfg.get("depots", [])),
        ("roads", cfg.get("roads", [])),
    ):
        for r, c in coords:
            if not (0 <= r < h and 0 <= c < w):
                raise ValueError(f"{label} cell {[r, c]} out of bounds for grid {(h, w)}")
    seen_assets: set[str] = set()
    for asset in cfg["assets"]:
        aid = str(asset["id"])
        if aid in seen_assets:
            raise ValueError(f"Duplicate asset id: {aid!r}")
        seen_assets.add(aid)
        r, c = asset["cell"]
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Asset {aid} cell {[r, c]} out of bounds for grid {(h, w)}")
        val = float(asset["value"])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Asset {aid} value must be finite >= 0, got {val}")
    seen_units: set[str] = set()
    for unit in cfg["units"]:
        uid = str(unit["id"])
        if uid in seen_units:
            raise ValueError(f"Duplicate unit id: {uid!r}")
        seen_units.add(uid)
        r, c = unit["cell"]
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Unit {uid} cell {[r, c]} out of bounds for grid {(h, w)}")
    for idx, patch in enumerate(cfg.get("slope_patches", [])):
        for k in ("r0", "c0", "r1", "c1", "slope_deg"):
            if k not in patch:
                raise ValueError(f"slope_patches[{idx}] missing key {k!r}")
        r0, c0, r1, c1 = int(patch["r0"]), int(patch["c0"]), int(patch["r1"]), int(patch["c1"])
        if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
            raise ValueError(f"slope_patches[{idx}] bounds {(r0, c0, r1, c1)} invalid for grid {(h, w)}")
        sd = float(patch["slope_deg"])
        if not math.isfinite(sd) or sd < 0.0 or sd > 90.0:
            raise ValueError(f"slope_patches[{idx}].slope_deg must be finite in [0, 90], got {sd}")
    for idx, ev in enumerate(cfg.get("wind_events", [])):
        for k in ("step", "wind_speed_mps", "wind_dir_deg"):
            if k not in ev:
                raise ValueError(f"wind_events[{idx}] missing key {k!r}")
        step = int(ev["step"])
        if step < 0:
            raise ValueError(f"wind_events[{idx}].step must be >= 0, got {step}")
        ws = float(ev["wind_speed_mps"])
        wd = float(ev["wind_dir_deg"])
        if not math.isfinite(ws) or ws < 0.0:
            raise ValueError(f"wind_events[{idx}].wind_speed_mps must be finite >= 0, got {ws}")
        if not math.isfinite(wd) or not (0.0 <= wd < 360.0):
            raise ValueError(f"wind_events[{idx}].wind_dir_deg must be finite in [0, 360), got {wd}")


def build_slope_raster(cfg: dict[str, Any]) -> np.ndarray:
    """Build (H, W) slope_deg raster from scenario config patches (max on overlap)."""
    h = int(cfg["grid"]["rows"])
    w = int(cfg["grid"]["cols"])
    slope = np.zeros((h, w), dtype=np.float32)
    for patch in cfg.get("slope_patches", []):
        r0 = max(0, int(patch["r0"]))
        c0 = max(0, int(patch["c0"]))
        r1 = min(h, int(patch["r1"]))
        c1 = min(w, int(patch["c1"]))
        if r0 < r1 and c0 < c1:
            slope[r0:r1, c0:c1] = np.maximum(slope[r0:r1, c0:c1], np.float32(patch["slope_deg"]))
    return slope


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(cfg)
