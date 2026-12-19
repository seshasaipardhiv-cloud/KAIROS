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
    for asset in cfg["assets"]:
        r, c = asset["cell"]
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Asset {asset['id']} cell {[r, c]} out of bounds for grid {(h, w)}")
    for unit in cfg["units"]:
        r, c = unit["cell"]
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Unit {unit['id']} cell {[r, c]} out of bounds for grid {(h, w)}")


def build_slope_raster(cfg: dict[str, Any]) -> np.ndarray:
    """Build (H, W) slope_deg raster from scenario config patches."""
    h = int(cfg["grid"]["rows"])
    w = int(cfg["grid"]["cols"])
    slope = np.zeros((h, w), dtype=np.float32)
    for patch in cfg.get("slope_patches", []):
        r0 = max(0, int(patch["r0"]))
        c0 = max(0, int(patch["c0"]))
        r1 = min(h, int(patch["r1"]))
        c1 = min(w, int(patch["c1"]))
        slope[r0:r1, c0:c1] = float(patch["slope_deg"])
    return slope


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(cfg)
