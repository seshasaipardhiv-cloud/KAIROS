"""Configuration dataclasses and YAML loader.

Grid dimensions and timestep (rows, cols, cell_m, dt_min) always come from config
and are never hardcoded inside pipeline logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PACKAGE_ROOT / "configs"


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_fin(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


@dataclass(frozen=True)
class GridConfig:
    rows: int
    cols: int
    cell_m: float
    dt_min: float
    crs: str = "EPSG:32610"
    origin_x: float = 0.0
    origin_y: float = 0.0

    def __post_init__(self) -> None:
        if not _is_int(self.rows) or not _is_int(self.cols) or self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"Grid rows/cols must be positive ints, got ({self.rows!r}, {self.cols!r})")
        if not _is_fin(self.cell_m) or float(self.cell_m) <= 0.0:
            raise ValueError(f"cell_m must be finite positive, got {self.cell_m!r}")
        if not _is_fin(self.dt_min) or float(self.dt_min) <= 0.0:
            raise ValueError(f"dt_min must be finite positive, got {self.dt_min!r}")
        if not _is_fin(self.origin_x) or not _is_fin(self.origin_y):
            raise ValueError(f"origin_x/origin_y must be finite, got ({self.origin_x!r}, {self.origin_y!r})")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) where row 0 is north (origin_y is ymax)."""
        xmin = self.origin_x
        ymax = self.origin_y
        xmax = xmin + self.cols * self.cell_m
        ymin = ymax - self.rows * self.cell_m
        return (xmin, ymin, xmax, ymax)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": int(self.rows),
            "cols": int(self.cols),
            "cell_m": float(self.cell_m),
            "dt_min": float(self.dt_min),
            "crs": str(self.crs),
            "origin_x": float(self.origin_x),
            "origin_y": float(self.origin_y),
        }


@dataclass(frozen=True)
class WeatherGenConfig:
    duration_steps: int = 96
    base_temp_c: float = 24.0
    diurnal_temp_amp_c: float = 8.0
    base_rh_pct: float = 38.0
    diurnal_rh_amp_pct: float = 16.0
    base_wind_ms: float = 5.5
    wind_shift_step: int = 40
    wind_from_deg_before: float = 225.0
    wind_from_deg_after: float = 315.0

    def __post_init__(self) -> None:
        if not _is_int(self.duration_steps) or self.duration_steps <= 0:
            raise ValueError(f"duration_steps must be positive int, got {self.duration_steps!r}")
        if not _is_int(self.wind_shift_step) or self.wind_shift_step < 0:
            raise ValueError(f"wind_shift_step must be non-negative int, got {self.wind_shift_step!r}")
        if not _is_fin(self.base_rh_pct) or not (0.0 <= float(self.base_rh_pct) <= 100.0):
            raise ValueError(f"base_rh_pct must be in [0, 100], got {self.base_rh_pct!r}")
        if not _is_fin(self.base_wind_ms) or float(self.base_wind_ms) < 0.0:
            raise ValueError(f"base_wind_ms must be finite >= 0, got {self.base_wind_ms!r}")


@dataclass(frozen=True)
class SpatialCVConfig:
    block_rows: int = 16
    block_cols: int = 16

    def __post_init__(self) -> None:
        if not _is_int(self.block_rows) or not _is_int(self.block_cols) or self.block_rows <= 0 or self.block_cols <= 0:
            raise ValueError("Spatial CV block dimensions must be positive ints")


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    scenario_id: str
    grid: GridConfig
    weather: WeatherGenConfig = field(default_factory=WeatherGenConfig)
    ignitions: tuple[dict[str, Any], ...] = ()
    units: tuple[dict[str, Any], ...] = ()
    spatial_cv: SpatialCVConfig = field(default_factory=SpatialCVConfig)

    def __post_init__(self) -> None:
        if not _is_int(self.seed) or self.seed < 0 or self.seed >= (1 << 64):
            raise ValueError(f"seed must be uint64 int, got {self.seed!r}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    raw = load_yaml(path)
    if "grid" not in raw:
        raise ValueError(f"Config {path} missing required 'grid' section")
    grid_raw = raw["grid"]
    grid = GridConfig(
        rows=int(grid_raw["rows"]),
        cols=int(grid_raw["cols"]),
        cell_m=float(grid_raw["cell_m"]),
        dt_min=float(grid_raw["dt_min"]),
        crs=str(grid_raw.get("crs", "EPSG:32610")),
        origin_x=float(grid_raw.get("origin_x", 0.0)),
        origin_y=float(grid_raw.get("origin_y", 0.0)),
    )
    w_raw = raw.get("weather", {})
    weather = WeatherGenConfig(
        duration_steps=int(w_raw.get("duration_steps", 96)),
        base_temp_c=float(w_raw.get("base_temp_c", 24.0)),
        diurnal_temp_amp_c=float(w_raw.get("diurnal_temp_amp_c", 8.0)),
        base_rh_pct=float(w_raw.get("base_rh_pct", 38.0)),
        diurnal_rh_amp_pct=float(w_raw.get("diurnal_rh_amp_pct", 16.0)),
        base_wind_ms=float(w_raw.get("base_wind_ms", 5.5)),
        wind_shift_step=int(w_raw.get("wind_shift_step", 40)),
        wind_from_deg_before=float(w_raw.get("wind_from_deg_before", 225.0)),
        wind_from_deg_after=float(w_raw.get("wind_from_deg_after", 315.0)),
    )
    cv_raw = raw.get("spatial_cv", {})
    spatial_cv = SpatialCVConfig(
        block_rows=int(cv_raw.get("block_rows", 16)),
        block_cols=int(cv_raw.get("block_cols", 16)),
    )
    ignitions = tuple(dict(item) for item in raw.get("ignitions", []))
    units = tuple(dict(item) for item in raw.get("units", []))
    return PipelineConfig(
        seed=int(raw.get("seed", 0)),
        scenario_id=str(raw.get("scenario_id", "witness_scenario")),
        grid=grid,
        weather=weather,
        ignitions=ignitions,
        units=units,
        spatial_cv=spatial_cv,
    )


def load_fuel_table(path: str | Path | None = None) -> dict[int, dict[str, Any]]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_DIR / "fuels.yaml"
    raw = load_yaml(cfg_path)
    classes = raw.get("fuel_classes", {})
    return {int(k): dict(v) for k, v in classes.items()}
