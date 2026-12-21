"""Feature 6: Versioned, deterministic scenario grammar with strict split isolation.

All outputs obey CONTRACT_v0.1 conventions:
- Row 0 = north; C-contiguous arrays
- grid (rows, cols, cell_m, dt_min) from config (never hardcoded)
- wind_to_deg = (wind_from_deg + 180) mod 360
- Provenance explicitly tagged 'simulated'
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy.ndimage import gaussian_filter

GRAMMAR_VERSION = "kairos-scenario-grammar-v1.0"
SplitName = Literal["train", "tune", "eval", "stress"]

# Strictly non-overlapping base seed namespaces across splits (prevents leakage).
SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 100_000,
    "tune": 200_000,
    "eval": 300_000,
    "stress": 400_000,
}

# Explicit parameter ranges per split.
SPLIT_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "train": {
        "wind_speed_ms": (1.5, 10.0),
        "m_dead": (0.06, 0.24),
        "fuel_load_kgm2": (0.6, 2.8),
        "slope_amp_m": (40.0, 220.0),
        "forecast_wind_bias_ms": (-1.5, 1.5),
        "obs_latency_min": (0.0, 20.0),
        "obs_quality": (0.6, 1.0),
        "n_units": (2.0, 5.0),
        "unit_speed_cells_per_step": (1.0, 2.5),
    },
    "tune": {
        "wind_speed_ms": (1.5, 10.0),
        "m_dead": (0.06, 0.24),
        "fuel_load_kgm2": (0.6, 2.8),
        "slope_amp_m": (40.0, 220.0),
        "forecast_wind_bias_ms": (-1.5, 1.5),
        "obs_latency_min": (0.0, 20.0),
        "obs_quality": (0.6, 1.0),
        "n_units": (2.0, 5.0),
        "unit_speed_cells_per_step": (1.0, 2.5),
    },
    "eval": {
        "wind_speed_ms": (2.0, 11.0),
        "m_dead": (0.05, 0.25),
        "fuel_load_kgm2": (0.6, 3.0),
        "slope_amp_m": (50.0, 240.0),
        "forecast_wind_bias_ms": (-2.0, 2.0),
        "obs_latency_min": (0.0, 25.0),
        "obs_quality": (0.5, 1.0),
        "n_units": (2.0, 5.0),
        "unit_speed_cells_per_step": (1.0, 2.5),
    },
    "stress": {
        "wind_speed_ms": (9.0, 18.0),
        "m_dead": (0.03, 0.10),
        "fuel_load_kgm2": (1.8, 3.8),
        "slope_amp_m": (160.0, 340.0),
        "forecast_wind_bias_ms": (-4.0, 4.0),
        "obs_latency_min": (15.0, 60.0),
        "obs_quality": (0.2, 0.65),
        "n_units": (1.0, 3.0),
        "unit_speed_cells_per_step": (0.7, 1.8),
    },
}


@dataclass(frozen=True)
class ScenarioParams:
    grammar_version: str
    split: SplitName
    event_id: str
    seed: int
    rows: int
    cols: int
    cell_m: float
    dt_min: float
    horizon_steps: int
    wind_speed_ms: float
    wind_from_deg: float
    wind_to_deg: float
    m_dead: float
    fuel_load_kgm2: float
    slope_amp_m: float
    ignition_rc: tuple[int, int]
    n_ignitions: int
    forecast_wind_bias_ms: float
    obs_latency_min: float
    obs_quality: float
    n_units: int
    unit_speed_cells_per_step: float
    tag: str = "simulated"

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _validate_split(split: str) -> SplitName:
    if split not in SPLIT_SEED_OFFSETS:
        raise ValueError(f"Unknown split '{split}'; expected one of {sorted(SPLIT_SEED_OFFSETS)}")
    return split  # type: ignore[return-value]


def sample_scenario_params(
    split: SplitName,
    index: int,
    *,
    rows: int = 16,
    cols: int = 16,
    cell_m: float = 100.0,
    dt_min: float = 10.0,
    horizon_steps: int = 12,
    base_seed: int = 0,
) -> ScenarioParams:
    """Deterministically sample scenario parameters in the split's isolated namespace."""
    sp = _validate_split(split)
    if index < 0 or index >= 99_999:
        raise ValueError(f"index must be in [0, 99998], got {index}")
    if rows < 4 or cols < 4:
        raise ValueError("rows and cols must be >= 4")
    seed = int(base_seed) + SPLIT_SEED_OFFSETS[sp] + int(index)
    rng = np.random.default_rng(seed)
    ranges = SPLIT_RANGES[sp]

    def u(name: str) -> float:
        lo, hi = ranges[name]
        return float(rng.uniform(lo, hi))

    w_from = float(rng.uniform(0.0, 360.0))
    w_to = (w_from + 180.0) % 360.0
    ign_r = int(rng.integers(1, rows - 1))
    ign_c = int(rng.integers(1, cols - 1))
    n_ign = int(rng.integers(2, 4)) if sp == "stress" else 1
    return ScenarioParams(
        grammar_version=GRAMMAR_VERSION,
        split=sp,
        event_id=f"{sp}_{index:04d}",
        seed=seed,
        rows=int(rows),
        cols=int(cols),
        cell_m=float(cell_m),
        dt_min=float(dt_min),
        horizon_steps=int(horizon_steps),
        wind_speed_ms=round(u("wind_speed_ms"), 4),
        wind_from_deg=round(w_from, 4),
        wind_to_deg=round(w_to, 4),
        m_dead=round(u("m_dead"), 4),
        fuel_load_kgm2=round(u("fuel_load_kgm2"), 4),
        slope_amp_m=round(u("slope_amp_m"), 4),
        ignition_rc=(ign_r, ign_c),
        n_ignitions=n_ign,
        forecast_wind_bias_ms=round(u("forecast_wind_bias_ms"), 4),
        obs_latency_min=round(u("obs_latency_min"), 4),
        obs_quality=round(u("obs_quality"), 4),
        n_units=int(round(u("n_units"))),
        unit_speed_cells_per_step=round(u("unit_speed_cells_per_step"), 4),
    )


def build_landscape_and_ros(params: ScenarioParams) -> dict[str, np.ndarray]:
    """Generate deterministic C-contiguous landscape arrays & true/nominal ROS fields."""
    rng = np.random.default_rng(params.seed)
    r, c = params.rows, params.cols
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, r), np.linspace(0.0, 1.0, c), indexing="ij")
    ang = float(rng.uniform(0.0, math.pi))
    rot = xx * math.cos(ang) + yy * math.sin(ang)
    elev = (
        250.0
        + params.slope_amp_m * np.exp(-((rot - 0.5) ** 2) / 0.08)
        + gaussian_filter(rng.normal(0.0, 10.0, size=(r, c)), sigma=max(0.8, min(r, c) * 0.08))
    ).astype(np.float32)

    gy, gx = np.gradient(elev, params.cell_m)
    slope_rad = np.arctan(np.hypot(gx, gy)).astype(np.float32)
    aspect_rad = np.mod(np.arctan2(-gx, gy), 2.0 * math.pi).astype(np.float32)

    fuel_patch = gaussian_filter(rng.normal(0.0, 1.0, size=(r, c)), sigma=max(1.0, min(r, c) * 0.1))
    fuel_patch = fuel_patch / max(float(fuel_patch.std()), 1e-6)
    fuel_load = np.clip(params.fuel_load_kgm2 + 0.45 * fuel_patch, 0.25, 4.5).astype(np.float32)
    m_dead = np.clip(params.m_dead + 0.02 * rng.normal(size=(r, c)), 0.03, 0.45).astype(np.float32)

    # Synthetic road and asset proxies (tagged simulated; NOT real operational records).
    road_mask = np.zeros((r, c), dtype=np.uint8)
    road_r = int(np.clip(round(r * rng.uniform(0.25, 0.75)), 0, r - 1))
    road_mask[road_r, :] = 1
    asset_value = np.zeros((r, c), dtype=np.float32)
    ar, ac = int(rng.integers(0, r)), int(rng.integers(0, c))
    asset_value[ar, ac] = 10.0
    barrier_mask = np.zeros((r, c), dtype=np.uint8)
    valid_mask = np.ones((r, c), dtype=np.uint8)

    return {
        "elevation_m": np.ascontiguousarray(elev),
        "slope_rad": np.ascontiguousarray(slope_rad),
        "aspect_rad": np.ascontiguousarray(aspect_rad),
        "fuel_load_kgm2": np.ascontiguousarray(fuel_load),
        "m_dead": np.ascontiguousarray(m_dead),
        "road_mask": np.ascontiguousarray(road_mask),
        "asset_value": np.ascontiguousarray(asset_value),
        "barrier_mask": np.ascontiguousarray(barrier_mask),
        "valid_mask": np.ascontiguousarray(valid_mask),
    }


def assert_splits_disjoint(*split_lists: list[ScenarioParams]) -> None:
    """Raise ValueError if any event_id or seed appears in more than one split group."""
    seen_ids: dict[str, int] = {}
    seen_seeds: dict[int, int] = {}
    for g_idx, items in enumerate(split_lists):
        for p in items:
            if p.event_id in seen_ids and seen_ids[p.event_id] != g_idx:
                raise ValueError(f"Event ID leakage: {p.event_id} appears in multiple split groups")
            if p.seed in seen_seeds and seen_seeds[p.seed] != g_idx:
                raise ValueError(f"Seed leakage: {p.seed} appears in multiple split groups")
            seen_ids[p.event_id] = g_idx
            seen_seeds[p.seed] = g_idx
