"""Auto-generated WITNESS Contract v0.1 types (Python)."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

ProvenanceTag = Literal['observed', 'derived', 'forecast', 'simulated']
ActionKind = Literal['move', 'build_line', 'drop', 'direct_attack', 'observe', 'hold']
SIM_STATE_LABELS = {0: 'unburned', 1: 'burning', 2: 'burned', 3: 'contained', 4: 'non-burnable'}


@dataclass(frozen=True)
class GridConfig:
    rows: int
    cols: int
    cell_m: float
    dt_min: float


@dataclass(frozen=True)
class LayerMeta:
    source: str
    native_res_m: float
    timestamp: str
    quality: str
    tag: ProvenanceTag


@dataclass(frozen=True)
class Landscape:
    """Arrays shape (rows, cols), C-contiguous."""
    # ['elevation_m', 'slope_rad', 'aspect_rad', 'fuel_id', 'fuel_load_kgm2', 'canopy_cover', 'm_dead', 'road_mask', 'water_mask', 'valid_mask', 'asset_value', 'trust']
    elevation_m: object
    slope_rad: object
    aspect_rad: object
    fuel_id: object
    fuel_load_kgm2: object
    canopy_cover: object
    m_dead: object
    road_mask: object
    water_mask: object
    valid_mask: object
    asset_value: object
    trust: object


@dataclass(frozen=True)
class Weather:
    """Arrays shape (T,), one entry per dt_min."""
    # ['t_min', 'wind_speed_ms', 'wind_to_deg', 'temp_c', 'rh_pct', 'precip_mm']
    t_min: object
    wind_speed_ms: object
    wind_to_deg: object
    temp_c: object
    rh_pct: object
    precip_mm: object


@dataclass(frozen=True)
class SimState:
    # ['state', 'arrival_min', 'burnout_min', 'suppression', 'ros_mult', 'moist_boost', 'fuel_remaining']
    state: object
    arrival_min: object
    burnout_min: object
    suppression: object
    ros_mult: object
    moist_boost: object
    fuel_remaining: object


@dataclass(frozen=True)
class Action:
    unit_id: int
    kind: ActionKind
    cells: list[tuple[int, int]]
    amount: float


@dataclass(frozen=True)
class TraceMeta:
    seed: int
    config_hash: str
    run_hash: str


@dataclass(frozen=True)
class Observation:
    sensor: str
    t_min_acquired: float
    latency_min: float
    footprint_m: float
    mask: list[list[int]]
    values: list[list[Optional[float]]]
    quality: list[list[float]]


@dataclass(frozen=True)
class ArrivalFields:
    p20_min: object
    p50_min: object
    p80_min: object
    burn_prob: object
    path_betweenness: Optional[object] = None


@dataclass(frozen=True)
class Metrics:
    burned_ha: float
    t_contain_min: Optional[float]
    water_units: float
    line_cells: int
    travel_km: float
    assets_lost: float
    J: float
    run_hash: str
