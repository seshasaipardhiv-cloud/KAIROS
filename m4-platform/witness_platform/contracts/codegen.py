"""Generate contract type definitions for Python, Rust, Julia, and TypeScript."""

from __future__ import annotations

from pathlib import Path

from .spec import (
    ACTION_KINDS,
    ARRIVAL_OPTIONAL_FIELDS,
    ARRIVAL_REQUIRED_FIELDS,
    CONTRACT_VERSION,
    LANDSCAPE_FIELDS,
    METRICS_FIELDS,
    PROVENANCE_TAGS,
    SIM_STATE_ENUM,
    SIM_STATE_FIELDS,
    WEATHER_FIELDS,
)


def _py_code() -> str:
    return f'''"""Auto-generated WITNESS Contract v{CONTRACT_VERSION} types (Python)."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

ProvenanceTag = Literal{list(PROVENANCE_TAGS)!r}
ActionKind = Literal{list(ACTION_KINDS)!r}
SIM_STATE_LABELS = {SIM_STATE_ENUM!r}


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
    # {list(LANDSCAPE_FIELDS.keys())}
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
    # {list(WEATHER_FIELDS.keys())}
    t_min: object
    wind_speed_ms: object
    wind_to_deg: object
    temp_c: object
    rh_pct: object
    precip_mm: object


@dataclass(frozen=True)
class SimState:
    # {list(SIM_STATE_FIELDS.keys())}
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
'''


def _rs_code() -> str:
    return f'''// Auto-generated WITNESS Contract v{CONTRACT_VERSION} types (Rust).
#![allow(dead_code)]

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProvenanceTag {{
    Observed,
    Derived,
    Forecast,
    Simulated,
}}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimStateCode {{
    Unburned = 0,
    Burning = 1,
    Burned = 2,
    Contained = 3,
    NonBurnable = 4,
}}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActionKind {{
    Move,
    BuildLine,
    Drop,
    DirectAttack,
    Observe,
    Hold,
}}

#[derive(Clone, Debug)]
pub struct GridConfig {{
    pub rows: usize,
    pub cols: usize,
    pub cell_m: f64,
    pub dt_min: f64,
}}

#[derive(Clone, Debug)]
pub struct LayerMeta {{
    pub source: String,
    pub native_res_m: f64,
    pub timestamp: String,
    pub quality: String,
    pub tag: ProvenanceTag,
}}

#[derive(Clone, Debug)]
pub struct Landscape {{
    pub elevation_m: Vec<f32>,
    pub slope_rad: Vec<f32>,
    pub aspect_rad: Vec<f32>,
    pub fuel_id: Vec<i16>,
    pub fuel_load_kgm2: Vec<f32>,
    pub canopy_cover: Vec<f32>,
    pub m_dead: Vec<f32>,
    pub road_mask: Vec<u8>,
    pub water_mask: Vec<u8>,
    pub valid_mask: Vec<u8>,
    pub asset_value: Vec<f32>,
    pub trust: Vec<f32>,
}}

#[derive(Clone, Debug)]
pub struct Weather {{
    pub t_min: Vec<f64>,
    pub wind_speed_ms: Vec<f32>,
    pub wind_to_deg: Vec<f32>,
    pub temp_c: Vec<f32>,
    pub rh_pct: Vec<f32>,
    pub precip_mm: Vec<f32>,
}}

#[derive(Clone, Debug)]
pub struct SimState {{
    pub state: Vec<i8>,
    pub arrival_min: Vec<f32>,
    pub burnout_min: Vec<f32>,
    pub suppression: Vec<f32>,
    pub ros_mult: Vec<f32>,
    pub moist_boost: Vec<f32>,
    pub fuel_remaining: Vec<f32>,
}}

#[derive(Clone, Debug)]
pub struct Action {{
    pub unit_id: usize,
    pub kind: ActionKind,
    pub cells: Vec<[usize; 2]>,
    pub amount: f32,
}}

#[derive(Clone, Debug)]
pub struct TraceMeta {{
    pub seed: u64,
    pub config_hash: String,
    pub run_hash: String,
}}

#[derive(Clone, Debug)]
pub struct Observation {{
    pub sensor: String,
    pub t_min_acquired: f64,
    pub latency_min: f64,
    pub footprint_m: f64,
    pub mask: Vec<Vec<u8>>,
    pub values: Vec<Vec<Option<f32>>>,
    pub quality: Vec<Vec<f32>>,
}}

#[derive(Clone, Debug)]
pub struct ArrivalFields {{
    pub p20_min: Vec<f32>,
    pub p50_min: Vec<f32>,
    pub p80_min: Vec<f32>,
    pub burn_prob: Vec<f32>,
    pub path_betweenness: Option<Vec<f32>>,
}}

#[derive(Clone, Debug)]
pub struct Metrics {{
    pub burned_ha: f64,
    pub t_contain_min: Option<f64>,
    pub water_units: f64,
    pub line_cells: i64,
    pub travel_km: f64,
    pub assets_lost: f64,
    #[allow(non_snake_case)]
    pub J: f64,
    pub run_hash: String,
}}
'''


def _jl_code() -> str:
    return f'''# Auto-generated WITNESS Contract v{CONTRACT_VERSION} types (Julia).
module WitnessContract

struct GridConfig
    rows::Int
    cols::Int
    cell_m::Float64
    dt_min::Float64
end

struct LayerMeta
    source::String
    native_res_m::Float64
    timestamp::String
    quality::String
    tag::Symbol  # :observed | :derived | :forecast | :simulated
end

struct Landscape
    elevation_m::Matrix{{Float32}}
    slope_rad::Matrix{{Float32}}
    aspect_rad::Matrix{{Float32}}
    fuel_id::Matrix{{Int16}}
    fuel_load_kgm2::Matrix{{Float32}}
    canopy_cover::Matrix{{Float32}}
    m_dead::Matrix{{Float32}}
    road_mask::Matrix{{UInt8}}
    water_mask::Matrix{{UInt8}}
    valid_mask::Matrix{{UInt8}}
    asset_value::Matrix{{Float32}}
    trust::Matrix{{Float32}}
end

struct Weather
    t_min::Vector{{Float64}}
    wind_speed_ms::Vector{{Float32}}
    wind_to_deg::Vector{{Float32}}
    temp_c::Vector{{Float32}}
    rh_pct::Vector{{Float32}}
    precip_mm::Vector{{Float32}}
end

struct SimState
    state::Matrix{{Int8}}
    arrival_min::Matrix{{Float32}}
    burnout_min::Matrix{{Float32}}
    suppression::Matrix{{Float32}}
    ros_mult::Matrix{{Float32}}
    moist_boost::Matrix{{Float32}}
    fuel_remaining::Matrix{{Float32}}
end

struct Action
    unit_id::Int
    kind::Symbol
    cells::Vector{{Tuple{{Int, Int}}}}
    amount::Float32
end

struct TraceMeta
    seed::UInt64
    config_hash::String
    run_hash::String
end

struct Observation
    sensor::String
    t_min_acquired::Float64
    latency_min::Float64
    footprint_m::Float64
    mask::Vector{{Vector{{UInt8}}}}
    values::Vector{{Vector{{Union{{Float32, Nothing}}}}}}
    quality::Vector{{Vector{{Float32}}}}
end

struct ArrivalFields
    p20_min::Matrix{{Float32}}
    p50_min::Matrix{{Float32}}
    p80_min::Matrix{{Float32}}
    burn_prob::Matrix{{Float32}}
    path_betweenness::Union{{Matrix{{Float32}}, Nothing}}
end

struct Metrics
    burned_ha::Float64
    t_contain_min::Union{{Float64, Nothing}}
    water_units::Float64
    line_cells::Int64
    travel_km::Float64
    assets_lost::Float64
    J::Float64
    run_hash::String
end

end # module WitnessContract
'''


def _ts_code() -> str:
    tags = " | ".join(f'"{t}"' for t in PROVENANCE_TAGS)
    kinds = " | ".join(f'"{k}"' for k in ACTION_KINDS)
    req_arr = "\n".join(f"  {k}: Float32Array; // {desc}" for k, (_, desc) in ARRIVAL_REQUIRED_FIELDS.items())
    opt_arr = "\n".join(f"  {k}?: Float32Array; // {desc}" for k, (_, desc) in ARRIVAL_OPTIONAL_FIELDS.items())
    met_lines = "\n".join(
        f"  {k}: {'number | null' if 'null' in t else ('string' if t == 'string' else 'number')}; // {d}"
        for k, (t, d) in METRICS_FIELDS.items()
    )
    return f'''// Auto-generated WITNESS Contract v{CONTRACT_VERSION} types (TypeScript).

export type ProvenanceTag = {tags};
export type ActionKind = {kinds};
export type SimStateCode = 0 | 1 | 2 | 3 | 4;

export interface GridConfig {{
  rows: number;
  cols: number;
  cell_m: number;
  dt_min: number;
}}

export interface LayerMeta {{
  source: string;
  native_res_m: number;
  timestamp: string;
  quality: string;
  tag: ProvenanceTag;
}}

export interface Landscape {{
  elevation_m: Float32Array;
  slope_rad: Float32Array;
  aspect_rad: Float32Array;
  fuel_id: Int16Array;
  fuel_load_kgm2: Float32Array;
  canopy_cover: Float32Array;
  m_dead: Float32Array;
  road_mask: Uint8Array;
  water_mask: Uint8Array;
  valid_mask: Uint8Array;
  asset_value: Float32Array;
  trust: Float32Array;
}}

export interface Weather {{
  t_min: Float64Array;
  wind_speed_ms: Float32Array;
  wind_to_deg: Float32Array;
  temp_c: Float32Array;
  rh_pct: Float32Array;
  precip_mm: Float32Array;
}}

export interface SimState {{
  state: Int8Array;
  arrival_min: Float32Array;
  burnout_min: Float32Array;
  suppression: Float32Array;
  ros_mult: Float32Array;
  moist_boost: Float32Array;
  fuel_remaining: Float32Array;
}}

export interface Action {{
  unit_id: number;
  kind: ActionKind;
  cells: Array<[number, number]>;
  amount: number;
}}

export interface TraceMeta {{
  seed: number;
  config_hash: string;
  run_hash: string;
}}

export interface Observation {{
  sensor: string;
  t_min_acquired: number;
  latency_min: number;
  footprint_m: number;
  mask: number[][];
  values: Array<Array<number | null>>;
  quality: number[][];
}}

export interface ArrivalFields {{
{req_arr}
{opt_arr}
}}

export interface Metrics {{
{met_lines}
}}
'''


def generate_all(out_dir: str | Path | None = None) -> dict[str, Path]:
    dest = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parents[1] / "generated"
    dest.mkdir(parents=True, exist_ok=True)
    outputs = {
        "python": dest / "contract_types.py",
        "rust": dest / "contract_types.rs",
        "julia": dest / "contract_types.jl",
        "typescript": dest / "contract_types.ts",
    }
    outputs["python"].write_text(_py_code(), encoding="utf-8")
    outputs["rust"].write_text(_rs_code(), encoding="utf-8")
    outputs["julia"].write_text(_jl_code(), encoding="utf-8")
    outputs["typescript"].write_text(_ts_code(), encoding="utf-8")
    return outputs
