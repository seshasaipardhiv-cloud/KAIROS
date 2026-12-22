// Auto-generated WITNESS Contract v0.1 types (Rust).
#![allow(dead_code)]

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProvenanceTag {
    Observed,
    Derived,
    Forecast,
    Simulated,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimStateCode {
    Unburned = 0,
    Burning = 1,
    Burned = 2,
    Contained = 3,
    NonBurnable = 4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActionKind {
    Move,
    BuildLine,
    Drop,
    DirectAttack,
    Observe,
    Hold,
}

#[derive(Clone, Debug)]
pub struct GridConfig {
    pub rows: usize,
    pub cols: usize,
    pub cell_m: f64,
    pub dt_min: f64,
}

#[derive(Clone, Debug)]
pub struct LayerMeta {
    pub source: String,
    pub native_res_m: f64,
    pub timestamp: String,
    pub quality: String,
    pub tag: ProvenanceTag,
}

#[derive(Clone, Debug)]
pub struct Landscape {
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
}

#[derive(Clone, Debug)]
pub struct Weather {
    pub t_min: Vec<f64>,
    pub wind_speed_ms: Vec<f32>,
    pub wind_to_deg: Vec<f32>,
    pub temp_c: Vec<f32>,
    pub rh_pct: Vec<f32>,
    pub precip_mm: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SimState {
    pub state: Vec<i8>,
    pub arrival_min: Vec<f32>,
    pub burnout_min: Vec<f32>,
    pub suppression: Vec<f32>,
    pub ros_mult: Vec<f32>,
    pub moist_boost: Vec<f32>,
    pub fuel_remaining: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Action {
    pub unit_id: usize,
    pub kind: ActionKind,
    pub cells: Vec<[usize; 2]>,
    pub amount: f32,
}

#[derive(Clone, Debug)]
pub struct TraceMeta {
    pub seed: u64,
    pub config_hash: String,
    pub run_hash: String,
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub sensor: String,
    pub t_min_acquired: f64,
    pub latency_min: f64,
    pub footprint_m: f64,
    pub mask: Vec<Vec<u8>>,
    pub values: Vec<Vec<Option<f32>>>,
    pub quality: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct ArrivalFields {
    pub p20_min: Vec<f32>,
    pub p50_min: Vec<f32>,
    pub p80_min: Vec<f32>,
    pub burn_prob: Vec<f32>,
    pub path_betweenness: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct Metrics {
    pub burned_ha: f64,
    pub t_contain_min: Option<f64>,
    pub water_units: f64,
    pub line_cells: i64,
    pub travel_km: f64,
    pub assets_lost: f64,
    #[allow(non_snake_case)]
    pub J: f64,
    pub run_hash: String,
}
