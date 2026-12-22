// Auto-generated WITNESS Contract v0.1 types (TypeScript).

export type ProvenanceTag = "observed" | "derived" | "forecast" | "simulated";
export type ActionKind = "move" | "build_line" | "drop" | "direct_attack" | "observe" | "hold";
export type SimStateCode = 0 | 1 | 2 | 3 | 4;

export interface GridConfig {
  rows: number;
  cols: number;
  cell_m: number;
  dt_min: number;
}

export interface LayerMeta {
  source: string;
  native_res_m: number;
  timestamp: string;
  quality: string;
  tag: ProvenanceTag;
}

export interface Landscape {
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
}

export interface Weather {
  t_min: Float64Array;
  wind_speed_ms: Float32Array;
  wind_to_deg: Float32Array;
  temp_c: Float32Array;
  rh_pct: Float32Array;
  precip_mm: Float32Array;
}

export interface SimState {
  state: Int8Array;
  arrival_min: Float32Array;
  burnout_min: Float32Array;
  suppression: Float32Array;
  ros_mult: Float32Array;
  moist_boost: Float32Array;
  fuel_remaining: Float32Array;
}

export interface Action {
  unit_id: number;
  kind: ActionKind;
  cells: Array<[number, number]>;
  amount: number;
}

export interface TraceMeta {
  seed: number;
  config_hash: string;
  run_hash: string;
}

export interface Observation {
  sensor: string;
  t_min_acquired: number;
  latency_min: number;
  footprint_m: number;
  mask: number[][];
  values: Array<Array<number | null>>;
  quality: number[][];
}

export interface ArrivalFields {
  p20_min: Float32Array; // 20th-percentile arrival time (min)
  p50_min: Float32Array; // 50th-percentile arrival time (min)
  p80_min: Float32Array; // 80th-percentile arrival time (min)
  burn_prob: Float32Array; // Burn probability
  path_betweenness?: Float32Array; // Path betweenness (optional)
}

export interface Metrics {
  burned_ha: number; // Total burned area (ha)
  t_contain_min: number | null; // Containment time (min) or null if right-censored
  water_units: number; // Water units expended
  line_cells: number; // Fireline cells constructed
  travel_km: number; // Total unit travel distance (km)
  assets_lost: number; // Assets lost
  J: number; // Composite objective value
  run_hash: string; // sha256 of little-endian state_t then arrival_min
}
