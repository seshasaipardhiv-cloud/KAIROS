// WITNESS Contract v0.1 UI types (mirrors witness_platform/generated/contract_types.ts).

export type ProvenanceTag = "observed" | "derived" | "forecast" | "simulated";
export type ActionKind = "move" | "build_line" | "drop" | "direct_attack" | "observe" | "hold";
export type SimStateCode = 0 | 1 | 2 | 3 | 4;

export interface GridConfig {
  rows: number;
  cols: number;
  cell_m: number;
  dt_min: number;
  t_steps?: number;
}

export interface LayerMeta {
  key: string;
  label: string;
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

export interface Scenario {
  id: string;
  seed: number;
  config: {
    grid: GridConfig;
    fire?: Record<string, unknown>;
    spotting?: Record<string, unknown>;
    noise?: Record<string, unknown>;
    objective?: Record<string, number>;
  };
  ignitions: Array<{ row: number; col: number; t_min: number }>;
  units: Array<{ type: string; count: number; start_rc: [number, number] }>;
}

export interface SimState {
  rows: number;
  cols: number;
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

export interface StepEvent {
  kind: string;
  tick: number;
  row?: number;
  col?: number;
  detail?: string;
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

export interface EngineAdapter {
  readonly backend: "wasm" | "mock-js";
  init(landscape: Landscape, weather: Weather, scenario: Scenario): SimState;
  step(state: SimState, actions: Action[], tick: number): { state: SimState; events: StepEvent[] };
}

export interface ReplayPayload {
  provenance: ProvenanceTag;
  generated_at: string;
  grid: GridConfig;
  strategies: string[];
  scenarios: string[];
  eval_summary: Record<string, unknown>;
  experiments: Record<string, unknown>;
  sample_trace?: {
    scenario_id: string;
    seed: number;
    grid: GridConfig;
    baseline_name: string;
    optimised_name: string;
    baseline_state_t: number[][][];
    optimised_state_t: number[][][];
    baseline_units: number[][][];
    optimised_units: number[][][];
    elevation: number[][];
    fuel_load: number[][];
    m_dead: number[][];
    trust: number[][];
    road_mask?: number[][];
    water_mask?: number[][];
    burn_prob: number[][];
    wind_speed_ms: number[];
    wind_to_deg: number[];
    baseline_metrics: Record<string, number | string | null>;
    optimised_metrics: Record<string, number | string | null>;
  };
}
