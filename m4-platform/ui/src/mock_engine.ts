// S7: Deterministic mock JS engine obeying contracts/CONTRACT_v0.1.md Engine API.
import type { Action, EngineAdapter, Landscape, Scenario, SimState, StepEvent, Weather } from "./types.ts";

function mix32(a: number, b: number, c: number, d: number): number {
  let h = (a ^ 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ b, 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ c, 0xc2b2ae35) >>> 0;
  h = Math.imul(h ^ d, 0x27d4eb2f) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

export class MockJsEngine implements EngineAdapter {
  readonly backend = "mock-js" as const;
  private landscape: Landscape | null = null;
  private weather: Weather | null = null;
  private scenario: Scenario | null = null;

  init(landscape: Landscape, weather: Weather, scenario: Scenario): SimState {
    this.landscape = landscape;
    this.weather = weather;
    this.scenario = scenario;
    const { rows, cols } = scenario.config.grid;
    const n = rows * cols;
    const state = new Int8Array(n);
    const arrival = new Float32Array(n);
    arrival.fill(Infinity);
    const burnout = new Float32Array(n);
    burnout.fill(Infinity);
    const suppression = new Float32Array(n);
    const rosMult = new Float32Array(n);
    rosMult.fill(1.0);
    const moistBoost = new Float32Array(n);
    const fuelRemaining = new Float32Array(landscape.fuel_load_kgm2);

    for (let i = 0; i < n; i++) {
      if (landscape.road_mask[i] > 0 || landscape.water_mask[i] > 0 || landscape.valid_mask[i] === 0) {
        state[i] = 4; // non-burnable
      }
    }
    for (const ign of scenario.ignitions) {
      if (ign.t_min <= 0 && ign.row >= 0 && ign.row < rows && ign.col >= 0 && ign.col < cols) {
        const idx = ign.row * cols + ign.col;
        if (state[idx] === 0) {
          state[idx] = 1;
          arrival[idx] = 0;
        }
      }
    }
    return {
      rows,
      cols,
      state,
      arrival_min: arrival,
      burnout_min: burnout,
      suppression,
      ros_mult: rosMult,
      moist_boost: moistBoost,
      fuel_remaining: fuelRemaining,
    };
  }

  step(prev: SimState, actions: Action[], tick: number): { state: SimState; events: StepEvent[] } {
    if (!this.landscape || !this.weather || !this.scenario) {
      throw new Error("MockJsEngine.init must be called before step");
    }
    const { rows, cols } = prev;
    const dt = this.scenario.config.grid.dt_min;
    const next: SimState = {
      rows,
      cols,
      state: new Int8Array(prev.state),
      arrival_min: new Float32Array(prev.arrival_min),
      burnout_min: new Float32Array(prev.burnout_min),
      suppression: new Float32Array(prev.suppression),
      ros_mult: new Float32Array(prev.ros_mult),
      moist_boost: new Float32Array(prev.moist_boost),
      fuel_remaining: new Float32Array(prev.fuel_remaining),
    };
    const events: StepEvent[] = [];

    // Apply contract action semantics
    for (const act of actions) {
      for (const [r, c] of act.cells) {
        if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
        const idx = r * cols + c;
        if (act.kind === "build_line") {
          next.suppression[idx] = 1.0;
          events.push({ kind: "build_line", tick, row: r, col: c });
        } else if (act.kind === "drop") {
          next.moist_boost[idx] += act.amount;
          next.suppression[idx] = Math.min(1.0, next.suppression[idx] + act.amount);
          events.push({ kind: "drop", tick, row: r, col: c });
        } else if (act.kind === "direct_attack" && next.state[idx] === 1) {
          next.state[idx] = 3; // contained
          next.suppression[idx] = 1.0;
          events.push({ kind: "extinguish", tick, row: r, col: c });
        }
      }
    }

    if (this.weather.wind_to_deg.length === 0 || this.weather.wind_speed_ms.length === 0) {
      throw new Error("MockJsEngine requires non-empty weather time series");
    }
    const wi = Math.min(Math.max(0, tick), this.weather.wind_to_deg.length - 1, this.weather.wind_speed_ms.length - 1);
    const windRad = (this.weather.wind_to_deg[wi] * Math.PI) / 180.0;
    const wx = Math.sin(windRad);
    const wy = -Math.cos(windRad);
    const ws = this.weather.wind_speed_ms[wi];
    const seed32 = this.scenario.seed >>> 0;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (prev.state[idx] !== 1) continue;
        next.fuel_remaining[idx] = Math.max(0, next.fuel_remaining[idx] - 0.35);
        if (next.fuel_remaining[idx] <= 0.0) {
          next.state[idx] = 2;
          next.burnout_min[idx] = (tick + 1) * dt;
        }
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            if (dr === 0 && dc === 0) continue;
            const nr = r + dr;
            const nc = c + dc;
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            const nIdx = nr * cols + nc;
            if (next.state[nIdx] !== 0 || next.suppression[nIdx] >= 1.0) continue;
            const norm = Math.hypot(dr, dc);
            const align = (dr * wy + dc * wx) / norm;
            const windGain = 1.0 + 0.05 * ws * Math.max(-0.2, align);
            const moistPenalty = Math.max(0.15, 1.2 - 2.0 * (this.landscape.m_dead[nIdx] + next.moist_boost[nIdx]));
            const p = Math.min(0.95, 0.32 * windGain * moistPenalty * next.ros_mult[nIdx]);
            if (mix32(seed32, idx, nIdx, tick) < p) {
              next.state[nIdx] = 1;
              if (!Number.isFinite(next.arrival_min[nIdx])) {
                next.arrival_min[nIdx] = (tick + 1) * dt;
              }
              events.push({ kind: "ignite", tick, row: nr, col: nc });
            }
          }
        }
      }
    }
    return { state: next, events };
  }
}
