// S7 swap-in test verifying MockJsEngine and custom WASM adapter satisfy identical contract.
import test from "node:test";
import assert from "node:assert/strict";
import { createEngineBridge } from "../src/engine_bridge.ts";
import { MockJsEngine } from "../src/mock_engine.ts";

function makeInputs(rows = 8, cols = 10) {
  const n = rows * cols;
  const landscape = {
    elevation_m: new Float32Array(n).fill(100),
    slope_rad: new Float32Array(n),
    aspect_rad: new Float32Array(n),
    fuel_id: new Int16Array(n).fill(1),
    fuel_load_kgm2: new Float32Array(n).fill(1.5),
    canopy_cover: new Float32Array(n).fill(0.4),
    m_dead: new Float32Array(n).fill(0.1),
    road_mask: new Uint8Array(n),
    water_mask: new Uint8Array(n),
    valid_mask: new Uint8Array(n).fill(1),
    asset_value: new Float32Array(n).fill(1),
    trust: new Float32Array(n).fill(0.9),
  };
  const weather = {
    t_min: new Float64Array([0, 5, 10]),
    wind_speed_ms: new Float32Array([6, 6, 6]),
    wind_to_deg: new Float32Array([90, 90, 90]),
    temp_c: new Float32Array([28, 28, 28]),
    rh_pct: new Float32Array([30, 30, 30]),
    precip_mm: new Float32Array([0, 0, 0]),
  };
  const scenario = {
    id: "bridge_test",
    seed: 123,
    config: { grid: { rows, cols, cell_m: 40, dt_min: 5 } },
    ignitions: [{ row: 4, col: 4, t_min: 0 }],
    units: [{ type: "crew", count: 1, start_rc: [4, 2] }],
  };
  return { landscape, weather, scenario };
}

test("MockJsEngine is deterministic and honors contract actions", async () => {
  const bridge = await createEngineBridge();
  assert.equal(bridge.backend, "mock-js");
  const { landscape, weather, scenario } = makeInputs();
  const s0a = bridge.init(landscape, weather, scenario);
  const s0b = bridge.init(landscape, weather, scenario);
  const act = [{ unit_id: 0, kind: "build_line", cells: [[4, 5]], amount: 1.0 }];
  const r1 = bridge.step(s0a, act, 0);
  const r2 = bridge.step(s0b, act, 0);
  assert.deepEqual([...r1.state.state], [...r2.state.state]);
  assert.equal(r1.state.suppression[4 * 10 + 5], 1.0);
});

test("WASM bridge rejects remote and scheme URLs (offline policy)", async () => {
  await assert.rejects(() => createEngineBridge({ wasmUrl: "https://example.com/engine.wasm" }));
  await assert.rejects(() => createEngineBridge({ wasmUrl: "//example.com/engine.wasm" }));
  await assert.rejects(() => createEngineBridge({ wasmUrl: "wss://example.com/engine.wasm" }));
  await assert.rejects(() => createEngineBridge({ wasmUrl: "file:///tmp/engine.wasm" }));
  await assert.rejects(() => createEngineBridge({ wasmUrl: "data:application/wasm;base64,AA==" }));
});

test("WASM bridge allows clean swap-in adapter", async () => {
  const fakeWasm = {
    backend: "wasm",
    init: (l, w, s) => new MockJsEngine().init(l, w, s),
    step: (st, a, t) => ({ state: st, events: [{ kind: "wasm_step", tick: t }] }),
  };
  const bridge = await createEngineBridge({
    wasmUrl: "./engine.wasm",
    wasmFactory: () => fakeWasm,
  });
  assert.equal(bridge.backend, "wasm");
  const { landscape, weather, scenario } = makeInputs();
  const s0 = bridge.init(landscape, weather, scenario);
  const out = bridge.step(s0, [], 0);
  assert.equal(out.events[0].kind, "wasm_step");
});
