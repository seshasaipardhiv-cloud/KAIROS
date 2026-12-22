"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ROOT = path.resolve(__dirname, "../..");
const jsPath = path.join(ROOT, "m4-platform", "dist", "app_engine.js");
const ctx = { window: {}, console, performance: { now: () => 0 } };
ctx.window = ctx;
vm.runInNewContext(fs.readFileSync(jsPath, "utf8"), ctx);
const E = ctx.KAIROSEngine;

// 1. Canonical SplitMix64 counter RNG matches ALL rows of m2-physics/spec/rng_vectors.json
// Parse integer fields as strings first so JS Number doesn't round uint64 > 2^53.
const rawVectors = fs.readFileSync(path.join(ROOT, "m2-physics", "spec", "rng_vectors.json"), "utf8");
const safeVectors = rawVectors.replace(/"(seed|cell_id|step|stream_id|uint64)"\s*:\s*(\d+)/g, '"$1":"$2"');
const vectors = JSON.parse(safeVectors);
assert.ok(vectors.length >= 1000, `expected >= 1000 vectors, got ${vectors.length}`);
function parseHexFloat(s) {
  const m = /^0x([0-9a-f]+)(?:\.([0-9a-f]+))?p([+-]?\d+)$/i.exec(s);
  if (!m) return NaN;
  const intPart = parseInt(m[1], 16);
  const fracStr = m[2] || "";
  const fracPart = fracStr ? parseInt(fracStr, 16) / Math.pow(16, fracStr.length) : 0;
  return (intPart + fracPart) * Math.pow(2, parseInt(m[3], 10));
}
for (const row of vectors) {
  const got = E.counterNoise(row.seed, row.cell_id, row.step, row.stream_id);
  assert.strictEqual(got.toString(), row.uint64, `uint64 mismatch for ${JSON.stringify(row)}`);
  const u = E.counterUniform(row.seed, row.cell_id, row.step, row.stream_id);
  const expU = parseHexFloat(row.uniform_hex);
  assert.strictEqual(u, expU, `uniform binary64 mismatch for ${JSON.stringify(row)}: ${u} vs ${row.uniform_hex}`);
  // Also check normal vector parity
  const z = E.counterNormal(row.seed, row.cell_id, row.step, row.normal_streams[0], row.normal_streams[1]);
  assert.ok(Math.abs(z - row.normal) < 1e-12, `normal mismatch for ${JSON.stringify(row)}: ${z} vs ${row.normal}`);
}

// 2. Fuel table IDs 0..7 and throw on unknown
for (let id = 0; id <= 7; id++) {
  assert.ok(E.FUEL_TABLE[id], `missing fuel id ${id}`);
}
assert.strictEqual(E.FUEL_TABLE[0].burnable, false);
assert.strictEqual(E.FUEL_TABLE[1].name, "Grass (1)");
assert.strictEqual(E.FUEL_TABLE[2].name, "Shrub (2)");
assert.strictEqual(E.FUEL_TABLE[3].name, "Timber (3)");
assert.strictEqual(E.FUEL_TABLE[4].name, "Litter (4)");
assert.strictEqual(E.FUEL_TABLE[5].burnable, false);
assert.strictEqual(E.FUEL_TABLE[6].burnable, false);
assert.strictEqual(E.FUEL_TABLE[7].burnable, false);
assert.throws(() => E.headSpread(99, 0.85, 0.08, 4.0, 90, 0.05, 0), /Unknown fuel_id/);
assert.throws(() => E.estimateByramKwM(-1, 0.85, 2.0), /Unknown fuel_id/);
assert.strictEqual(E.headSpread(5, 0.85, 0.08, 4.0, 90, 0.05, 0).rate, 0);

// 3. Falsy-zero weather preservation
const mZero = E.moistureFromRhTemp(0, 0, 0);
const mNull = E.moistureFromRhTemp(null, null, null);
assert.notStrictEqual(mZero, mNull, "0 RH / 0 C must not fall back to defaults");
assert.ok(Math.abs(mZero - (0.03 + 0.0021 * 5 - 0.0008 * (0 - 20))) < 1e-12);

// 4. Adaptive substeps: 6 m/s and 10 m/s winds produce distinct, expected 2-hour spread distances
const rows = 20, cols = 200, cellM = 100, dtMin = 20, nSteps = 6; // 120 min = 2 hours
const initMask = new Uint8Array(rows * cols);
initMask[10 * cols + 5] = 1;
const runWind = (ws) => E.runSingleMember({
  rows, cols, cellM, dtMin, nSteps, initMask,
  weatherFn: () => ({ ws_ms: ws, wto_deg: 90, moisture: 0.08 }),
  fuelId: 2, fuelLoad: 0.85, slopeRad: 0, aspRad: 0, lbr: 2.0, rosScale: 1.0,
});
const r6 = runWind(6.0);
const r10 = runWind(10.0);
const maxEastDist = (res) => {
  let maxC = 5;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    if (res.state[r * cols + c] === 1 || res.state[r * cols + c] === 2) maxC = Math.max(maxC, c);
  }
  return (maxC - 5) * cellM;
};
const d6 = maxEastDist(r6);
const d10 = maxEastDist(r10);
assert.ok(d10 > d6 + 1500, `expected 10 m/s (${d10}m) to spread meaningfully farther than 6 m/s (${d6}m)`);
const expected6 = E.headSpread(2, 0.85, 0.08, 6.0, 90, 0, 0).rate * 120;
const expected10 = E.headSpread(2, 0.85, 0.08, 10.0, 90, 0, 0).rate * 120;
// Match M2 engine.py adaptive substep discrete propagation (3400m at 6 m/s, 5600m at 10 m/s
// after Rothermel net_load = w0*(1-S_T)) instead of the old capped subN=2 result (1200m for both).
assert.strictEqual(d6, 3400, `6 m/s dist ${d6}m must match M2 engine.py 3400m`);
assert.strictEqual(d10, 5600, `10 m/s dist ${d10}m must match M2 engine.py 5600m`);
assert.ok(Math.abs((d10 / d6) - (expected10 / expected6)) < 0.08, `wind ratio mismatch: ${d10/d6} vs ${expected10/expected6}`);

// 5. Primal vertex-cut solver: honest label, real travel+build+egress feasibility, extreme safety gating
const bm = new Uint8Array(16 * 16);
for (let r = 7; r <= 9; r++) for (let c = 4; c <= 6; c++) bm[r * 16 + c] = 1;
const arr = new Array(16 * 16).fill(15.0);
const planExt = E.solveMinCutPlan({
  rows: 16, cols: 16, burningMask: bm, assets: [[5, 13], [11, 13]], arrP20: arr,
  maxByramKwM: 2500, nCrews: 2, crewCapacity: 8, nEngines: 1, nAirDrops: 1, cellM: 100,
});
assert.strictEqual(planExt.solver, "browser_js_dinic_primal_vertex_cut");
assert.ok(!planExt.solver.includes("dual"), "must not mislabel primal vertex cut as dual min-cut");
for (const u of planExt.units) {
  if (u.action !== "hold") {
    assert.strictEqual(u.safety_ok, false, `unit ${u.unit_id} must not hardcode safety_ok=true in extreme regime`);
  }
}
for (const cc of planExt.cut_cells) {
  assert.ok(typeof cc.req_min === "number" && cc.req_min > 5.0, "req_min must include travel+build+egress");
}

console.log(`ALL APP_ENGINE TESTS PASSED (rng_vectors=${vectors.length}, d6=${d6}m vs exp=${expected6.toFixed(0)}m, d10=${d10}m vs exp=${expected10.toFixed(0)}m)`);
