// S6: Main zero-network WITNESS Canvas 2D UI.
import { UI_LAYERS, renderFireCanvas } from "./layers.ts";
import { createEngineBridge } from "./engine_bridge.ts";
import type { ReplayPayload } from "./types.ts";

declare global {
  interface Window {
    __WITNESS_REPLAY__?: ReplayPayload;
  }
}

function escapeHtml(raw: unknown): string {
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function downloadBlob(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function countBurning(grid: number[][]): { burning: number; burned: number; contained: number } {
  let burning = 0, burned = 0, contained = 0;
  for (const row of grid) {
    for (const v of row) {
      if (v === 1) burning++;
      else if (v === 2) burned++;
      else if (v === 3) contained++;
    }
  }
  return { burning, burned, contained };
}

export async function bootWitnessUI(): Promise<void> {
  const root = document.getElementById("app");
  if (!root) return;
  const payload = window.__WITNESS_REPLAY__;
  const bridge = await createEngineBridge();

  if (!payload || !payload.sample_trace) {
    root.innerHTML = `<div style="padding:24px;color:#e5e7eb">No embedded replay payload found. Run <code>make replay</code>.</div>`;
    return;
  }

  const trace = payload.sample_trace;
  const rows = trace.grid.rows;
  const cols = trace.grid.cols;
  const T = trace.baseline_state_t.length;

  let tick = 0;
  let playing = false;
  let speed = 1;
  let timer: number | null = null;
  let windOverride = trace.wind_speed_ms[0] ?? 7.5;
  let moistureScale = 1.0;
  const maxUnits = Math.max(1, trace.optimised_units[0]?.length ?? 1);
  let unitLimit = trace.optimised_units[0]?.length ?? 0;
  const killedUnits = new Set<number>();
  const extraIgnitions: Array<[number, number]> = [];
  const activeLayers: Record<string, boolean> = {};
  for (const l of UI_LAYERS) activeLayers[l.key] = true;

  root.innerHTML = `
    <header class="topbar">
      <div>
        <h1>WITNESS — Offline Evidence-Scoped Digital Twin</h1>
        <span class="badge badge-sim">PROVENANCE: ${escapeHtml(payload.provenance.toUpperCase())}</span>
        <span class="badge badge-ok">ENGINE: ${escapeHtml(bridge.backend)}</span>
        <span class="badge">GRID: ${escapeHtml(rows)}×${escapeHtml(cols)} (${escapeHtml(trace.grid.cell_m)}m, dt=${escapeHtml(trace.grid.dt_min)}m)</span>
      </div>
      <div class="exports">
        <button id="btn-exp-png">Export PNG</button>
        <button id="btn-exp-json">Export JSON</button>
        <button id="btn-exp-csv">Export CSV</button>
      </div>
    </header>
    <main class="layout">
      <aside class="panel">
        <h3>Layers (Provenance Tagged)</h3>
        <div id="layers-box"></div>
        <h3>Controls</h3>
        <label>Scenario: <select id="sel-scenario"></select></label>
        <label>Baseline: <select id="sel-base"></select></label>
        <label>Optimised: <select id="sel-opt"></select></label>
        <p id="trace-notice" class="hint"></p>
        <label>Wind (m/s, visual arrow overlay): <span id="lbl-wind">${escapeHtml(windOverride.toFixed(1))}</span>
          <input id="rng-wind" type="range" min="1" max="20" step="0.5" value="${escapeHtml(windOverride)}" />
        </label>
        <label>Moisture × (visual overlay): <span id="lbl-moist">${escapeHtml(moistureScale.toFixed(2))}</span>
          <input id="rng-moist" type="range" min="0.4" max="1.8" step="0.05" value="${escapeHtml(moistureScale)}" />
        </label>
        <label>Units active: <span id="lbl-units">${escapeHtml(unitLimit)}</span>
          <input id="rng-units" type="range" min="${unitLimit > 0 ? 1 : 0}" max="${maxUnits}" step="1" value="${escapeHtml(unitLimit)}" />
        </label>
        <button id="btn-kill-unit">Kill Next Unit</button>
        <button id="btn-reset-edits">Reset Ignitions / Units</button>
        <p class="hint">Click either canvas to mark an extra ignition cell locally (visual overlay only; precomputed metrics unchanged).</p>
      </aside>
      <section class="canvases">
        <div class="canvas-grid">
          <div class="card">
            <div class="card-title">Baseline: <strong id="t-base-name">${escapeHtml(trace.baseline_name)}</strong> (seed ${escapeHtml(trace.seed)}) <span class="badge badge-sim">simulated</span></div>
            <canvas id="cv-base" width="480" height="360"></canvas>
            <div id="m-base" class="mini-metrics"></div>
          </div>
          <div class="card">
            <div class="card-title">Optimised: <strong id="t-opt-name">${escapeHtml(trace.optimised_name)}</strong> (seed ${escapeHtml(trace.seed)}) <span class="badge badge-sim">simulated</span></div>
            <canvas id="cv-opt" width="480" height="360"></canvas>
            <div id="m-opt" class="mini-metrics"></div>
          </div>
        </div>
        <div class="timeline">
          <button id="btn-play">Play</button>
          <button id="btn-step">Step</button>
          <button id="btn-reset">Reset</button>
          <input id="scrubber" type="range" min="0" max="${T - 1}" value="0" />
          <select id="sel-speed">
            <option value="0.5">0.5×</option>
            <option value="1" selected>1×</option>
            <option value="2">2×</option>
            <option value="4">4×</option>
          </select>
          <span id="lbl-tick">t = 0 / ${(T - 1) * trace.grid.dt_min} min</span>
        </div>
        <div class="card">
          <div class="card-title">Per-Unit LOO Credit (95% Bootstrap CI) &amp; Run Summary</div>
          <div id="credit-box"></div>
        </div>
      </section>
    </main>
  `;

  // Populate selectors
  const selScn = document.getElementById("sel-scenario") as HTMLSelectElement;
  for (const s of payload.scenarios) selScn.add(new Option(s, s, s === trace.scenario_id, s === trace.scenario_id));
  const selBase = document.getElementById("sel-base") as HTMLSelectElement;
  const selOpt = document.getElementById("sel-opt") as HTMLSelectElement;
  for (const st of payload.strategies) {
    selBase.add(new Option(st, st, st === trace.baseline_name, st === trace.baseline_name));
    selOpt.add(new Option(st, st, st === trace.optimised_name, st === trace.optimised_name));
  }

  // Layer toggles with provenance badges
  const layersBox = document.getElementById("layers-box")!;
  for (const l of UI_LAYERS) {
    const row = document.createElement("label");
    row.className = "layer-row";
    row.innerHTML = `<input type="checkbox" checked data-layer="${escapeHtml(l.key)}" /> ${escapeHtml(l.label)} <span class="badge badge-${escapeHtml(l.tag)}">${escapeHtml(l.tag)}</span>`;
    row.querySelector("input")!.addEventListener("change", (e) => {
      activeLayers[l.key] = (e.target as HTMLInputElement).checked;
      draw();
    });
    layersBox.appendChild(row);
  }

  // LOO credit table
  const creditBox = document.getElementById("credit-box")!;
  const loo = (payload.experiments as { loo_unit_credit?: Array<{ unit_id: number; role: string; mean_credit: number; ci95_low: number; ci95_high: number }> }).loo_unit_credit ?? [];
  creditBox.innerHTML = loo.length
    ? `<table><tr><th>Unit</th><th>Role</th><th>Mean Credit (J)</th><th>95% CI</th></tr>` +
      loo.map((u) => `<tr><td>${escapeHtml(u.unit_id)}</td><td>${escapeHtml(u.role)}</td><td>${escapeHtml(u.mean_credit.toFixed(3))}</td><td>[${escapeHtml(u.ci95_low.toFixed(3))}, ${escapeHtml(u.ci95_high.toFixed(3))}]</td></tr>`).join("") +
      `</table>`
    : `<p>No LOO credit data embedded.</p>`;

  const cvBase = document.getElementById("cv-base") as HTMLCanvasElement;
  const cvOpt = document.getElementById("cv-opt") as HTMLCanvasElement;

  function withExtras(grid: number[][]): number[][] {
    const copy = grid.map((r) => r.slice());
    for (const [er, ec] of extraIgnitions) {
      if (copy[er] && copy[er][ec] === 0) copy[er][ec] = 1;
    }
    return copy;
  }

  function scaledMoisture(): number[][] {
    return trace.m_dead.map((r) => r.map((v) => Math.max(0.02, Math.min(0.6, v * moistureScale))));
  }

  function draw(): void {
    const baseGrid = withExtras(trace.baseline_state_t[tick]);
    const optGrid = withExtras(trace.optimised_state_t[tick]);
    const moist = scaledMoisture();
    const wDeg = trace.wind_to_deg[tick] ?? 0;
    const baseUnitsHist = trace.baseline_units.slice(0, tick + 1).map((f) => f.slice(0, unitLimit));
    const optUnitsHist = trace.optimised_units.slice(0, tick + 1).map((f) => f.slice(0, unitLimit));

    renderFireCanvas({
      ctx: cvBase.getContext("2d")!, width: cvBase.width, height: cvBase.height,
      rows, cols, stateGrid: baseGrid, unitsTick: baseUnitsHist[tick] ?? [], unitsHistory: baseUnitsHist,
      elevation: trace.elevation, fuelLoad: trace.fuel_load, mDead: moist,
      trust: trace.trust, roadMask: trace.road_mask, waterMask: trace.water_mask, burnProb: trace.burn_prob, windSpeedMs: windOverride, windToDeg: wDeg,
      activeLayers, killedUnits,
    });
    renderFireCanvas({
      ctx: cvOpt.getContext("2d")!, width: cvOpt.width, height: cvOpt.height,
      rows, cols, stateGrid: optGrid, unitsTick: optUnitsHist[tick] ?? [], unitsHistory: optUnitsHist,
      elevation: trace.elevation, fuelLoad: trace.fuel_load, mDead: moist,
      trust: trace.trust, roadMask: trace.road_mask, waterMask: trace.water_mask, burnProb: trace.burn_prob, windSpeedMs: windOverride, windToDeg: wDeg,
      activeLayers, killedUnits,
    });

    const bc = countBurning(baseGrid);
    const oc = countBurning(optGrid);
    document.getElementById("m-base")!.textContent =
      `Burning: ${bc.burning} | Burned: ${bc.burned} | Contained: ${bc.contained} | J: ${Number(trace.baseline_metrics.J).toFixed(2)} | hash: ${String(trace.baseline_metrics.run_hash).slice(0, 8)}`;
    document.getElementById("m-opt")!.textContent =
      `Burning: ${oc.burning} | Burned: ${oc.burned} | Contained: ${oc.contained} | J: ${Number(trace.optimised_metrics.J).toFixed(2)} | hash: ${String(trace.optimised_metrics.run_hash).slice(0, 8)}`;
    document.getElementById("lbl-tick")!.textContent = `t = ${tick * trace.grid.dt_min} / ${(T - 1) * trace.grid.dt_min} min (tick ${tick})`;
    (document.getElementById("scrubber") as HTMLInputElement).value = String(tick);
  }

  // Click-to-ignite on either canvas
  for (const cv of [cvBase, cvOpt]) {
    cv.addEventListener("click", (ev) => {
      const rect = cv.getBoundingClientRect();
      const c = Math.floor(((ev.clientX - rect.left) / rect.width) * cols);
      const r = Math.floor(((ev.clientY - rect.top) / rect.height) * rows);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        extraIgnitions.push([r, c]);
        draw();
      }
    });
  }

  const stopTimer = () => {
    if (timer !== null) {
      window.clearInterval(timer);
      timer = null;
    }
    playing = false;
    document.getElementById("btn-play")!.textContent = "Play";
  };

  document.getElementById("btn-play")!.addEventListener("click", () => {
    if (playing) {
      stopTimer();
      return;
    }
    playing = true;
    document.getElementById("btn-play")!.textContent = "Pause";
    timer = window.setInterval(() => {
      tick = (tick + 1) % T;
      draw();
    }, Math.max(80, Math.round(450 / speed)));
  });
  document.getElementById("btn-step")!.addEventListener("click", () => {
    stopTimer();
    tick = Math.min(T - 1, tick + 1);
    draw();
  });
  document.getElementById("btn-reset")!.addEventListener("click", () => {
    stopTimer();
    tick = 0;
    draw();
  });
  document.getElementById("scrubber")!.addEventListener("input", (e) => {
    tick = Number((e.target as HTMLInputElement).value);
    draw();
  });
  document.getElementById("sel-speed")!.addEventListener("change", (e) => {
    speed = Number((e.target as HTMLSelectElement).value);
    if (playing) {
      stopTimer();
      (document.getElementById("btn-play") as HTMLButtonElement).click();
    }
  });
  document.getElementById("rng-wind")!.addEventListener("input", (e) => {
    windOverride = Number((e.target as HTMLInputElement).value);
    document.getElementById("lbl-wind")!.textContent = windOverride.toFixed(1);
    draw();
  });
  document.getElementById("rng-moist")!.addEventListener("input", (e) => {
    moistureScale = Number((e.target as HTMLInputElement).value);
    document.getElementById("lbl-moist")!.textContent = moistureScale.toFixed(2);
    draw();
  });
  document.getElementById("rng-units")!.addEventListener("input", (e) => {
    unitLimit = Number((e.target as HTMLInputElement).value);
    document.getElementById("lbl-units")!.textContent = String(unitLimit);
    draw();
  });
  document.getElementById("btn-kill-unit")!.addEventListener("click", () => {
    for (let u = 0; u < unitLimit; u++) {
      if (!killedUnits.has(u)) {
        killedUnits.add(u);
        break;
      }
    }
    draw();
  });
  document.getElementById("btn-reset-edits")!.addEventListener("click", () => {
    killedUnits.clear();
    extraIgnitions.length = 0;
    draw();
  });
  const updateTraceNotice = () => {
    const notice = document.getElementById("trace-notice")!;
    if (selScn.value !== trace.scenario_id || selBase.value !== trace.baseline_name || selOpt.value !== trace.optimised_name) {
      notice.textContent = `Embedded single trace only: showing ${trace.scenario_id} (${trace.baseline_name} vs ${trace.optimised_name}). Re-run replay builder to bundle another pair.`;
    } else {
      notice.textContent = "";
    }
  };
  selScn.addEventListener("change", updateTraceNotice);
  selBase.addEventListener("change", () => {
    document.getElementById("t-base-name")!.textContent = `${selBase.value} (displaying ${trace.baseline_name})`;
    updateTraceNotice();
  });
  selOpt.addEventListener("change", () => {
    document.getElementById("t-opt-name")!.textContent = `${selOpt.value} (displaying ${trace.optimised_name})`;
    updateTraceNotice();
  });

  // Exports
  document.getElementById("btn-exp-png")!.addEventListener("click", () => {
    const dataUrl = cvOpt.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `witness_opt_tick_${tick}.png`;
    a.click();
  });
  document.getElementById("btn-exp-json")!.addEventListener("click", () => {
    downloadBlob(
      "witness_state.json",
      JSON.stringify({
        tick,
        scenario_id: trace.scenario_id,
        killed_units: [...killedUnits],
        extra_ignitions: extraIgnitions,
        wind_override_ms: windOverride,
        moisture_scale: moistureScale,
        unit_limit: unitLimit,
        active_layers: activeLayers,
        baseline_metrics: trace.baseline_metrics,
        optimised_metrics: trace.optimised_metrics,
      }, null, 2),
      "application/json",
    );
  });
  document.getElementById("btn-exp-csv")!.addEventListener("click", () => {
    const lines = ["tick,t_min,base_burning,base_burned,opt_burning,opt_burned"];
    for (let t = 0; t < T; t++) {
      const bc = countBurning(withExtras(trace.baseline_state_t[t]));
      const oc = countBurning(withExtras(trace.optimised_state_t[t]));
      lines.push(`${t},${t * trace.grid.dt_min},${bc.burning},${bc.burned},${oc.burning},${oc.burned}`);
    }
    downloadBlob("witness_timeline.csv", lines.join("\n") + "\n", "text/csv");
  });

  draw();
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => { void bootWitnessUI(); });
  } else {
    void bootWitnessUI();
  }
}
