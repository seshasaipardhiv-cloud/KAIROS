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
      <div class="identity">
        <div class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="M12 2 21 8v8l-9 6-9-6V8z"/><path d="M12 6c1 4 5 5 5 9a5 5 0 0 1-10 0c0-3 2-5 4-7 0 3 1 4 2 5 1-3 0-5-1-7z"/></svg>
        </div>
        <div><div class="brand">KAIROS</div><div class="brand-sub">Wildfire intelligence</div></div>
        <button class="menu-toggle" id="menu-toggle" aria-expanded="false" aria-controls="sidebar">Menu</button>
      </div>
      <div class="header-state"><span class="badge badge-sim">Offline simulation</span>
        <span>${escapeHtml(trace.scenario_id)}</span><span id="playback-state" class="hint">Paused</span>
      </div>
      <div class="exports" aria-label="Export replay">
        <button id="btn-exp-png">Export PNG</button>
        <button id="btn-exp-json">Export JSON</button>
        <button id="btn-exp-csv">Export CSV</button>
      </div>
    </header>
    <div class="shell">
      <aside class="sidebar" id="sidebar">
        <nav aria-label="Workspace navigation">
          <div class="eyebrow nav-group">Workspace</div>
          <a class="nav-link" href="#overview" aria-current="location"><span class="nav-icon" aria-hidden="true">▦</span> Overview</a>
          <a class="nav-link" href="#map-workspace"><span class="nav-icon" aria-hidden="true">◇</span> Fire comparison</a>
          <a class="nav-link" href="#map-layers"><span class="nav-icon" aria-hidden="true">▱</span> Map layers</a>
          <div class="eyebrow nav-group">Review</div>
          <a class="nav-link" href="#replay-settings"><span class="nav-icon" aria-hidden="true">⚙</span> Replay settings</a>
          <a class="nav-link" href="#analysis"><span class="nav-icon" aria-hidden="true">▤</span> Unit analysis</a>
          <div class="nav-note"><div class="eyebrow">Workspace mode</div><p class="hint">Offline replay · research use</p></div>
        </nav>
      </aside>
      <main>
        <section class="overview" id="overview" aria-labelledby="overview-title">
          <div class="overview-heading">
            <div><div class="eyebrow">Digital twin workspace</div><h1 id="overview-title">Scenario overview</h1>
              <p class="muted">Explore simulated fire evolution and compare response strategies.</p></div>
            <span class="badge badge-${escapeHtml(payload.provenance)}">Provenance · ${escapeHtml(payload.provenance)}</span>
          </div>
          <div class="summary-strip">
            <div class="summary-item"><div class="eyebrow">Embedded scenario</div><div class="summary-value">${escapeHtml(trace.scenario_id)}</div><div class="hint">Seed ${escapeHtml(trace.seed)}</div></div>
            <div class="summary-item"><div class="eyebrow">Grid resolution</div><div class="summary-value">${escapeHtml(rows)} × ${escapeHtml(cols)}</div><div class="hint">${escapeHtml(trace.grid.cell_m)} m cells · ${escapeHtml(trace.grid.dt_min)} min steps</div></div>
            <div class="summary-item"><div class="eyebrow">Bridge adapter</div><div class="summary-value">${escapeHtml(bridge.backend)}</div><div class="hint">Offline trace playback</div></div>
          </div>
        </section>
        <div class="workspace">
          <section class="panel map-panel" id="map-workspace" aria-labelledby="map-title">
            <div class="panel-head">
              <div><div class="eyebrow">Geospatial workspace</div><h2 id="map-title">Fire comparison</h2></div>
              <div class="view-switch" aria-label="Canvas view">
                <button data-view="optimised" aria-pressed="true">Optimised</button>
                <button data-view="baseline" aria-pressed="false">Baseline</button>
                <button data-view="compare" aria-pressed="false">Compare</button>
              </div>
            </div>
            <div class="map-tools" aria-label="Grid view controls">
              <span class="hint">Grid view</span>
              <button id="zoom-out" aria-label="Zoom out">−</button>
              <span id="zoom-level" class="hint">100%</span>
              <button id="zoom-in" aria-label="Zoom in">+</button>
              <button id="zoom-fit">Fit</button>
              <button id="map-fullscreen">Full screen</button>
              <span class="hint">Drag to pan when zoomed</span>
              <span id="map-tool-status" class="hint" role="status"></span>
            </div>
            <div class="canvas-grid" id="canvas-grid">
              <div class="map-view" id="view-base" hidden>
                <div class="map-caption"><strong>Baseline · <span id="t-base-name">${escapeHtml(trace.baseline_name)}</span></strong><span class="badge badge-sim">Simulated</span></div>
                <div class="canvas-viewport"><canvas id="cv-base" width="480" height="360" aria-label="Baseline simulated fire grid"></canvas></div>
                <div id="m-base" class="mini-metrics"></div>
              </div>
              <div class="map-view" id="view-opt">
                <div class="map-caption"><strong>Optimised · <span id="t-opt-name">${escapeHtml(trace.optimised_name)}</span></strong><span class="badge badge-sim">Simulated</span></div>
                <div class="canvas-viewport"><canvas id="cv-opt" width="480" height="360" aria-label="Optimised simulated fire grid"></canvas></div>
                <div id="m-opt" class="mini-metrics"></div>
              </div>
            </div>
            <div class="legend" aria-label="Fire state legend">
              <span class="grid-reference">↑ Grid north · ${escapeHtml(trace.grid.cell_m)} m / cell</span>
              <span><i class="swatch" style="background:#ff5722"></i> Burning</span>
              <span><i class="swatch" style="background:#2c2c2c"></i> Burned</span>
              <span id="legend-firelines"><i class="swatch" style="background:#2ecc71"></i> Contained / line</span>
              <span><i class="swatch" style="background:#2980b9"></i> Non-burnable</span>
              <span id="legend-units"><i class="swatch" style="border-color:#10b981"></i> Unit / path</span>
            </div>
            <div class="timeline" aria-label="Replay playback">
              <button id="btn-play" class="primary">Play</button>
              <button id="btn-step">Step</button><button id="btn-reset">Reset</button>
              <div class="track"><input id="scrubber" aria-label="Replay time" type="range" min="0" max="${T - 1}" value="0" /></div>
              <select id="sel-speed" aria-label="Playback speed">
                <option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option>
              </select>
              <span id="lbl-tick" class="hint"></span>
            </div>
          </section>
          <aside class="context" aria-label="Workspace controls">
            <section class="panel" id="map-layers">
              <div class="eyebrow">Display</div><h2>Map layers</h2>
              <p class="hint">Toggle existing overlays. Labels identify their source type.</p>
              <div id="layers-box" class="layer-group"></div>
              <details class="layer-guide">
                <summary>Layer interpretation</summary>
                <p class="hint">Fuel is green and moisture is blue. Amber shows burn probability above 0.1. Purple outlines mark probability values from 0.45 to 0.85. Red tint marks trust below 0.75. Wind strokes show the direction of travel.</p>
                <p class="hint">These overlays come from the embedded trace. Missing observations are never evidence of no fire.</p>
              </details>
            </section>
            <section class="panel settings" id="replay-settings">
              <details open>
                <summary>Replay settings</summary>
                <p class="hint notice">The embedded trace stays fixed. Strategy selectors change display labels only.</p>
                <label>Scenario <select id="sel-scenario"></select></label>
                <p class="hint">Scenario list is informational in this replay.</p>
                <label>Baseline <select id="sel-base"></select></label>
                <label>Optimised <select id="sel-opt"></select></label>
                <p id="trace-notice" class="hint"></p>
                <label>Wind (m/s, visual arrow overlay) · <span id="lbl-wind">${escapeHtml(windOverride.toFixed(1))}</span>
                  <input id="rng-wind" type="range" min="1" max="20" step="0.5" value="${escapeHtml(windOverride)}" /></label>
                <label>Moisture multiplier (visual overlay) · <span id="lbl-moist">${escapeHtml(moistureScale.toFixed(2))}</span>
                  <input id="rng-moist" type="range" min="0.4" max="1.8" step="0.05" value="${escapeHtml(moistureScale)}" /></label>
                <label>Units active · <span id="lbl-units">${escapeHtml(unitLimit)}</span>
                  <input id="rng-units" type="range" min="${unitLimit > 0 ? 1 : 0}" max="${maxUnits}" step="1" value="${escapeHtml(unitLimit)}" /></label>
                <button id="btn-kill-unit">Kill next unit</button>
                <button id="btn-reset-edits">Reset ignitions / units</button>
                <p class="hint notice">Click either grid to add a local ignition overlay. Local edits do not rerun the trace.</p>
                <form id="ignition-form" class="ignition-form">
                  <label>Row (0–${rows - 1}) <input id="ignition-row" type="number" min="0" max="${rows - 1}" step="1" required /></label>
                  <label>Column (0–${cols - 1}) <input id="ignition-col" type="number" min="0" max="${cols - 1}" step="1" required /></label>
                  <button type="submit">Add local ignition</button>
                </form>
              </details>
            </section>
          </aside>
        </div>
        <section class="panel analysis" id="analysis">
          <div class="eyebrow">Analysis · simulated</div>
          <h2>Per-unit leave-one-out credit</h2>
          <p class="hint">Mean credit in J with 95% bootstrap confidence intervals from the embedded experiment results.</p>
          <div id="credit-box" class="table-wrap"></div>
        </section>
      </main>
    </div>
  `;
  const menuToggle = document.getElementById("menu-toggle") as HTMLButtonElement;
  const sidebar = document.getElementById("sidebar")!;
  const shell = document.querySelector(".shell")!;
  const narrow = window.matchMedia("(max-width: 850px)");
  function updateMenu(): void {
    const expanded = narrow.matches ? sidebar.classList.contains("open") : !shell.classList.contains("compact");
    menuToggle.setAttribute("aria-expanded", String(expanded));
    menuToggle.textContent = narrow.matches ? "Menu" : expanded ? "Collapse navigation" : "Expand navigation";
  }
  menuToggle.addEventListener("click", () => {
    if (narrow.matches) sidebar.classList.toggle("open");
    else shell.classList.toggle("compact");
    updateMenu();
  });
  narrow.addEventListener("change", () => {
    sidebar.classList.remove("open");
    updateMenu();
  });
  updateMenu();

  const navLinks = Array.from(document.querySelectorAll<HTMLAnchorElement>(".nav-link"));
  function selectNavigation(hash: string): void {
    for (const link of navLinks) {
      if (link.getAttribute("href") === hash) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }
  for (const link of navLinks) {
    link.title = link.textContent?.trim() ?? "";
    link.addEventListener("click", () => {
      selectNavigation(link.getAttribute("href") ?? "#overview");
      if (link.getAttribute("href") === "#replay-settings") {
        const details = document.querySelector<HTMLDetailsElement>("#replay-settings details");
        if (details) details.open = true;
      }
      if (narrow.matches) {
        sidebar.classList.remove("open");
        updateMenu();
      }
    });
  }
  window.addEventListener("hashchange", () => selectNavigation(window.location.hash || "#overview"));
  selectNavigation(window.location.hash || "#overview");

  const canvasGrid = document.getElementById("canvas-grid")!;
  for (const button of Array.from(document.querySelectorAll<HTMLButtonElement>("[data-view]"))) {
    button.addEventListener("click", () => {
      const view = button.dataset.view;
      document.getElementById("view-base")!.hidden = view === "optimised";
      document.getElementById("view-opt")!.hidden = view === "baseline";
      canvasGrid.classList.toggle("compare", view === "compare");
      for (const item of Array.from(document.querySelectorAll<HTMLButtonElement>("[data-view]"))) {
        item.setAttribute("aria-pressed", String(item === button));
      }
    });
  }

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
  const layerGroups = [
    { label: "Terrain & environment", keys: ["hillshade", "fuel", "moisture", "wind"] },
    { label: "Model & evidence quality", keys: ["burn_prob", "posterior_ghost", "trust"] },
    { label: "Response geometry", keys: ["firelines", "units"] },
  ];
  for (const group of layerGroups) {
    const heading = document.createElement("div");
    heading.className = "eyebrow layer-heading";
    heading.textContent = group.label;
    layersBox.appendChild(heading);
    for (const l of UI_LAYERS.filter((layer) => group.keys.includes(layer.key))) {
    const row = document.createElement("label");
    row.className = "layer-row";
    row.innerHTML = `<input type="checkbox" checked data-layer="${escapeHtml(l.key)}" /> ${escapeHtml(l.label)} <span class="badge badge-${escapeHtml(l.tag)}">${escapeHtml(l.tag)}</span>`;
    row.querySelector("input")!.addEventListener("change", (e) => {
      activeLayers[l.key] = (e.target as HTMLInputElement).checked;
      updateLegend();
      draw();
    });
    layersBox.appendChild(row);
    }
  }

  function updateLegend(): void {
    const line = document.getElementById("legend-firelines");
    const units = document.getElementById("legend-units");
    if (line) line.hidden = !activeLayers.firelines;
    if (units) units.hidden = !activeLayers.units;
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
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  const draggedCanvases = new Set<HTMLCanvasElement>();
  function updateGridView(): void {
    const limit = (zoom - 1) / 2;
    panX = Math.max(-limit, Math.min(limit, panX));
    panY = Math.max(-limit, Math.min(limit, panY));
    for (const canvas of [cvBase, cvOpt]) {
      canvas.style.transform = `translate(${panX * 100}%, ${panY * 100}%) scale(${zoom})`;
      canvas.classList.toggle("zoomed", zoom > 1);
      canvas.tabIndex = zoom > 1 ? 0 : -1;
    }
    document.getElementById("zoom-level")!.textContent = `${Math.round(zoom * 100)}%`;
    (document.getElementById("zoom-out") as HTMLButtonElement).disabled = zoom <= 1;
    (document.getElementById("zoom-in") as HTMLButtonElement).disabled = zoom >= 4;
  }
  document.getElementById("zoom-in")!.addEventListener("click", () => {
    zoom = Math.min(4, zoom * 1.5);
    updateGridView();
  });
  document.getElementById("zoom-out")!.addEventListener("click", () => {
    zoom = Math.max(1, zoom / 1.5);
    updateGridView();
  });
  document.getElementById("zoom-fit")!.addEventListener("click", () => {
    zoom = 1;
    panX = panY = 0;
    updateGridView();
  });
  updateGridView();
  for (const canvas of [cvBase, cvOpt]) {
    let drag: { id: number; x: number; y: number; panX: number; panY: number } | null = null;
    canvas.addEventListener("pointerdown", (event) => {
      draggedCanvases.delete(canvas);
      if (zoom <= 1 || event.button !== 0) return;
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY, panX, panY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      if (Math.hypot(dx, dy) < 5 && !draggedCanvases.has(canvas)) return;
      draggedCanvases.add(canvas);
      const rect = canvas.getBoundingClientRect();
      if (rect.width && rect.height) {
        panX = drag.panX + dx / (rect.width / zoom);
        panY = drag.panY + dy / (rect.height / zoom);
        updateGridView();
      }
    });
    const endDrag = () => { drag = null; };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("lostpointercapture", endDrag);
    canvas.addEventListener("keydown", (event) => {
      if (zoom <= 1 || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      if (event.key === "ArrowLeft") panX += 0.1;
      if (event.key === "ArrowRight") panX -= 0.1;
      if (event.key === "ArrowUp") panY += 0.1;
      if (event.key === "ArrowDown") panY -= 0.1;
      updateGridView();
    });
  }
  const fullscreen = document.getElementById("map-fullscreen") as HTMLButtonElement;
  const mapPanel = document.getElementById("map-workspace")!;
  if (!document.fullscreenEnabled || !mapPanel.requestFullscreen) {
    fullscreen.hidden = true;
  } else {
    fullscreen.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement === mapPanel) await document.exitFullscreen();
        else await mapPanel.requestFullscreen();
      } catch {
        document.getElementById("map-tool-status")!.textContent = "Full screen is unavailable in this browser.";
      }
    });
    document.addEventListener("fullscreenchange", () => {
      fullscreen.textContent = document.fullscreenElement === mapPanel ? "Exit full screen" : "Full screen";
    });
  }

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
  function addLocalIgnition(r: number, c: number): void {
    if (Number.isInteger(r) && Number.isInteger(c) && r >= 0 && r < rows && c >= 0 && c < cols) {
      extraIgnitions.push([r, c]);
      draw();
    }
  }
  for (const cv of [cvBase, cvOpt]) {
    cv.addEventListener("click", (ev) => {
      if (draggedCanvases.delete(cv)) return;
      const rect = cv.getBoundingClientRect();
      const c = Math.floor(((ev.clientX - rect.left) / rect.width) * cols);
      const r = Math.floor(((ev.clientY - rect.top) / rect.height) * rows);
      addLocalIgnition(r, c);
    });
  }
  document.getElementById("ignition-form")!.addEventListener("submit", (event) => {
    event.preventDefault();
    const row = document.getElementById("ignition-row") as HTMLInputElement;
    const col = document.getElementById("ignition-col") as HTMLInputElement;
    if (row.value !== "" && col.value !== "") addLocalIgnition(Number(row.value), Number(col.value));
  });

  const stopTimer = () => {
    if (timer !== null) {
      window.clearInterval(timer);
      timer = null;
    }
    playing = false;
    document.getElementById("btn-play")!.textContent = "Play";
    document.getElementById("playback-state")!.textContent = "Paused";
  };

  document.getElementById("btn-play")!.addEventListener("click", () => {
    if (playing) {
      stopTimer();
      return;
    }
    playing = true;
    document.getElementById("btn-play")!.textContent = "Pause";
    document.getElementById("playback-state")!.textContent = "Playing";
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
