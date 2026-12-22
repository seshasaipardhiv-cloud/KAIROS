/* KAIROS Wildfire Intelligence Application Controller (app.js)
 * Single shared-state store across all 12 hash-routed views.
 * Automatically uses FastAPI Python/NumPy/SciPy when window.__KAIROS_API__ === true,
 * otherwise runs exact self-contained Browser JS Rothermel + Dinic Min-Cut engines
 * with zero failed /api/* requests and zero external dependencies.
 */
(() => {
  "use strict";

  const ROUTE_TITLES = {
    dashboard: "KAIROS SITUATIONAL DASHBOARD",
    events: "FIRE EVENT EXPLORER",
    progression: "FIRE PROGRESSION & REPLAY",
    forecast: "FORECAST & UNCERTAINTY",
    scenario: "SCENARIO LABORATORY",
    planner: "RESPONSE PLANNER",
    performance: "MODEL PERFORMANCE",
    research: "RESEARCH & VALIDATION",
    data: "DATA & EVIDENCE",
    registry: "MODEL REGISTRY",
    blackout: "THE BLACKOUT",
    replay: "LEGACY REPLAY",
  };

  const DONUT_COLORS = ["#58c9b9", "#7ab3f2", "#eab45b", "#b898ee", "#ec5f54", "#e28eb9"];
  const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  const app = {
    apiMode: Boolean(window.__KAIROS_API__),
    route: "dashboard",
    catalog: [],
    geoCache: {},
    era5: {},
    preds74: {},
    p5Master: null,
    phase6: null,
    modelsCap: null,
    reportsCatalog: null,
    reportsBody: null,
    selectedEventId: "PT_091_CasteloBranco_04082023",
    currentGeo: null,
    currentSynth: null,
    lastForecast: null,
    lastPlan: null,
    planSource: "auto",
    fcParams: { model_id: null, n_steps: 6, n_members: 24, seed: 42 },
    scenBaseline: null,
    scenModified: null,
    evFilter: { q: "", region: "all", split: "all", evalOnly: false },
    scenParams: {
      rows: 28, cols: 28, cell_m: 100, dt_min: 10, n_steps: 10,
      wind_speed_ms: 5.5, wind_to_deg: 90, temp_c: 29, rh_pct: 26,
      fuel_id: 2, fuel_load_kgm2: 0.85, slope_deg: 6, aspect_deg: 0,
      ign_r: 14, ign_c: 10, seed: 2026,
    },
    planParams: { n_crews: 3, crew_capacity: 10, n_engines: 2, n_air_drops: 1, safety_margin_frac: 0.25 },
    repCat: "All",
    repDocId: null,
    map: null,
    playTimer: null,

    getSelectedMeta() {
      return this.catalog.find((e) => e.event_id === this.selectedEventId) || this.catalog[0] || null;
    },

    async loadGeoPack(packName) {
      if (packName === "phase5_master_data.json") return this.p5Master;
      if (!this.geoCache[packName]) {
        this.geoCache[packName] = await fetch(`app_data/${packName}`).then((r) => r.json());
      }
      return this.geoCache[packName];
    },

    async selectEvent(eventId, goMap = false) {
      const meta = this.catalog.find((e) => e.event_id === eventId);
      if (!meta) return;
      this.stopPlay();
      this.selectedEventId = meta.event_id;
      this.lastForecast = null;
      this.lastPlan = null;

      if (meta.dataset_id === "phase5_synthetic") {
        this.currentGeo = null;
        this.currentSynth = this.p5Master && this.p5Master.events[meta.event_id] ? this.p5Master.events[meta.event_id] : null;
      } else {
        this.currentSynth = null;
        const pack = await this.loadGeoPack(meta.geo_pack);
        this.currentGeo = pack ? pack[meta.event_id] || null : null;
      }
      if (this.map) {
        this.map.setEvent(meta, this.currentGeo, this.currentSynth);
        this._syncWeatherToStep();
      }
      this.renderDashboardInspector();
      this._syncTimelineUI();
      if (goMap) this.navigate("dashboard");
      else if (this.route !== "dashboard") this.renderCurrentView();
    },

    _syncWeatherToStep() {
      const meta = this.getSelectedMeta();
      const wx = meta ? this.era5[meta.event_id] : null;
      const chip = document.getElementById("map-chip-wx");
      if (!wx || !wx.rows || !wx.rows.length) {
        if (this.map) this.map.weatherRow = null;
        if (chip) chip.hidden = true;
        return;
      }
      const steps = this.currentGeo && this.currentGeo.steps ? this.currentGeo.steps : [];
      const curSt = steps[this.map ? Math.min(this.map.currentStepIdx, steps.length - 1) : 0];
      let row = wx.rows[Math.min(wx.rows.length - 1, Math.floor(wx.rows.length / 2))];
      if (curSt && curSt.t_utc) {
        const key = curSt.t_utc.slice(0, 13);
        const hit = wx.rows.find((r) => String(r[0]).slice(0, 13) === key);
        if (hit) row = hit;
      }
      if (this.map) this.map.weatherRow = row;
      if (chip) {
        chip.hidden = false;
        chip.textContent = `ERA5 ${row[1] ?? "—"} m/s → ${row[3] ?? "—"}° · ${row[4] ?? "—"}°C · RH ${row[5] ?? "—"}%`;
      }
    },

    _syncTimelineUI() {
      const sl = document.getElementById("tl-slider");
      const ts = document.getElementById("tl-ts");
      const steps = this.currentGeo && this.currentGeo.steps ? this.currentGeo.steps : [];
      if (!steps.length) {
        sl.min = 0; sl.max = 0; sl.value = 0;
        ts.textContent = this.currentSynth ? "SYNTHETIC t=140m" : "No timesteps";
        return;
      }
      sl.min = 0; sl.max = steps.length - 1;
      const idx = Math.min(this.map ? this.map.currentStepIdx : 0, steps.length - 1);
      sl.value = idx;
      const s = steps[idx];
      ts.textContent = `${idx + 1}/${steps.length} · ${s.t_utc ? s.t_utc.replace("T", " ").slice(0, 16) + " UTC" : "UNDATED"} (${s.area_ha} ha)`;
    },

    stopPlay() {
      if (this.playTimer) { clearInterval(this.playTimer); this.playTimer = null; }
      const bp = document.getElementById("tl-play");
      if (bp) bp.textContent = "▶";
    },

    renderDashboardInspector() {
      const meta = this.getSelectedMeta();
      if (!meta) return;
      document.getElementById("ev-drawer-title").textContent = meta.display_name;
      const sel = document.getElementById("dash-event-select");
      if (sel && sel.value !== meta.event_id) sel.value = meta.event_id;

      const bar = document.getElementById("ev-evidence-bar");
      bar.className = `conf-bar ${meta.evidence_class === "RECONSTRUCTED" ? "recon" : meta.evidence_class === "OBSERVED" ? "obs" : "sim"}`;
      document.getElementById("ev-evidence-lbl").textContent = meta.evidence_class;
      const steps = this.currentGeo && this.currentGeo.steps ? this.currentGeo.steps : [];
      const curSt = steps.length && this.map ? steps[Math.min(this.map.currentStepIdx, steps.length - 1)] : null;
      document.getElementById("ev-qc-lbl").textContent = curSt && curSt.qc != null ? `QC ${curSt.qc}/5` : meta.split;

      const pred = this.preds74[meta.event_id];
      const latestModel = pred && pred.phase6_ros_cal
        ? `T2b-cal q50=${pred.phase6_ros_cal.q50_ha} ha`
        : pred
          ? (pred.ens24_q50_ha != null
            ? `T2b raw q50=${pred.ens24_q50_ha} ha`
            : `T2b raw q05–q95=${pred.ens24_q05_ha}–${pred.ens24_q95_ha} ha`)
          : "Not in 74-event bench";
      const kv = [
        ["Event ID", meta.event_id],
        ["Region", meta.region],
        ["First Obs", meta.first_obs_utc ? meta.first_obs_utc.replace("T", " ").slice(0, 16) : "—"],
        ["Last Obs", meta.last_obs_utc ? meta.last_obs_utc.replace("T", " ").slice(0, 16) : "—"],
        ["Location", meta.lat != null ? `${meta.lat.toFixed(4)}°, ${meta.lon.toFixed(4)}°` : "Local 32×32 grid"],
        ["Max Int_p (L2)", meta.max_int_p_kw_m != null ? `${meta.max_int_p_kw_m.toLocaleString()} kW/m` : "Not recorded"],
        ["Area (Summary)", meta.area_ha_summary != null ? `${meta.area_ha_summary.toLocaleString()} ha` : "—"],
        ["Step Area", curSt ? `${curSt.area_ha.toLocaleString()} ha` : "—"],
        ["Model Estimate", this.lastForecast && this.lastForecast.event_id === meta.event_id ? `LIVE q50=${this.lastForecast.area_q50_ha} ha` : latestModel],
        ["Completeness", `${meta.n_dated_obs}/${meta.n_obs} dated`],
        ["ERA5 Weather", meta.has_era5_wx ? "Available (retrospective)" : "Unavailable"],
      ];
      document.getElementById("ev-kv").innerHTML = kv.map(([k, v]) => `<div class="kv-k">${esc(k)}</div><div class="kv-v">${esc(v)}</div>`).join("");

      const pTag = meta.evidence_class === "RECONSTRUCTED" ? ["recon", "Recon"] : meta.evidence_class === "OBSERVED" ? ["obs", "Obs"] : ["sim", "Sim"];
      const b1 = document.getElementById("badge-cur-prov"); b1.className = `badge ${pTag[0]}`; b1.textContent = pTag[1];
      const b2 = document.getElementById("badge-all-prov"); b2.className = `badge ${pTag[0]}`; b2.textContent = pTag[1];
      document.getElementById("btn-quick-forecast").disabled = !(meta.has_era5_wx && steps.length);
      document.getElementById("dash-fcst-status").textContent = this.lastForecast && this.lastForecast.event_id === meta.event_id
        ? `Live forecast draped: q05–q95 = ${this.lastForecast.area_q05_ha}–${this.lastForecast.area_q95_ha} ha (${this.lastForecast.exec_ms} ms)`
        : meta.has_era5_wx ? "" : "Forecast button active on 74 ERA5-aligned events.";

      const note = document.getElementById("dash-region-note");
      if (meta.dataset_id === "nwe_fire_perimeters") {
        note.textContent = "NW Europe VIIRS overpass polygons (not active flaming). B0 Persistence (0.500) beats evaluated spread models overall.";
      } else if (meta.dataset_id === "pt_firesprd_v2") {
        note.textContent = "PT-FireSprd v2.0 reconstructed multi-source polygons. Historical research analysis — not live detection.";
      } else {
        note.textContent = "Synthetic Phase 5 scenario simulated by m2-physics/py/engine.py — never presented as observed.";
      }
      this._renderDonut(meta);
    },

    _renderDonut(meta) {
      const svg = document.getElementById("ev-donut");
      const leg = document.getElementById("ev-donut-legend");
      const mix = meta.source_mix || {};
      const entries = Object.entries(mix).filter(([, v]) => v > 0);
      document.getElementById("donut-title").textContent = meta.dataset_id === "phase5_synthetic" ? "Evidence Type (Simulated)" : "Observation Source Mix (Real)";
      if (!entries.length) { svg.innerHTML = ""; leg.innerHTML = `<span class="sub">No source tags</span>`; return; }
      const total = entries.reduce((a, [, v]) => a + v, 0);
      let acc = 0;
      const r = 34, cx = 50, cy = 50, circ = 2 * Math.PI * r;
      svg.innerHTML = entries.map(([k, v], i) => {
        const frac = v / total;
        const dash = frac * circ;
        const off = -acc * circ;
        acc += frac;
        return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${DONUT_COLORS[i % DONUT_COLORS.length]}" stroke-width="14" stroke-dasharray="${dash} ${circ - dash}" stroke-dashoffset="${off}" transform="rotate(-90 ${cx} ${cy})"/>`;
      }).join("") + `<text x="50" y="53" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">${total}</text>`;
      leg.innerHTML = entries.slice(0, 6).map(([k, v], i) =>
        `<div class="donut-row"><span style="display:flex;align-items:center;gap:5px;"><span class="swatch" style="background:${DONUT_COLORS[i % DONUT_COLORS.length]};"></span>${esc(k)}</span><span>${Math.round((v / total) * 100)}%</span></div>`
      ).join("");
    },

    populateDashSelector(filterVal = "all") {
      const sel = document.getElementById("dash-event-select");
      let list = this.catalog;
      if (filterVal === "pt_eval") list = this.catalog.filter((e) => e.dataset_id === "pt_firesprd_v2" && e.has_eval && e.split === "eval");
      else if (filterVal === "nwe_eval") list = this.catalog.filter((e) => e.dataset_id === "nwe_fire_perimeters" && e.has_eval);
      else if (filterVal !== "all") list = this.catalog.filter((e) => e.dataset_id === filterVal);
      sel.innerHTML = list.map((e) => `<option value="${esc(e.event_id)}">${esc(e.event_id)}${e.has_era5_wx ? " ★" : ""}</option>`).join("");
      if (list.some((e) => e.event_id === this.selectedEventId)) sel.value = this.selectedEventId;
    },

    async runForecast(opts) {
      const meta = this.getSelectedMeta();
      if (!meta || !meta.has_era5_wx || !this.currentGeo || !this.currentGeo.steps.length) return null;
      let res;
      if (this.apiMode) {
        res = await fetch("/api/forecast/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ event_id: meta.event_id, ...opts }),
        }).then((r) => r.json());
      } else {
        const s0 = this.currentGeo.steps[0];
        const wxObj = this.era5[meta.event_id];
        const allPts = this.currentGeo.steps.flatMap((st) => st.rings.flatMap((r) => r));
        const lats = allPts.map((p) => p[1]), lons = allPts.map((p) => p[0]);
        const lat0 = s0.centroid ? s0.centroid[1] : meta.lat;
        const lon0 = s0.centroid ? s0.centroid[0] : meta.lon;
        const mLat = 111132.0, mLon = 111412.0 * Math.cos((lat0 * Math.PI) / 180);
        const spanM = Math.max((Math.max(...lats) - Math.min(...lats)) * mLat, (Math.max(...lons) - Math.min(...lons)) * mLon, 1600);
        const rows = 28, cols = 28;
        const cellM = Math.max(80, Math.min(320, (spanM * 1.15) / rows));
        const { mask } = window.KAIROSEngine.rasterizeRingsToGrid(s0.rings, lon0, lat0, rows, cols, cellM);
        if (opts.model_id === "persistence_b0") {
          const a0 = mask.reduce((s, v) => s + v, 0) * (cellM * cellM / 10000);
          res = {
            event_id: meta.event_id, model_id: "persistence_b0", provenance: "RUNTIME_EXECUTED_PERSISTENCE_BASELINE",
            lon0, lat0, rows, cols, cell_m: +cellM.toFixed(1),
            burn_prob: Array.from(mask), area_q05_ha: +a0.toFixed(2), area_q50_ha: +a0.toFixed(2), area_q95_ha: +a0.toFixed(2),
            max_byram_kw_m: 0, exec_ms: 0.4, device: "browser_cpu_js",
          };
        } else {
          const wRows = wxObj.rows;
          const dtMin = 20;
          const ts0 = ((s0.t_utc || (this.currentGeo.steps.find((st) => st.t_utc) || {}).t_utc || "")).slice(0, 13);
          let startIdx = wRows.findIndex((rw) => String(rw[0]).slice(0, 13) === ts0);
          if (startIdx < 0) startIdx = Math.max(0, Math.floor(wRows.length / 2));
          const lerp = (a, b, f) => a + (b - a) * f;
          const lerpDeg = (a, b, f) => {
            const ra = (a * Math.PI) / 180, rb = (b * Math.PI) / 180;
            const s = lerp(Math.sin(ra), Math.sin(rb), f);
            const c = lerp(Math.cos(ra), Math.cos(rb), f);
            return (((Math.atan2(s, c) * 180) / Math.PI) + 360) % 360;
          };
          const baseWeather = Array.from({ length: opts.n_steps }, (_, k) => {
            // ERA5 rows are hourly; step k advances by dtMin minutes.
            const hrPos = startIdx + (k * dtMin) / 60;
            const i0 = Math.min(wRows.length - 1, Math.floor(hrPos));
            const i1 = Math.min(wRows.length - 1, i0 + 1);
            const f = hrPos - Math.floor(hrPos);
            const r0 = wRows[i0], r1 = wRows[i1];
            const ws0 = r0[1] ?? 3.5, ws1 = r1[1] ?? ws0;
            const wd0 = r0[3] ?? 90, wd1 = r1[3] ?? wd0;
            const t0 = r0[4] ?? 24, t1 = r1[4] ?? t0;
            const rh0 = r0[5] ?? 40, rh1 = r1[5] ?? rh0;
            const p0 = r0[6] ?? 0, p1 = r1[6] ?? p0;
            return {
              ws_ms: lerp(ws0, ws1, f),
              wto_deg: lerpDeg(wd0, wd1, f),
              temp_c: lerp(t0, t1, f),
              rh_pct: lerp(rh0, rh1, f),
              precip_mm: lerp(p0, p1, f),
            };
          });
          const [kRos, sig] = opts.model_id === "rothermel_ens24_pt_cal_k040" ? [0.40, 0.35] : [1.0, 0.18];
          const out = window.KAIROSEngine.runEnsembleForecast({
            rows, cols, cellM, dtMin, nSteps: opts.n_steps, initMask: mask, baseWeather,
            fuelId: 2, fuelLoad: 0.85, slopeRad: 0.05, aspRad: 0,
            rosScaleMean: kRos, rosLogSigma: sig, nMembers: opts.n_members, seed: opts.seed,
          });
          res = {
            event_id: meta.event_id, model_id: opts.model_id, lon0, lat0, rows, cols, cell_m: +cellM.toFixed(1),
            burn_prob: out.burnProb, arr_p20: out.arrP20, arr_p50: out.arrP50, arr_p80: out.arrP80,
            area_q05_ha: out.areaQ05Ha, area_q50_ha: out.areaQ50Ha, area_q95_ha: out.areaQ95Ha,
            max_byram_kw_m: out.maxByramKwM, exec_ms: out.execMs, device: out.device,
            provenance: "RUNTIME_EXECUTED_RETROSPECTIVE_ERA5",
          };
        }
      }
      this.lastForecast = res;
      if (this.map) {
        this.map.forecastGrid = res;
        this.map.requestDraw();
      }
      this.renderDashboardInspector();
      return res;
    },

    async runScenario() {
      const p = this.scenParams;
      let res;
      if (this.apiMode) {
        res = await fetch("/api/scenario/run", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p),
        }).then((r) => r.json());
      } else {
        const initMask = new Uint8Array(p.rows * p.cols);
        initMask[Math.min(p.rows - 1, p.ign_r) * p.cols + Math.min(p.cols - 1, p.ign_c)] = 1;
        const baseWeather = [{ ws_ms: p.wind_speed_ms, wto_deg: p.wind_to_deg, temp_c: p.temp_c, rh_pct: p.rh_pct, precip_mm: 0 }];
        const out = window.KAIROSEngine.runEnsembleForecast({
          rows: p.rows, cols: p.cols, cellM: p.cell_m, dtMin: p.dt_min, nSteps: p.n_steps,
          initMask, baseWeather, fuelId: p.fuel_id, fuelLoad: p.fuel_load_kgm2,
          slopeRad: (p.slope_deg * Math.PI) / 180, aspRad: (p.aspect_deg * Math.PI) / 180,
          rosScaleMean: 1.0, rosLogSigma: 0.18, nMembers: 16, seed: p.seed,
        });
        res = {
          rows: p.rows, cols: p.cols, cell_m: p.cell_m, burn_prob: out.burnProb, arr_p20: out.arrP20,
          area_q05_ha: out.areaQ05Ha, area_q50_ha: out.areaQ50Ha, area_q95_ha: out.areaQ95Ha,
          max_byram_kw_m: out.maxByramKwM, head_rate_m_min: out.headRateMMin, heading_deg: out.headingDeg,
          exec_ms: out.execMs, device: out.device, seed: p.seed, provenance: "SYNTHETIC_SIMULATION",
        };
      }
      if (!this.scenBaseline) this.scenBaseline = res;
      this.scenModified = res;
      return res;
    },

    async runPlanner() {
      let rows = 24, cols = 24, cellM = 100, burnCells = [], assets = [], arrP20 = null, maxByram = 620, lon0 = null, lat0 = null;
      const useScenario = (this.planSource === "scenario" && this.scenModified) || (this.planSource !== "forecast" && !this.lastForecast && this.scenModified);
      if (!useScenario && this.lastForecast && this.lastForecast.burn_prob) {
        rows = this.lastForecast.rows; cols = this.lastForecast.cols; cellM = this.lastForecast.cell_m;
        lon0 = this.lastForecast.lon0; lat0 = this.lastForecast.lat0;
        arrP20 = this.lastForecast.arr_p20 || null;
        maxByram = this.lastForecast.max_byram_kw_m ?? 620;
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (this.lastForecast.burn_prob[r * cols + c] >= 0.5) burnCells.push([r, c]);
        assets = [[Math.max(1, Math.floor(rows * 0.2)), Math.min(cols - 2, Math.floor(cols * 0.8))], [Math.min(rows - 2, Math.floor(rows * 0.8)), Math.min(cols - 2, Math.floor(cols * 0.82))]];
      } else if (this.scenModified) {
        rows = this.scenModified.rows; cols = this.scenModified.cols; cellM = this.scenModified.cell_m;
        arrP20 = this.scenModified.arr_p20 || null;
        maxByram = this.scenModified.max_byram_kw_m ?? 620;
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (this.scenModified.burn_prob[r * cols + c] >= 0.5) burnCells.push([r, c]);
        assets = [[Math.floor(rows * 0.25), cols - 3], [Math.floor(rows * 0.7), cols - 3]];
      } else {
        for (let r = 10; r <= 13; r++) for (let c = 6; c <= 9; c++) burnCells.push([r, c]);
        assets = [[6, 19], [16, 19]];
      }
      if (!burnCells.length) burnCells = [[Math.floor(rows / 2), Math.floor(cols / 2)]];
      const burnMask = new Uint8Array(rows * cols);
      burnCells.forEach(([r, c]) => { burnMask[r * cols + c] = 1; });
      const assetSet = new Set(assets.map(([r, c]) => `${r},${c}`));
      assets = assets.filter(([r, c]) => !burnMask[r * cols + c]);
      if (!assets.length) assets = [[1, cols - 2]];

      let res;
      if (this.apiMode) {
        res = await fetch("/api/planner/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rows, cols, burning_cells: burnCells, assets, arr_p20: arrP20, max_byram_kw_m: maxByram, cell_m: cellM, ...this.planParams }),
        }).then((r) => r.json());
      } else {
        res = window.KAIROSEngine.solveMinCutPlan({
          rows, cols, burningMask: burnMask, assets, arrP20,
          maxByramKwM: maxByram, cellM,
          safetyMarginFrac: this.planParams.safety_margin_frac,
          nCrews: this.planParams.n_crews,
          crewCapacity: this.planParams.crew_capacity,
          nEngines: this.planParams.n_engines,
          nAirDrops: this.planParams.n_air_drops,
        });
      }
      res._rows = rows; res._cols = cols; res._burnMask = burnMask; res._assets = assets;
      res.rows = rows; res.cols = cols; res.cell_m = cellM; res.lon0 = lon0; res.lat0 = lat0;
      this.lastPlan = res;
      if (this.map && lon0 != null) { this.map.planData = res; this.map.requestDraw(); }
      return res;
    },

    navigate(route) {
      if (!ROUTE_TITLES[route]) route = "dashboard";
      this.route = route;
      location.hash = `#/${route}`;
      document.getElementById("topbar-title").textContent = ROUTE_TITLES[route];
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.route === route));
      document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${route}`));
      this.renderCurrentView();
      if (route === "dashboard" && this.map) {
        requestAnimationFrame(() => { this.map._resize(); this.map.requestDraw(); });
      }
      if (route === "blackout") {
        const f = document.getElementById("frame-blackout");
        if (!f.src) f.src = "blackout.html";
      }
      if (route === "replay") {
        const f = document.getElementById("frame-replay");
        if (!f.src) f.src = "replay.html";
      }
    },

    renderCurrentView() {
      const el = document.getElementById(`view-${this.route}`);
      const V = window.KAIROSViews;
      if (this.route === "events") V.renderEvents(el, this);
      else if (this.route === "progression") V.renderProgression(el, this);
      else if (this.route === "forecast") V.renderForecast(el, this);
      else if (this.route === "scenario") V.renderScenario(el, this);
      else if (this.route === "planner") V.renderPlanner(el, this);
      else if (this.route === "performance") V.renderPerformance(el, this);
      else if (this.route === "research") V.renderResearch(el, this);
      else if (this.route === "data") V.renderData(el, this);
      else if (this.route === "registry") V.renderRegistry(el, this);
    },

    _bindShell() {
      document.getElementById("rail-toggle").addEventListener("click", () => {
        document.getElementById("nav-rail").classList.toggle("expanded");
        document.getElementById("app-shell").classList.toggle("rail-expanded");
        if (this.map) setTimeout(() => { this.map._resize(); this.map.requestDraw(); }, 180);
      });
      document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => this.navigate(b.dataset.route)));
      document.querySelectorAll("[data-jump]").forEach((b) => b.addEventListener("click", () => this.navigate(b.dataset.jump)));

      // Collapse drawers
      const vd = document.getElementById("view-dashboard");
      document.getElementById("btn-collapse-left").addEventListener("click", () => { vd.classList.add("left-collapsed"); document.getElementById("btn-show-left").hidden = false; });
      document.getElementById("btn-show-left").addEventListener("click", () => { vd.classList.remove("left-collapsed"); document.getElementById("btn-show-left").hidden = true; });
      document.getElementById("btn-collapse-right").addEventListener("click", () => { vd.classList.add("right-collapsed"); document.getElementById("btn-show-right").hidden = false; });
      document.getElementById("btn-show-right").addEventListener("click", () => { vd.classList.remove("right-collapsed"); document.getElementById("btn-show-right").hidden = true; });

      // Event selectors
      document.getElementById("dash-region-filter").addEventListener("change", (e) => { this.populateDashSelector(e.target.value); });
      document.getElementById("dash-event-select").addEventListener("change", (e) => { this.selectEvent(e.target.value, false); });
      document.getElementById("btn-quick-forecast").addEventListener("click", async () => {
        const meta = this.getSelectedMeta();
        const modelId = meta && meta.dataset_id === "nwe_fire_perimeters" ? "rothermel_ens24_raw" : "rothermel_ens24_pt_cal_k040";
        document.getElementById("dash-fcst-status").textContent = `Running ${modelId}…`;
        await this.runForecast({ model_id: modelId, n_steps: 6, n_members: 24, seed: 42 });
      });

      // Global search dropdown
      const srch = document.getElementById("global-search");
      const sdd = document.getElementById("search-dd");
      srch.addEventListener("input", () => {
        const q = srch.value.trim().toLowerCase();
        if (!q) { sdd.hidden = true; return; }
        const hits = this.catalog.filter((e) => e.event_id.toLowerCase().includes(q) || e.region.toLowerCase().includes(q) || (e.sources || "").toLowerCase().includes(q)).slice(0, 12);
        sdd.innerHTML = hits.length ? hits.map((h) => `<div class="search-opt" data-sid="${esc(h.event_id)}"><span>${esc(h.event_id)}</span><span class="badge ${h.evidence_class === "OBSERVED" ? "obs" : h.evidence_class === "RECONSTRUCTED" ? "recon" : "sim"}">${esc(h.evidence_class.slice(0, 5))}</span></div>`).join("") : `<div class="search-opt" style="color:var(--muted);">No matching events</div>`;
        sdd.hidden = false;
        sdd.querySelectorAll("[data-sid]").forEach((o) => o.addEventListener("click", () => {
          this.selectEvent(o.dataset.sid, true);
          srch.value = ""; sdd.hidden = true;
        }));
      });
      document.addEventListener("click", (ev) => { if (!ev.target.closest(".search-wrap")) sdd.hidden = true; });

      // Map controls
      const btn3d = document.getElementById("btn-map-3d");
      const btn2d = document.getElementById("btn-map-2d");
      btn3d.addEventListener("click", () => { this.map.set3D(true); btn3d.classList.add("active"); btn2d.classList.remove("active"); document.getElementById("map-chip-mode").textContent = "3D Perspective"; });
      btn2d.addEventListener("click", () => { this.map.set3D(false); btn2d.classList.add("active"); btn3d.classList.remove("active"); document.getElementById("map-chip-mode").textContent = "2D Planimetric"; });
      document.getElementById("btn-map-fit").addEventListener("click", () => this.map.fitBounds());
      document.getElementById("btn-map-zin").addEventListener("click", () => this.map.zoomBy(1.3));
      document.getElementById("btn-map-zout").addEventListener("click", () => this.map.zoomBy(1 / 1.3));

      // Basemaps & Layers
      document.querySelectorAll('input[name="basemap"]').forEach((r) => r.addEventListener("change", () => {
        if (r.checked) {
          this.map.setBasemap(r.value);
          document.getElementById("map-attrib").textContent = window.KAIROS_TILE_ATTRIB[r.value] || "";
        }
      }));
      const onlineChk = document.getElementById("chk-online-tiles");
      if (onlineChk) onlineChk.addEventListener("change", (e) => {
        this.map.allowOnlineTiles = Boolean(e.target.checked);
        this.map.requestDraw();
      });
      document.querySelectorAll("[data-layer]").forEach((chk) => chk.addEventListener("change", () => {
        this.map.layers[chk.dataset.layer] = chk.checked;
        this.map.requestDraw();
      }));
      document.getElementById("layer-opacity").addEventListener("input", (e) => {
        this.map.opacity = Number(e.target.value) / 100;
        document.getElementById("opacity-lbl").textContent = `${e.target.value}%`;
        this.map.requestDraw();
      });
      document.getElementById("terrain-exag").addEventListener("input", (e) => {
        document.getElementById("exag-lbl").textContent = `${Number(e.target.value).toFixed(1)}×`;
        this.map.setTerrainExag(e.target.value);
      });

      // Timeline playback
      const stepTo = (idx) => {
        const steps = this.currentGeo && this.currentGeo.steps ? this.currentGeo.steps : [];
        if (!steps.length) return;
        this.map.currentStepIdx = Math.max(0, Math.min(steps.length - 1, idx));
        this._syncWeatherToStep();
        this._syncTimelineUI();
        this.renderDashboardInspector();
        this.map.requestDraw();
      };
      document.getElementById("tl-slider").addEventListener("input", (e) => stepTo(Number(e.target.value)));
      document.getElementById("tl-reset").addEventListener("click", () => { this.stopPlay(); stepTo(0); });
      document.getElementById("tl-prev").addEventListener("click", () => { this.stopPlay(); stepTo(this.map.currentStepIdx - 1); });
      document.getElementById("tl-next").addEventListener("click", () => { this.stopPlay(); stepTo(this.map.currentStepIdx + 1); });
      document.getElementById("tl-play").addEventListener("click", () => {
        if (this.playTimer) { this.stopPlay(); return; }
        const steps = this.currentGeo && this.currentGeo.steps ? this.currentGeo.steps : [];
        if (steps.length < 2) return;
        document.getElementById("tl-play").textContent = "❚❚";
        this.playTimer = setInterval(() => {
          const next = (this.map.currentStepIdx + 1) % steps.length;
          stepTo(next);
        }, 700);
      });

      window.addEventListener("hashchange", () => {
        const r = (location.hash || "#/dashboard").replace(/^#\/?/, "");
        if (ROUTE_TITLES[r] && r !== this.route) this.navigate(r);
      });
    },

    async boot() {
      this._bindShell();
      document.getElementById("runtime-pill").textContent = this.apiMode ? "Runtime: FastAPI Python/NumPy" : "Runtime: Browser JS (Offline)";

      const [catRes, wxRes, prRes, p5Res, p6Res, mcRes, repCatRes] = await Promise.all([
        fetch("app_data/events_catalog.json").then((r) => r.json()),
        fetch("app_data/era5_weather.json").then((r) => r.json()),
        fetch("app_data/predictions_74.json").then((r) => r.json()),
        fetch("phase5_master_data.json").then((r) => r.json()),
        fetch("phase6_data.json").then((r) => r.json()),
        fetch("app_data/models_capability.json").then((r) => r.json()),
        fetch("app_data/reports_catalog.json").then((r) => r.json()),
      ]);
      this.catalog = catRes.events || [];
      this.era5 = wxRes;
      this.preds74 = prRes;
      this.p5Master = p5Res;
      this.phase6 = p6Res;
      this.modelsCap = mcRes;
      this.reportsCatalog = repCatRes.reports || [];

      const tip = document.getElementById("map-hover-tip");
      const toast = document.getElementById("map-toast");
      this.map = new window.KairosMap3D(document.getElementById("map-canvas"), {
        onHover: (info) => {
          if (!info) { tip.hidden = true; return; }
          tip.hidden = false;
          tip.style.left = `${Math.min(this.map.width - 250, info.sx + 14)}px`;
          tip.style.top = `${Math.max(10, info.sy - 14)}px`;
          if (info.step) {
            const s = info.step;
            tip.innerHTML = `<b>${esc(s.t_utc ? s.t_utc.replace("T", " ").slice(0, 16) + " UTC" : "UNDATED")}</b><br/>Area: ${s.area_ha} ha · Src: ${esc(s.source)}${s.ros_p_m_min != null ? `<br/>ROS_p: ${s.ros_p_m_min} m/min` : ""}${s.int_p_kw_m != null ? ` · Int_p: ${s.int_p_kw_m} kW/m` : ""}<br/><span style="color:var(--muted);">${info.lat.toFixed(4)}°, ${info.lon.toFixed(4)}°${info.elevM != null ? ` · ${info.elevM} m` : ""}</span>`;
          } else {
            tip.innerHTML = `<span style="color:var(--muted);">${info.lat.toFixed(4)}°, ${info.lon.toFixed(4)}°${info.elevM != null ? ` · ${info.elevM} m` : ""}</span>`;
          }
        },
        onTileStatus: (msg) => {
          if (!msg) { toast.hidden = true; return; }
          toast.hidden = false; toast.textContent = msg;
        },
        onDemStats: (txt) => {
          const el = document.getElementById("dem-stats-lbl");
          if (el) el.textContent = txt;
        },
      });

      this.populateDashSelector("all");
      await this.selectEvent("PT_091_CasteloBranco_04082023", false);
      const initRoute = (location.hash || "#/dashboard").replace(/^#\/?/, "");
      if (ROUTE_TITLES[initRoute] && initRoute !== "dashboard") this.navigate(initRoute);
    },
  };

  window.KAIROSApp = app;
  app.boot().catch((err) => {
    document.getElementById("ev-drawer-title").textContent = "Failed to load data";
    document.getElementById("dash-fcst-status").textContent = err.message;
    console.error(err);
  });
})();
