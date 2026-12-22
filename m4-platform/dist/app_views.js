/* KAIROS Secondary Views Renderer (app_views.js)
 * Cleanly powers Event Explorer, Progression & Replay, Forecast & Uncertainty,
 * Scenario Laboratory, Response Planner, Model Performance, Research & Validation,
 * Data & Evidence, and Model Registry using shared state + real KAIROS data/engines.
 */
(function (global) {
  "use strict";

  const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const fmt = (v, d = 2) => (v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(d));
  const evBadge = (cls) => {
    if (cls === "RECONSTRUCTED") return `<span class="badge recon">Reconstructed</span>`;
    if (cls === "OBSERVED") return `<span class="badge obs">Observed VIIRS</span>`;
    return `<span class="badge sim">Synthetic</span>`;
  };

  // Minimal safe Markdown -> HTML renderer (escapes raw HTML first!)
  function renderMarkdown(md) {
    const src = esc(md || "");
    const blocks = [];
    let html = src.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push(`<pre><code>${code}</code></pre>`);
      return `@@CODE_${idx}@@`;
    });
    const lines = html.split(/\r?\n/);
    const out = [];
    let inTbl = false, inList = false;
    const closeAll = () => {
      if (inTbl) { out.push("</tbody></table>"); inTbl = false; }
      if (inList) { out.push("</ul>"); inList = false; }
    };
    const inline = (t) => t
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*([^*\n]+)\*/g, "<i>$1</i>");
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (ln.startsWith("@@CODE_")) { closeAll(); out.push(blocks[Number(ln.slice(7, -2))]); continue; }
      if (/^#{1,3}\s+/.test(ln)) {
        closeAll();
        const lvl = ln.match(/^(#+)/)[1].length;
        out.push(`<h${lvl}>${inline(ln.slice(lvl + 1))}</h${lvl}>`);
        continue;
      }
      if (ln.trim().startsWith("|") && ln.trim().endsWith("|")) {
        const cells = ln.trim().slice(1, -1).split("|").map((c) => c.trim());
        if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
        if (!inTbl) {
          closeAll();
          inTbl = true;
          out.push(`<table><thead><tr>${cells.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>`);
        } else {
          out.push(`<tr>${cells.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`);
        }
        continue;
      }
      if (/^[-*]\s+/.test(ln)) {
        if (!inList) { closeAll(); inList = true; out.push("<ul>"); }
        out.push(`<li>${inline(ln.replace(/^[-*]\s+/, ""))}</li>`);
        continue;
      }
      closeAll();
      if (ln.trim() === "") continue;
      out.push(`<p>${inline(ln)}</p>`);
    }
    closeAll();
    return out.join("\n");
  }

  function setupCanvas(el) {
    const ctx = el.getContext("2d");
    const W = el.width, H = el.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#091118";
    ctx.fillRect(0, 0, W, H);
    return { ctx, W, H };
  }
  function drawAxes(ctx, W, H, pad, yMin, yMax, yFmt, ticks = 4) {
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    ctx.strokeStyle = "#1b2b38"; ctx.fillStyle = "#8ea5b7"; ctx.font = "9.5px sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (let i = 0; i <= ticks; i++) {
      const u = i / ticks, val = yMin + u * (yMax - yMin), y = pad.t + ph * (1 - u);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.fillText(yFmt(val), pad.l - 5, y);
    }
    ctx.strokeStyle = "#2f475b";
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
    return { pw, ph, yOf: (v) => pad.t + ph * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) };
  }

  function drawSimCanvas(canvas, rows, cols, dataArr, mode, overlay = null) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const sx = W / cols, sy = H / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const v = dataArr[i];
        let col = "#0d1822";
        if (mode === "state") {
          if (v === 1) col = "#f07b3f";
          else if (v === 2) col = "#7a3b30";
          else if (v === 3) col = "#58c9b9";
          else if (v === 4) col = "#213c54";
        } else if (mode === "prob") {
          if (v > 0.72) col = `rgba(244,128,56,${Math.min(1, 0.25 + v * 0.75)})`;
          else if (v > 0.35) col = `rgba(220,76,58,${0.25 + v * 0.7})`;
          else if (v > 0.05) col = `rgba(118,176,240,${0.25 + v * 0.7})`;
        } else if (mode === "diff") {
          if (v > 0.08) col = `rgba(236,95,84,${Math.min(0.95, v)})`;
          else if (v < -0.08) col = `rgba(88,201,185,${Math.min(0.95, -v)})`;
        }
        ctx.fillStyle = col;
        ctx.fillRect(c * sx, r * sy, Math.ceil(sx), Math.ceil(sy));
      }
    }
    if (overlay) {
      if (overlay.cutCells) {
        ctx.fillStyle = "#58c9b9";
        for (const cc of overlay.cutCells) ctx.fillRect(cc.c * sx + 1, cc.r * sy + 1, Math.max(2, sx - 2), Math.max(2, sy - 2));
      }
      if (overlay.assets) {
        ctx.fillStyle = "#b898ee";
        for (const [ar, ac] of overlay.assets) {
          const x = (ac + 0.5) * sx, y = (ar + 0.5) * sy;
          ctx.beginPath(); ctx.moveTo(x, y - 5); ctx.lineTo(x + 5, y); ctx.lineTo(x, y + 5); ctx.lineTo(x - 5, y); ctx.closePath(); ctx.fill();
        }
      }
      if (overlay.ign) {
        const [ir, ic] = overlay.ign;
        ctx.fillStyle = "#eab45b";
        ctx.beginPath(); ctx.arc((ic + 0.5) * sx, (ir + 0.5) * sy, 4.5, 0, Math.PI * 2); ctx.fill();
      }
      if (overlay.units) {
        for (const u of overlay.units) {
          const [tr, tc] = u.target_rc;
          ctx.fillStyle = "#3a89c9"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.arc((tc + 0.5) * sx, (tr + 0.5) * sy, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }
      }
    }
  }

  // -------------------- 2. Event Explorer -------------------- //
  function renderEvents(el, app) {
    const f = app.evFilter;
    const rows = app.catalog.filter((e) => {
      if (f.region !== "all" && e.dataset_id !== f.region) return false;
      if (f.evalOnly && !e.has_eval) return false;
      if (f.split !== "all" && e.split !== f.split) return false;
      if (f.q) {
        const ql = f.q.toLowerCase();
        if (!e.event_id.toLowerCase().includes(ql) && !e.display_name.toLowerCase().includes(ql) && !(e.sources || "").toLowerCase().includes(ql)) return false;
      }
      return true;
    });
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div>
          <h2>Fire Event Explorer</h2>
          <div class="sub">Real event catalog: 155 PT-FireSprd v2.0 (reconstructed) · 206 NW Europe VIIRS (observed) · 12 Phase 5 synthetic scenarios (${app.catalog.length} total)</div>
        </div>
        <div class="badge fcst">${rows.length} matching</div>
      </div>
      <div class="filter-bar">
        <input type="search" id="ex-q" placeholder="Filter ID, place, source…" value="${esc(f.q)}" style="width:220px;" />
        <select id="ex-reg">
          <option value="all" ${f.region === "all" ? "selected" : ""}>All Datasets (373)</option>
          <option value="pt_firesprd_v2" ${f.region === "pt_firesprd_v2" ? "selected" : ""}>PT-FireSprd v2.0 (155)</option>
          <option value="nwe_fire_perimeters" ${f.region === "nwe_fire_perimeters" ? "selected" : ""}>NW Europe VIIRS (206)</option>
          <option value="phase5_synthetic" ${f.region === "phase5_synthetic" ? "selected" : ""}>Phase 5 Synthetic (12)</option>
        </select>
        <select id="ex-split">
          <option value="all" ${f.split === "all" ? "selected" : ""}>All Splits</option>
          <option value="train" ${f.split === "train" ? "selected" : ""}>train</option>
          <option value="cal" ${f.split === "cal" ? "selected" : ""}>cal</option>
          <option value="eval" ${f.split === "eval" ? "selected" : ""}>eval</option>
          <option value="external_region_test" ${f.split === "external_region_test" ? "selected" : ""}>external_region_test</option>
          <option value="stress" ${f.split === "stress" ? "selected" : ""}>stress</option>
        </select>
        <label style="display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);cursor:pointer;">
          <input type="checkbox" id="ex-eval" ${f.evalOnly ? "checked" : ""} /> ERA5 / Eval aligned only
        </label>
      </div>
      <div class="card">
        <div class="card-body" style="padding:0;max-height:66vh;overflow-y:auto;">
          <table>
            <thead><tr><th>Event ID</th><th>Region</th><th>Evidence</th><th>Split</th><th>Year</th><th>Obs</th><th>Area (ha)</th><th>ERA5</th><th>Sources</th><th>Action</th></tr></thead>
            <tbody>
              ${rows.slice(0, 220).map((e) => `<tr class="clickable ${e.event_id === app.selectedEventId ? "selected" : ""}" data-evid="${esc(e.event_id)}">
                <td><code>${esc(e.event_id)}</code></td>
                <td>${esc(e.region)}</td>
                <td>${evBadge(e.evidence_class)}</td>
                <td>${esc(e.split)}</td>
                <td>${e.year ?? "—"}</td>
                <td>${e.n_dated_obs}/${e.n_obs}</td>
                <td>${e.area_ha_summary != null ? e.area_ha_summary.toLocaleString() : "—"}</td>
                <td>${e.has_era5_wx ? '<span class="badge ok">YES</span>' : "—"}</td>
                <td style="font-size:10.5px;color:var(--muted);">${esc(e.sources)}</td>
                <td><button class="teal-btn" style="padding:2px 8px;font-size:10.5px;" data-open="${esc(e.event_id)}">Open Map</button></td>
              </tr>`).join("")}
            </tbody>
          </table>
          ${rows.length > 220 ? `<div class="note-box" style="margin:8px;">Showing first 220 of ${rows.length} events — narrow filters to inspect remaining records.</div>` : ""}
          ${rows.length === 0 ? `<div class="empty-state">No events match your current filters.</div>` : ""}
        </div>
      </div>
    </div>`;
    el.querySelector("#ex-q").addEventListener("input", (e) => {
      app.evFilter.q = e.target.value;
      const pos = e.target.selectionStart;
      renderEvents(el, app);
      const qEl = el.querySelector("#ex-q");
      if (qEl) { qEl.focus(); qEl.setSelectionRange(pos, pos); }
    });
    el.querySelector("#ex-reg").addEventListener("change", (e) => { app.evFilter.region = e.target.value; renderEvents(el, app); });
    el.querySelector("#ex-split").addEventListener("change", (e) => { app.evFilter.split = e.target.value; renderEvents(el, app); });
    el.querySelector("#ex-eval").addEventListener("change", (e) => { app.evFilter.evalOnly = e.target.checked; renderEvents(el, app); });
    el.querySelectorAll("[data-evid]").forEach((tr) => tr.addEventListener("click", (ev) => {
      if (ev.target.closest("[data-open]")) return;
      app.selectEvent(tr.dataset.evid, false);
      renderEvents(el, app);
    }));
    el.querySelectorAll("[data-open]").forEach((btn) => btn.addEventListener("click", () => {
      app.selectEvent(btn.dataset.open, true);
    }));
  }

  // -------------------- 3. Fire Progression & Replay -------------------- //
  function renderProgression(el, app) {
    const meta = app.getSelectedMeta();
    const geo = app.currentGeo;
    const wx = meta ? app.era5[meta.event_id] : null;
    const pred = meta ? app.preds74[meta.event_id] : null;
    if (!meta) { el.innerHTML = `<div class="page-wrap"><div class="empty-state">Select an event first.</div></div>`; return; }
    const steps = geo && geo.steps ? geo.steps : [];
    const regionWarn = meta.dataset_id === "nwe_fire_perimeters"
      ? `<div class="note-box warn"><b>NW Europe Finding Preserved:</b> B0 Persistence (<code>0.5004</code>) outperforms all uncalibrated spread models overall on NW Europe (T1 ERA5 <code>0.4550</code>, T2b PT-cal zero-shot <code>0.4012</code>).</div>`
      : meta.dataset_id === "pt_firesprd_v2"
        ? `<div class="note-box"><b>Portugal Finding:</b> Reconstructed multi-source polygons. Phase 6 train-only <code>k_ros=0.40</code> cut locked eval median area error <code>+222.4% → +41.4%</code> (<code>ΔIoU CI95</code> crosses 0).</div>`
        : `<div class="note-box sim"><b>Synthetic Phase 5 Event:</b> Generated by <code>m2-physics/py/engine.py</code> on a 32×32 (100 m) grid.</div>`;

    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Fire Progression &amp; Replay — ${esc(meta.event_id)}</h2><div class="sub">${esc(meta.region)} · ${evBadge(meta.evidence_class)} · Native CRS: <code>${esc(meta.native_crs)}</code></div></div>
        <div style="display:flex;gap:8px;">
          <button class="teal-btn" id="pr-open-map">Open in 3D Map</button>
          <button id="pr-go-fcst">Forecast &amp; Uncertainty →</button>
        </div>
      </div>
      ${regionWarn}
      <div class="grid-4">
        <div class="kpi"><div class="k">Recorded Timesteps</div><div class="v">${steps.length}</div><div class="s">${geo && geo.subsampled ? `subsampled from ${geo.total_polygons_raw}` : "complete exported"}</div></div>
        <div class="kpi"><div class="k">Summary Area</div><div class="v">${meta.area_ha_summary != null ? meta.area_ha_summary.toLocaleString() : "—"} ha</div><div class="s">Final reported/reconstructed</div></div>
        <div class="kpi"><div class="k">First / Last Obs</div><div class="v" style="font-size:12px;">${esc((meta.first_obs_utc || "—").slice(0, 16))}</div><div class="s">→ ${esc((meta.last_obs_utc || "—").slice(0, 16))}</div></div>
        <div class="kpi"><div class="k">Missing Timestamps</div><div class="v">${meta.missing_ts_obs || 0}</div><div class="s">Never filled artificially</div></div>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-head"><h3>Burned Area Progression (Actual Exported Polygons)</h3>${evBadge(meta.evidence_class)}</div>
          <div class="card-body"><canvas id="c-pr-area" class="chart" width="600" height="220"></canvas></div>
        </div>
        <div class="card">
          <div class="card-head"><h3>Aligned ERA5 Weather (Wind Toward Convention)</h3><span class="badge fcst">${wx ? "RETROSPECTIVE ERA5" : "UNAVAILABLE"}</span></div>
          <div class="card-body"><canvas id="c-pr-wx" class="chart" width="600" height="220"></canvas></div>
        </div>
      </div>
      ${pred ? `<div class="card">
        <div class="card-head"><h3>Precomputed Model Comparison vs Persistence (Historical Evaluation)</h3><span class="badge fcst">PRECOMPUTED RETROSPECTIVE</span></div>
        <div class="card-body"><table>
          <thead><tr><th>B0 Persistence</th><th>T1 M2 (ERA5)</th><th>T1 M2 (Pers)</th><th>T2b Frozen</th><th>T2b PT-Cal (k=0.40)</th><th>T3 ConvLSTM</th><th>T4 Hybrid</th><th>Obs a0→a1 (ha)</th><th>Raw q05–q95 (ha)</th></tr></thead>
          <tbody><tr>
            <td><b>${fmt(pred.b0_soft_iou, 4)}</b></td><td>${fmt(pred.t1_era5_soft_iou, 4)}</td><td>${fmt(pred.t1_pers_soft_iou, 4)}</td>
            <td>${fmt(pred.t2b_soft_iou, 4)}</td><td><b>${fmt(pred.phase6_ros_cal ? pred.phase6_ros_cal.pred_soft_iou : null, 4)}</b></td>
            <td>${fmt(pred.t3_soft_iou, 4)}</td><td>${fmt(pred.t4_soft_iou, 4)}</td>
            <td>${fmt(pred.a0_ha, 1)} → ${fmt(pred.a1_ha, 1)}</td>
            <td>${fmt(pred.ens24_q05_ha, 1)} – ${fmt(pred.ens24_q95_ha, 1)}</td>
          </tr></tbody>
        </table></div>
      </div>` : `<div class="note-box">No precomputed ERA5 evaluation exists for this event (it is outside the 74-event ERA5-aligned benchmark).</div>`}
      <div class="card">
        <div class="card-head"><h3>Actual Observation Timestamps &amp; L2 Descriptors</h3><span class="badge der">${steps.length} steps</span></div>
        <div class="card-body" style="padding:0;max-height:280px;overflow-y:auto;">
          ${steps.length ? `<table><thead><tr><th>#</th><th>Timestamp (UTC)</th><th>Area (ha)</th><th>Source</th><th>QC</th><th>ROS_p (m/min)</th><th>Dir (°)</th><th>Int_p (kW/m)</th></tr></thead>
            <tbody>${steps.map((s, i) => `<tr><td>${i + 1}</td><td><code>${esc(s.t_utc || "UNDATED")}</code></td><td>${fmt(s.area_ha, 2)}</td><td>${esc(s.source)}</td><td>${s.qc ?? "—"}</td><td>${fmt(s.ros_p_m_min, 2)}</td><td>${fmt(s.spdir_p_deg, 1)}</td><td>${fmt(s.int_p_kw_m, 1)}</td></tr>`).join("")}</tbody></table>`
            : `<div class="empty-state">No real polygon timeline for this synthetic event. Inspect on the 3D Map or Scenario Lab.</div>`}
        </div>
      </div>
    </div>`;
    el.querySelector("#pr-open-map").addEventListener("click", () => app.navigate("dashboard"));
    el.querySelector("#pr-go-fcst").addEventListener("click", () => app.navigate("forecast"));

    // Draw area curve
    const ca = el.querySelector("#c-pr-area");
    if (steps.length > 0) {
      const { ctx, W, H } = setupCanvas(ca);
      const maxA = Math.max(10, ...steps.map((s) => s.area_ha || 0)) * 1.15;
      const pad = { l: 50, r: 16, t: 20, b: 30 };
      const { pw, yOf } = drawAxes(ctx, W, H, pad, 0, maxA, (v) => v >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${Math.round(v)}`);
      const xOf = (i) => pad.l + (steps.length === 1 ? pw / 2 : (i / (steps.length - 1)) * pw);
      ctx.strokeStyle = "#f07b3f"; ctx.lineWidth = 2.2; ctx.beginPath();
      steps.forEach((s, i) => { if (i === 0) ctx.moveTo(xOf(i), yOf(s.area_ha || 0)); else ctx.lineTo(xOf(i), yOf(s.area_ha || 0)); });
      ctx.stroke();
      steps.forEach((s, i) => {
        ctx.fillStyle = s.t_utc ? "#eab45b" : "#8ea5b7";
        ctx.beginPath(); ctx.arc(xOf(i), yOf(s.area_ha || 0), 3.2, 0, Math.PI * 2); ctx.fill();
      });
      if (pred && pred.phase6_ros_cal) {
        const ylo = yOf(pred.phase6_ros_cal.q05_ha), yhi = yOf(pred.phase6_ros_cal.q95_ha);
        ctx.fillStyle = "rgba(88,201,185,0.16)";
        ctx.fillRect(W - pad.r - 36, Math.min(ylo, yhi), 28, Math.max(2, Math.abs(yhi - ylo)));
        ctx.fillStyle = "#58c9b9"; ctx.font = "9px sans-serif"; ctx.textAlign = "right";
        ctx.fillText("P6 q05-q95", W - pad.r, 12);
      }
      ctx.fillStyle = "#8ea5b7"; ctx.font = "9.5px sans-serif"; ctx.textAlign = "left";
      ctx.fillText("Area (ha) vs recorded observation index", pad.l, 12);
    } else {
      const { ctx, W, H } = setupCanvas(ca);
      ctx.fillStyle = "#8ea5b7"; ctx.textAlign = "center"; ctx.fillText("No real polygon series (synthetic grid event).", W / 2, H / 2);
    }

    // Draw weather curve
    const cw = el.querySelector("#c-pr-wx");
    if (wx && wx.rows && wx.rows.length) {
      const { ctx, W, H } = setupCanvas(cw);
      const ws = wx.rows.map((r) => r[1] || 0);
      const rh = wx.rows.map((r) => r[5] || 0);
      const maxWs = Math.max(8, ...ws) * 1.2;
      const pad = { l: 42, r: 40, t: 20, b: 30 };
      const { pw, ph, yOf } = drawAxes(ctx, W, H, pad, 0, maxWs, (v) => `${v.toFixed(0)}m/s`);
      const xOf = (i) => pad.l + (i / Math.max(1, ws.length - 1)) * pw;
      ctx.strokeStyle = "#7ab3f2"; ctx.lineWidth = 2; ctx.beginPath();
      ws.forEach((v, i) => { if (i === 0) ctx.moveTo(xOf(i), yOf(v)); else ctx.lineTo(xOf(i), yOf(v)); });
      ctx.stroke();
      ctx.strokeStyle = "#58c9b9"; ctx.lineWidth = 1.6; ctx.beginPath();
      rh.forEach((v, i) => { const y = pad.t + ph * (1 - v / 100); if (i === 0) ctx.moveTo(xOf(i), y); else ctx.lineTo(xOf(i), y); });
      ctx.stroke();
      ctx.fillStyle = "#7ab3f2"; ctx.font = "9.5px sans-serif"; ctx.textAlign = "left";
      ctx.fillText("— Wind (m/s)", pad.l, 12);
      ctx.fillStyle = "#58c9b9"; ctx.fillText("— RH (%)", pad.l + 85, 12);
    } else {
      const { ctx, W, H } = setupCanvas(cw);
      ctx.fillStyle = "#8ea5b7"; ctx.textAlign = "center"; ctx.fillText("No ERA5 archive weather for this event.", W / 2, H / 2);
    }
  }

  // -------------------- 4. Forecast & Uncertainty -------------------- //
  function renderForecast(el, app) {
    const meta = app.getSelectedMeta();
    const canRun = meta && meta.has_era5_wx && app.currentGeo && app.currentGeo.steps && app.currentGeo.steps.length;
    const lastF = app.lastForecast && meta && app.lastForecast.event_id === meta.event_id ? app.lastForecast : null;
    const pred = meta ? app.preds74[meta.event_id] : null;

    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Forecast &amp; Uncertainty Studio</h2><div class="sub">Execute actual Rothermel-matched spread ensembles against real initial perimeters &amp; retrospective ERA5 weather</div></div>
        <span class="badge ${app.apiMode ? "ok" : "fcst"}">${app.apiMode ? "Runtime: FastAPI Python/NumPy" : "Runtime: Browser JS Engine"}</span>
      </div>
      <div class="grid-sidebar">
        <div class="card">
          <div class="card-head"><h3>Forecast Controls</h3></div>
          <div class="card-body">
            <div class="ctrl-field">Selected Event<div style="color:var(--text);font-weight:700;"><code>${esc(meta ? meta.event_id : "—")}</code></div></div>
            <div class="ctrl-field">Model Selection
              <select id="fc-model">
                <option value="rothermel_ens24_pt_cal_k040">Rothermel Ens24 (PT-Cal k=0.40, σ=0.35)</option>
                <option value="rothermel_ens24_frozen_k1">Rothermel Ens24 (Frozen k=1.00, σ=0.18)</option>
                <option value="persistence_b0">B0 Persistence Baseline</option>
              </select>
            </div>
            <div class="ctrl-field">Forecast Steps (20 min/step) <span class="val" id="fc-steps-v">6 steps (2 h)</span>
              <input type="range" id="fc-steps" min="2" max="18" value="6" />
            </div>
            <div class="ctrl-field">Ensemble Members <span class="val" id="fc-mem-v">24</span>
              <input type="range" id="fc-mem" min="8" max="36" step="4" value="24" />
            </div>
            <div class="ctrl-field">Deterministic Seed <input type="number" id="fc-seed" value="42" /></div>
            <button class="primary" id="fc-run" ${canRun ? "" : "disabled"}>▶ RUN FORECAST</button>
            ${!canRun ? `<div class="note-box warn">Select one of the 74 ERA5-aligned Portugal or NW Europe events (via Event Explorer or Dashboard) to execute a real-data forecast.</div>` : ""}
            <div id="fc-msg" style="font-size:11px;color:var(--teal);"></div>
            <hr style="border:0;border-top:1px solid var(--line);" />
            <div class="note-box" style="font-size:10.5px;"><b>Unavailable Online:</b> Phase 5 ConvLSTM (<code>.pt</code>) &amp; Phase 4 SegFormer checkpoints are git-ignored and excluded from static deployment. Precomputed T3/T4 metrics are shown where available.</div>
          </div>
        </div>
        <div style="display:grid;gap:14px;">
          <div class="grid-4">
            <div class="kpi"><div class="k">Burn Area q50</div><div class="v">${lastF ? `${lastF.area_q50_ha} ha` : "—"}</div><div class="s">Runtime output</div></div>
            <div class="kpi"><div class="k">q05 – q95 Interval</div><div class="v" style="font-size:14px;">${lastF ? `${lastF.area_q05_ha}–${lastF.area_q95_ha}` : "—"}</div><div class="s">ha (raw ensemble)</div></div>
            <div class="kpi"><div class="k">Max Byram Intensity</div><div class="v">${lastF ? `${lastF.max_byram_kw_m} kW/m` : "—"}</div><div class="s">Model-derived [VERIFY]</div></div>
            <div class="kpi"><div class="k">Exec / Device</div><div class="v" style="font-size:14px;">${lastF ? `${lastF.exec_ms} ms` : "—"}</div><div class="s">${lastF ? esc(lastF.device) : "Not run yet"}</div></div>
          </div>
          <div class="grid-2">
            <div class="card">
              <div class="card-head"><h3>Burn Probability Field (Runtime Execution)</h3><span class="badge fcst">${lastF ? esc(lastF.provenance) : "AWAITING RUN"}</span></div>
              <div class="card-body"><canvas id="c-fc-prob" class="sim-grid" width="320" height="320"></canvas></div>
            </div>
            <div class="card">
              <div class="card-head"><h3>Historical Precomputed Evaluation (Benchmark)</h3><span class="badge der">PRECOMPUTED</span></div>
              <div class="card-body">
                ${pred ? `<div class="kv-grid">
                  <div class="kv-k">B0 Persistence</div><div class="kv-v">${fmt(pred.b0_soft_iou, 4)}</div>
                  <div class="kv-k">T1 M2 (ERA5)</div><div class="kv-v">${fmt(pred.t1_era5_soft_iou, 4)}</div>
                  <div class="kv-k">T2b Frozen</div><div class="kv-v">${fmt(pred.t2b_soft_iou, 4)} (err ${pred.t2b_area_err != null ? (pred.t2b_area_err * 100).toFixed(0) + "%" : "—"})</div>
                  <div class="kv-k">T2b PT-Cal k=0.40</div><div class="kv-v">${pred.phase6_ros_cal ? `${fmt(pred.phase6_ros_cal.pred_soft_iou, 4)} (err ${(pred.phase6_ros_cal.area_rel_err * 100).toFixed(0)}%)` : "—"}</div>
                  <div class="kv-k">T3 ConvLSTM</div><div class="kv-v">${fmt(pred.t3_soft_iou, 4)} (precomputed 0-shot)</div>
                  <div class="kv-k">T4 Hybrid</div><div class="kv-v">${fmt(pred.t4_soft_iou, 4)} (precomputed 0-shot)</div>
                  <div class="kv-k">Raw Ens24 q05–q95</div><div class="kv-v">${fmt(pred.ens24_q05_ha, 1)} – ${fmt(pred.ens24_q95_ha, 1)} ha</div>
                  <div class="kv-k">Observed a0 → a1</div><div class="kv-v">${fmt(pred.a0_ha, 1)} → ${fmt(pred.a1_ha, 1)} ha</div>
                </div>
                <button class="teal-btn" id="fc-send-plan">Send Forecast to Response Planner →</button>`
                : `<div class="empty-state">No precomputed benchmark metrics for this event.</div>`}
                <button id="fc-view-3d">View Forecast Draped on 3D Map</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>`;
    const stEl = el.querySelector("#fc-steps");
    const mEl = el.querySelector("#fc-mem");
    stEl.addEventListener("input", () => { el.querySelector("#fc-steps-v").textContent = `${stEl.value} steps (${(stEl.value * 20 / 60).toFixed(1)} h)`; });
    mEl.addEventListener("input", () => { el.querySelector("#fc-mem-v").textContent = mEl.value; });
    el.querySelector("#fc-view-3d").addEventListener("click", () => app.navigate("dashboard"));
    const sp = el.querySelector("#fc-send-plan");
    if (sp) sp.addEventListener("click", () => { app.planSource = "forecast"; app.navigate("planner"); });
    // Restore saved forecast parameters so running doesn't reset the form.
    if (app.fcParams) {
      if (app.fcParams.model_id && el.querySelector("#fc-model")) el.querySelector("#fc-model").value = app.fcParams.model_id;
      if (app.fcParams.n_steps != null) { stEl.value = app.fcParams.n_steps; el.querySelector("#fc-steps-v").textContent = `${stEl.value} steps (${(stEl.value * 20 / 60).toFixed(1)} h)`; }
      if (app.fcParams.n_members != null) { mEl.value = app.fcParams.n_members; el.querySelector("#fc-mem-v").textContent = mEl.value; }
      if (app.fcParams.seed != null && el.querySelector("#fc-seed")) el.querySelector("#fc-seed").value = app.fcParams.seed;
    }
    el.querySelector("#fc-run").addEventListener("click", async () => {
      const msg = el.querySelector("#fc-msg");
      msg.textContent = "Executing spread ensemble…";
      app.fcParams = {
        model_id: el.querySelector("#fc-model").value,
        n_steps: Number(stEl.value),
        n_members: Number(mEl.value),
        seed: el.querySelector("#fc-seed").value === "" ? 42 : Number(el.querySelector("#fc-seed").value),
      };
      await app.runForecast(app.fcParams);
      renderForecast(el, app);
    });
    const cp = el.querySelector("#c-fc-prob");
    if (lastF && lastF.burn_prob) drawSimCanvas(cp, lastF.rows, lastF.cols, lastF.burn_prob, "prob");
    else { const { ctx, W, H } = setupCanvas(cp); ctx.fillStyle = "#8ea5b7"; ctx.textAlign = "center"; ctx.fillText("Click RUN FORECAST to compute probability field.", W / 2, H / 2); }
  }

  // -------------------- 5. Scenario Laboratory -------------------- //
  function renderScenario(el, app) {
    const p = app.scenParams;
    const baseR = app.scenBaseline;
    const modR = app.scenModified;
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Scenario Laboratory <span class="badge sim">SYNTHETIC SIMULATION</span></h2><div class="sub">Real Rothermel 16-neighbor simulation engine — compare baseline vs modified wildfire conditions (never presented as real-event observation)</div></div>
        <div style="display:flex;gap:8px;">
          <button id="sc-set-base" ${modR ? "" : "disabled"}>Lock Current as Baseline</button>
          <button class="teal-btn" id="sc-to-plan" ${modR ? "" : "disabled"}>Plan Response on Scenario →</button>
        </div>
      </div>
      <div class="grid-sidebar">
        <div class="card">
          <div class="card-head"><h3>Supported Physics Parameters</h3></div>
          <div class="card-body">
            <div class="ctrl-field">Wind Speed (m/s) <span class="val" id="sv-ws">${p.wind_speed_ms}</span><input type="range" id="sc-ws" min="0" max="20" step="0.5" value="${p.wind_speed_ms}" /></div>
            <div class="ctrl-field">Wind Toward Dir (°) <span class="val" id="sv-wd">${p.wind_to_deg}</span><input type="range" id="sc-wd" min="0" max="360" step="5" value="${p.wind_to_deg}" /></div>
            <div class="ctrl-field">Temperature (°C) <span class="val" id="sv-tp">${p.temp_c}</span><input type="range" id="sc-tp" min="5" max="46" step="1" value="${p.temp_c}" /></div>
            <div class="ctrl-field">Relative Humidity (%) <span class="val" id="sv-rh">${p.rh_pct}</span><input type="range" id="sc-rh" min="8" max="90" step="1" value="${p.rh_pct}" /></div>
            <div class="ctrl-field">Fuel Model
              <select id="sc-fuel">
                <option value="1" ${p.fuel_id === 1 ? "selected" : ""}>1 — Short Grass</option>
                <option value="2" ${p.fuel_id === 2 ? "selected" : ""}>2 — Shrub / Brush</option>
                <option value="3" ${p.fuel_id === 3 ? "selected" : ""}>3 — Timber Litter</option>
              </select>
            </div>
            <div class="ctrl-field">Fuel Load (kg/m²) <span class="val" id="sv-fl">${p.fuel_load_kgm2}</span><input type="range" id="sc-fl" min="0.15" max="2.5" step="0.05" value="${p.fuel_load_kgm2}" /></div>
            <div class="ctrl-field">Slope (°) <span class="val" id="sv-slp">${p.slope_deg}</span><input type="range" id="sc-slp" min="0" max="35" step="1" value="${p.slope_deg}" /></div>
            <div class="ctrl-field">Duration (steps × 10 min) <span class="val" id="sv-dur">${p.n_steps} (${p.n_steps * 10} min)</span><input type="range" id="sc-dur" min="4" max="20" step="1" value="${p.n_steps}" /></div>
            <div class="ctrl-field">Reproducibility Seed <input type="number" id="sc-seed" value="${p.seed}" /></div>
            <button class="primary" id="sc-run">▶ RUN SCENARIO</button>
            <div id="sc-msg" style="font-size:10.5px;color:var(--teal);"></div>
          </div>
        </div>
        <div style="display:grid;gap:14px;">
          <div class="grid-4">
            <div class="kpi"><div class="k">Simulated Burn Area q50</div><div class="v">${modR ? `${modR.area_q50_ha} ha` : "—"}</div><div class="s">${baseR && modR ? `Δ ${(modR.area_q50_ha - baseR.area_q50_ha) >= 0 ? "+" : ""}${(modR.area_q50_ha - baseR.area_q50_ha).toFixed(2)} ha vs base` : "q05–q95 shown below"}</div></div>
            <div class="kpi"><div class="k">Uncertainty Range</div><div class="v" style="font-size:14px;">${modR ? `${modR.area_q05_ha}–${modR.area_q95_ha} ha` : "—"}</div><div class="s">16-member weather ensemble</div></div>
            <div class="kpi"><div class="k">Head Rate / Heading</div><div class="v" style="font-size:14px;">${modR ? `${modR.head_rate_m_min} m/m` : "—"}</div><div class="s">${modR && modR.heading_deg != null ? `toward ${modR.heading_deg}°` : "isotropic"}</div></div>
            <div class="kpi"><div class="k">Max Byram / Exec</div><div class="v" style="font-size:14px;">${modR ? `${modR.max_byram_kw_m} kW/m` : "—"}</div><div class="s">${modR ? `${modR.exec_ms} ms · seed ${modR.seed}` : "not run"}</div></div>
          </div>
          <div class="grid-3">
            <div class="card"><div class="card-head"><h3>Baseline Run</h3><span class="badge sim">BASE</span></div><div class="card-body"><canvas id="c-sc-base" class="sim-grid" width="256" height="256"></canvas><div style="font-size:10.5px;color:var(--muted);">${baseR ? `q50=${baseR.area_q50_ha} ha · ${baseR.head_rate_m_min} m/min` : "Run once to auto-set baseline"}</div></div></div>
            <div class="card"><div class="card-head"><h3>Modified Scenario</h3><span class="badge sim">MODIFIED</span></div><div class="card-body"><canvas id="c-sc-mod" class="sim-grid" width="256" height="256"></canvas><div style="font-size:10.5px;color:var(--muted);">${modR ? `q50=${modR.area_q50_ha} ha · ${modR.head_rate_m_min} m/min` : "Adjust sliders and click RUN"}</div></div></div>
            <div class="card"><div class="card-head"><h3>Δ Probability (Mod − Base)</h3><span class="badge der">DELTA</span></div><div class="card-body"><canvas id="c-sc-diff" class="sim-grid" width="256" height="256"></canvas><div style="font-size:10.5px;color:var(--muted);">Red = higher burn prob · Teal = lower</div></div></div>
          </div>
        </div>
      </div>
    </div>`;

    const bindRange = (id, vid, key, suffix = "") => {
      const inp = el.querySelector(id);
      inp.addEventListener("input", () => {
        p[key] = Number(inp.value);
        el.querySelector(vid).textContent = key === "n_steps" ? `${p[key]} (${p[key] * 10} min)` : `${p[key]}${suffix}`;
      });
    };
    bindRange("#sc-ws", "#sv-ws", "wind_speed_ms");
    bindRange("#sc-wd", "#sv-wd", "wind_to_deg");
    bindRange("#sc-tp", "#sv-tp", "temp_c");
    bindRange("#sc-rh", "#sv-rh", "rh_pct");
    bindRange("#sc-fl", "#sv-fl", "fuel_load_kgm2");
    bindRange("#sc-slp", "#sv-slp", "slope_deg");
    bindRange("#sc-dur", "#sv-dur", "n_steps");
    el.querySelector("#sc-fuel").addEventListener("change", (e) => { p.fuel_id = Number(e.target.value); });
    el.querySelector("#sc-seed").addEventListener("change", (e) => { p.seed = Number(e.target.value || 2026); });
    el.querySelector("#sc-run").addEventListener("click", async () => {
      el.querySelector("#sc-msg").textContent = "Running physics simulation…";
      await app.runScenario();
      renderScenario(el, app);
    });
    el.querySelector("#sc-set-base").addEventListener("click", () => { if (app.scenModified) { app.scenBaseline = app.scenModified; renderScenario(el, app); } });
    el.querySelector("#sc-to-plan").addEventListener("click", () => { app.planSource = "scenario"; app.navigate("planner"); });

    if (baseR) drawSimCanvas(el.querySelector("#c-sc-base"), baseR.rows, baseR.cols, baseR.burn_prob, "prob", { ign: [p.ign_r, p.ign_c] });
    if (modR) drawSimCanvas(el.querySelector("#c-sc-mod"), modR.rows, modR.cols, modR.burn_prob, "prob", { ign: [p.ign_r, p.ign_c] });
    if (baseR && modR && baseR.burn_prob.length === modR.burn_prob.length) {
      const diff = modR.burn_prob.map((v, i) => v - baseR.burn_prob[i]);
      drawSimCanvas(el.querySelector("#c-sc-diff"), modR.rows, modR.cols, diff, "diff");
    }
  }

  // -------------------- 6. Response Planner -------------------- //
  function renderPlanner(el, app) {
    const plan = app.lastPlan;
    const pl = app.planParams;
    const useScenSrc = (app.planSource === "scenario" && app.scenModified) || (app.planSource !== "forecast" && !app.lastForecast && app.scenModified);
    const srcInfo = useScenSrc
      ? `Scenario Lab (seed ${app.scenModified.seed})`
      : app.lastForecast
        ? `Forecast (${app.lastForecast.event_id})`
        : "Default 24×24 Demo Fire";
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Response Planner <span class="badge sim">RESEARCH SIMULATION — NOT LIVE DISPATCH</span></h2><div class="sub">Primal node-split s-t vertex-cut bottleneck solver + M3 Byram intensity safety gates + unit assignments</div></div>
        <span class="badge der">Source: ${esc(srcInfo)}</span>
      </div>
      <div class="note-box warn">All recommendations are <b>simulated research plans</b> using encoded M3 thresholds (<code>Byram [VERIFY] 346 / 1730 kW/m</code>). Never use for live emergency dispatch.</div>
      <div class="grid-sidebar">
        <div class="card">
          <div class="card-head"><h3>Resources &amp; Safety Margin</h3></div>
          <div class="card-body">
            <div class="ctrl-field">Hand Crews <span class="val" id="pv-cr">${pl.n_crews}</span><input type="range" id="pl-cr" min="1" max="8" value="${pl.n_crews}" /></div>
            <div class="ctrl-field">Cells / Crew Capacity <span class="val" id="pv-cap">${pl.crew_capacity}</span><input type="range" id="pl-cap" min="4" max="20" value="${pl.crew_capacity}" /></div>
            <div class="ctrl-field">Engines <span class="val" id="pv-eng">${pl.n_engines}</span><input type="range" id="pl-eng" min="0" max="5" value="${pl.n_engines}" /></div>
            <div class="ctrl-field">Aerial Drops <span class="val" id="pv-air">${pl.n_air_drops}</span><input type="range" id="pl-air" min="0" max="4" value="${pl.n_air_drops}" /></div>
            <div class="ctrl-field">Safety Margin Fraction <span class="val" id="pv-sm">${Math.round(pl.safety_margin_frac * 100)}%</span><input type="range" id="pl-sm" min="0" max="75" value="${Math.round(pl.safety_margin_frac * 100)}" /></div>
            <button class="primary" id="pl-run">▶ EXECUTE MIN-CUT PLANNER</button>
            <div style="font-size:10.5px;color:var(--muted);">Solver: ${app.apiMode ? "<code>scipy.sparse.csgraph.maximum_flow</code> (primal s-t vertex-cut)" : "<code>app_engine.js</code> Dinic max-flow (primal s-t vertex-cut)"} — <code>witness-cut</code> requires Linux/cargo build.</div>
          </div>
        </div>
        <div style="display:grid;gap:14px;">
          <div class="grid-4">
            <div class="kpi"><div class="k">Byram Safety Regime</div><div class="v" style="color:${plan && plan.byram_regime === "extreme" ? "var(--red)" : plan && plan.byram_regime === "moderate" ? "var(--amber)" : "var(--green)"};">${plan ? esc(plan.byram_regime.toUpperCase()) : "—"}</div><div class="s">${plan ? `${plan.max_byram_kw_m} kW/m` : "awaiting run"}</div></div>
            <div class="kpi"><div class="k">Min-Cut Bottleneck</div><div class="v">${plan ? `${plan.allocated_cells}/${plan.min_cut_size}` : "—"}</div><div class="s">${plan ? `${plan.line_km} km · gap ${plan.unallocated_gap_cells}` : "cells"}</div></div>
            <div class="kpi"><div class="k">Protected Assets Est.</div><div class="v">${plan ? `${plan.assets_protected_est}/${plan.assets_total}` : "—"}</div><div class="s">Simulated objective</div></div>
            <div class="kpi"><div class="k">Expected Loss J</div><div class="v">${plan ? plan.expected_loss_J : "—"}</div><div class="s">${plan ? `${plan.exec_ms} ms · ${esc(plan.solver)}` : "lower better"}</div></div>
          </div>
          <div class="grid-2">
            <div class="card">
              <div class="card-head"><h3>Bottleneck Cut, Protected Assets &amp; Unit Assignments</h3><span class="badge sim">SIMULATED</span></div>
              <div class="card-body"><canvas id="c-pl-grid" class="sim-grid" width="320" height="320"></canvas>
                <div style="font-size:10.5px;color:var(--muted);">Orange = burning · Teal = min-cut containment line · Purple ◆ = protected assets · Blue ● = unit targets</div>
              </div>
            </div>
            <div class="card">
              <div class="card-head"><h3>Unit Assignments &amp; Safety Rationale</h3><span class="badge ok">${plan ? esc(plan.allowed_tactics.join(", ")) : "READY"}</span></div>
              <div class="card-body" style="max-height:360px;overflow-y:auto;">
                ${plan ? `<table><thead><tr><th>Unit</th><th>Type</th><th>Action</th><th>Cells</th><th>Safety</th><th>Rationale</th></tr></thead>
                  <tbody>${plan.units.map((u) => `<tr><td><b>${esc(u.unit_id)}</b></td><td>${esc(u.unit_type)}</td><td><code>${esc(u.action)}</code></td><td>${u.cells.length}</td><td>${u.safety_ok ? '<span class="badge ok">OK</span>' : '<span class="badge warn">GATED</span>'}</td><td style="font-size:10.5px;">${esc(u.rationale)}</td></tr>`).join("")}</tbody></table>`
                  : `<div class="empty-state">Configure resources and click EXECUTE MIN-CUT PLANNER to compute bottleneck containment &amp; unit assignments.</div>`}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>`;

    const bind = (id, vid, key, pct = false) => {
      const inp = el.querySelector(id);
      inp.addEventListener("input", () => {
        pl[key] = pct ? Number(inp.value) / 100 : Number(inp.value);
        el.querySelector(vid).textContent = pct ? `${inp.value}%` : String(pl[key]);
      });
    };
    bind("#pl-cr", "#pv-cr", "n_crews");
    bind("#pl-cap", "#pv-cap", "crew_capacity");
    bind("#pl-eng", "#pv-eng", "n_engines");
    bind("#pl-air", "#pv-air", "n_air_drops");
    bind("#pl-sm", "#pv-sm", "safety_margin_frac", true);
    el.querySelector("#pl-run").addEventListener("click", async () => {
      await app.runPlanner();
      renderPlanner(el, app);
    });
    const cg = el.querySelector("#c-pl-grid");
    if (plan) {
      drawSimCanvas(cg, plan._rows, plan._cols, plan._burnMask, "state", {
        cutCells: plan.cut_cells, assets: plan._assets, units: plan.units,
      });
    } else {
      const { ctx, W, H } = setupCanvas(cg);
      ctx.fillStyle = "#8ea5b7"; ctx.textAlign = "center"; ctx.fillText("Click EXECUTE MIN-CUT PLANNER.", W / 2, H / 2);
    }
  }

  // -------------------- 7. Model Performance (Phase 6) -------------------- //
  function renderPerformance(el, app) {
    const p6 = app.phase6;
    if (!p6) { el.innerHTML = `<div class="page-wrap"><div class="empty-state">Phase 6 metrics bundle missing.</div></div>`; return; }
    const g6 = p6.g6_gpu;
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Model Performance &amp; Scientific Generalisation</h2><div class="sub">Phase 5.2 frozen baselines + Phase 6 recovery, conformal calibration, cross-region shift, Track B PF ablation &amp; GPU audit</div></div>
        <button class="teal-btn" id="mp-open-reports">Open Full Reports →</button>
      </div>
      <div class="grid-4" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr));">
        ${Object.entries(p6.gates).map(([k, v]) => `<div class="kpi"><div class="k">${esc(k.replace(/_/g, " "))}</div><div class="v"><span class="badge ${v.verdict === "PASS" ? "ok" : "warn"}">${esc(v.verdict)}</span></div></div>`).join("")}
      </div>
      <div class="note-box warn"><b>Negative Findings Preserved:</b> (1) NW Europe <code>B0 Persistence (0.5004)</code> beats every model overall. (2) Zero-shot cross-region transfer fails both ways (<code>PT→NWE R²=-2.49</code>, <code>NWE→PT R²=-1.20</code>). (3) PT eval <code>Δ Soft IoU=+0.0106</code> CI95 crosses 0. (4) <code>gpu_training_verified=false</code> (${esc(g6.execution_mode_label)}).</div>
      <div class="grid-2">
        <div class="card"><div class="card-head"><h3>PT Locked Eval (n=24) — Soft IoU vs B0</h3><span class="badge recon">RECON</span></div><div class="card-body"><canvas id="mp-pt" class="chart" width="540" height="220"></canvas></div></div>
        <div class="card"><div class="card-head"><h3>NW Europe External (n=24) — Soft IoU vs B0</h3><span class="badge obs">OBS VIIRS</span></div><div class="card-body"><canvas id="mp-nwe" class="chart" width="540" height="220"></canvas></div></div>
      </div>
      <div class="grid-2">
        <div class="card"><div class="card-head"><h3>PT Calibration &amp; Conformal Coverage vs 90% Target</h3><span class="badge der">CONFORMAL</span></div><div class="card-body"><canvas id="mp-unc" class="chart" width="540" height="220"></canvas></div></div>
        <div class="card"><div class="card-head"><h3>Cross-Region Transfer MAE (↓ better)</h3><span class="badge warn">SHIFTED</span></div><div class="card-body"><canvas id="mp-xfer" class="chart" width="540" height="220"></canvas></div></div>
      </div>
      <div class="grid-2">
        <div class="card"><div class="card-head"><h3>PT ↔ NWE Feature Distribution Shift (SMD / KS)</h3></div><div class="card-body"><table><thead><tr><th>Feature</th><th>PT Mean</th><th>NWE Mean</th><th>SMD</th><th>KS</th></tr></thead><tbody>${Object.entries(p6.g4_transfer.feature_distribution_shift).map(([f, d]) => `<tr><td><code>${esc(f)}</code></td><td>${d.pt_mean.toFixed(2)}</td><td>${d.nwe_mean.toFixed(2)}</td><td style="color:${Math.abs(d.smd_pt_minus_nwe) >= 1 ? "var(--red)" : "var(--amber)"};font-weight:700;">${d.smd_pt_minus_nwe >= 0 ? "+" : ""}${d.smd_pt_minus_nwe.toFixed(3)}</td><td>${d.ks_stat.toFixed(3)}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="card"><div class="card-head"><h3>Track B PF Recovery (Python Mirror, 96/arm)</h3><span class="badge sim">SIMULATED</span></div><div class="card-body"><table><thead><tr><th>Arm</th><th>IoU</th><th>Arr MAE</th><th>Missed</th><th>ESS_min</th><th>Low ESS</th><th>Div</th></tr></thead><tbody>${p6.g5_pf.map((a) => `<tr><td><code>${esc(a.arm)}</code></td><td>${a.active_iou_mean.toFixed(3)}</td><td>${a.arrival_mae_min_mean.toFixed(2)}</td><td>${(a.arrival_missed_frac_mean * 100).toFixed(1)}%</td><td>${a.ess_min_frac_mean.toFixed(3)}</td><td>${a.low_ess_runs_lt_0_1}/96</td><td>${a.diversity_unique_frac_mean.toFixed(3)}</td></tr>`).join("")}</tbody></table></div></div>
      </div>
      <div class="card"><div class="card-head"><h3>GPU Execution &amp; PyTorch Build Audit (G6)</h3><span class="badge sim">PARTIAL</span></div><div class="card-body"><div class="sub">Hardware: <b>${esc(g6.hardware.name)}</b> (Driver ${esc(g6.hardware.driver)}, CUDA UMD ${esc(g6.hardware.cuda_umd)}, ${g6.hardware.vram_total_mib} MiB VRAM, ${g6.hardware.vram_free_mib} MiB free) · Global PyTorch: <code>${esc(g6.global_torch_version)}</code> (<code>cuda_available=${g6.torch_cuda_available}</code>) · Compatible wheel probed: <code>${esc(g6.compatible_wheel_probed.package)}</code> (${g6.compatible_wheel_probed.size_mib} MiB, installed=<code>${g6.compatible_wheel_probed.installed}</code>) · <b>gpu_inference_verified=${g6.gpu_inference_verified}, gpu_training_verified=${g6.gpu_training_verified}</b>.</div></div></div>
    </div>`;
    el.querySelector("#mp-open-reports").addEventListener("click", () => app.navigate("research"));

    // Draw 4 summary bar charts cleanly
    const drawBars = (id, items, yMax, refLine = null, title = "") => {
      const { ctx, W, H } = setupCanvas(el.querySelector(id));
      const pad = { l: 40, r: 14, t: 24, b: 44 };
      const { pw, yOf } = drawAxes(ctx, W, H, pad, 0, yMax, (v) => v.toFixed(2));
      const bw = Math.min(48, (pw / items.length) * 0.58);
      items.forEach((it, i) => {
        const cx = pad.l + (i + 0.5) * (pw / items.length);
        ctx.fillStyle = it.col;
        ctx.fillRect(cx - bw / 2, yOf(it.v), bw, yOf(0) - yOf(it.v));
        ctx.fillStyle = "#e6edf3"; ctx.font = "bold 9.5px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
        ctx.fillText(it.v.toFixed(3), cx, yOf(it.v) - 2);
        ctx.fillStyle = "#8ea5b7"; ctx.font = "8.8px sans-serif"; ctx.textBaseline = "top";
        it.lbl.split("\n").forEach((ln, li) => ctx.fillText(ln, cx, H - pad.b + 6 + li * 11));
      });
      if (refLine != null) {
        const y = yOf(refLine.v);
        ctx.strokeStyle = refLine.col; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = refLine.col; ctx.font = "9px sans-serif"; ctx.textAlign = "left"; ctx.fillText(refLine.lbl, pad.l + 4, y - 3);
      }
      ctx.fillStyle = "#8ea5b7"; ctx.font = "9.5px sans-serif"; ctx.textAlign = "left"; ctx.fillText(title, pad.l, 5);
    };
    const g1 = p6.g1_repro.cohorts.pt_eval_2023_2024;
    drawBars("#mp-pt", [
      { lbl: "B0", v: g1.b0, col: "#eab45b" },
      { lbl: "T1 ERA5", v: g1.t1_era5, col: "#7ab3f2" },
      { lbl: "T2b Frz", v: p6.g2_pt.pt_eval_baseline_frozen.soft_iou_mean, col: "#ec5f54" },
      { lbl: "T2b k=0.4", v: p6.g2_pt.pt_eval_ros_calibrated_raw_ens.soft_iou_mean, col: "#58c9b9" },
    ], 0.30, null, "med err +222% → +41% (ΔIoU CI95 crosses 0)");
    const t = p6.g3_nwe.nwe_p52_all_tracks;
    drawBars("#mp-nwe", [
      { lbl: "B0", v: t.b0, col: "#eab45b" },
      { lbl: "T1 ERA5", v: t.t1_era5, col: "#7ab3f2" },
      { lbl: "T2b Frz", v: t.t2b, col: "#ec5f54" },
      { lbl: "T2b Cal", v: p6.g3_nwe.nwe_pt_ros_cal_zeroshot.soft_iou_mean, col: "#58c9b9" },
      { lbl: "T3 DL", v: t.t3, col: "#b898ee" },
      { lbl: "T4 Hyb", v: t.t4, col: "#e28eb9" },
    ], 0.60, { v: t.b0, col: "#eab45b", lbl: "B0 wins overall" }, "T1 > B0 on growth > 1.5×");
    const tr = p6.g2_pt.conformal_on_ros_cal_trcal26;
    const rawW = p6.g2_pt.pt_eval_baseline_frozen.mean_width_ha;
    const calW = p6.g2_pt.pt_eval_ros_calibrated_raw_ens.mean_width_ha;
    const symW = tr.symmetric_split_conformal.mean_width_ha;
    const bcW = tr.bias_centered_split_conformal.mean_width_ha;
    const piW = tr.empirical_asymmetric_plugin.mean_width_ha;
    const fmtW = (obj, w) => (w != null ? `${Math.round(w)}ha` : (obj && obj.finite_valid === false ? "inf" : "n/a"));
    drawBars("#mp-unc", [
      { lbl: `Raw\n${rawW != null ? Math.round(rawW) + "ha" : "—"}`, v: p6.g2_pt.pt_eval_baseline_frozen.cov90_raw, col: "#ec5f54" },
      { lbl: `Cal Ens\n${calW != null ? Math.round(calW) + "ha" : "—"}`, v: p6.g2_pt.pt_eval_ros_calibrated_raw_ens.cov90_raw, col: "#eab45b" },
      { lbl: `Sym†\n${fmtW(tr.symmetric_split_conformal, symW)}`, v: tr.symmetric_split_conformal.cov90, col: "#7ab3f2" },
      { lbl: `Bias-Ctr†\n${fmtW(tr.bias_centered_split_conformal, bcW)}`, v: tr.bias_centered_split_conformal.cov90, col: "#58c9b9" },
      { lbl: `Plug-In*\n${fmtW(tr.empirical_asymmetric_plugin, piW)}`, v: tr.empirical_asymmetric_plugin.cov90, col: "#b898ee" },
    ], 1.12, { v: 0.90, col: "#5dd18d", lbl: "90% target" }, "†trcal=26 pools train · *Plug-in NOT valid");
    const xm = p6.g4_transfer.transfer_matrix;
    drawBars("#mp-xfer", [
      { lbl: "PT Fwd\nPersist", v: xm.pt_forward_std_ridge_a10.persistence_zero_mae, col: "#5c7080" },
      { lbl: "PT Fwd\nStd a10", v: xm.pt_forward_std_ridge_a10.model_mae, col: "#58c9b9" },
      { lbl: "PT→NWE\nPersist", v: xm.pt_to_nwe_std_ridge_a10.persistence_zero_mae, col: "#eab45b" },
      { lbl: "PT→NWE\nStd a10", v: xm.pt_to_nwe_std_ridge_a10.model_mae, col: "#ec5f54" },
      { lbl: "NWE→PT\nPersist", v: xm.nwe_to_pt_raw_ridge_a5.persistence_zero_mae, col: "#eab45b" },
      { lbl: "NWE→PT\nStd a10", v: xm.nwe_to_pt_std_ridge_a10.model_mae, col: "#ec5f54" },
    ], 2.25, null, "Zero-shot transfer fails both ways");
  }

  // -------------------- 8. Research & Validation -------------------- //
  async function renderResearch(el, app) {
    if (!app.reportsCatalog) { el.innerHTML = `<div class="page-wrap"><div class="empty-state">Reports catalog missing.</div></div>`; return; }
    const reqSeq = (app._repSeq = (app._repSeq || 0) + 1);
    const cats = ["All", ...new Set(app.reportsCatalog.map((r) => r.category))];
    const curCat = app.repCat || "All";
    const list = curCat === "All" ? app.reportsCatalog : app.reportsCatalog.filter((r) => r.category === curCat);
    const curDoc = app.repDocId || (list[0] && list[0].doc_id);
    if (!app.reportsBody && !app.apiMode) {
      app.reportsBody = await fetch("app_data/reports_body.json").then((r) => r.json());
    }
    let bodyMd = "";
    if (curDoc) {
      if (app.apiMode) {
        const res = await fetch(`/api/reports/${encodeURIComponent(curDoc)}`).then((r) => r.json());
        bodyMd = res.markdown || "";
      } else {
        bodyMd = (app.reportsBody && app.reportsBody[curDoc]) || "";
      }
    }
    if (app._repSeq !== reqSeq) return; // Discard stale async response
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head">
        <div><h2>Research &amp; Validation Library</h2><div class="sub">${app.reportsCatalog.length} preserved Markdown research reports across 10 scientific categories (read-only)</div></div>
        <select id="rep-cat">${cats.map((c) => `<option value="${esc(c)}" ${c === curCat ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>
      </div>
      <div class="grid-sidebar">
        <div class="card" style="max-height:74vh;overflow-y:auto;">
          <div class="card-body" style="padding:8px;gap:4px;">
            ${list.map((r) => `<div class="rep-item ${r.doc_id === curDoc ? "active" : ""}" data-doc="${esc(r.doc_id)}">
              <div style="font-weight:600;color:var(--text);">${esc(r.title)}</div>
              <div style="font-size:10px;color:var(--muted);">${esc(r.category)} · ${esc(r.phase)}</div>
            </div>`).join("")}
          </div>
        </div>
        <div class="card" style="max-height:74vh;overflow-y:auto;">
          <div class="card-body"><div class="md-body">${renderMarkdown(bodyMd)}</div></div>
        </div>
      </div>
    </div>`;
    el.querySelector("#rep-cat").addEventListener("change", (e) => { app.repCat = e.target.value; app.repDocId = null; renderResearch(el, app); });
    el.querySelectorAll("[data-doc]").forEach((d) => d.addEventListener("click", () => { app.repDocId = d.dataset.doc; renderResearch(el, app); }));
  }

  // -------------------- 9. Data & Evidence -------------------- //
  function renderData(el, app) {
    const ptC = app.catalog.filter((e) => e.dataset_id === "pt_firesprd_v2").length;
    const nwC = app.catalog.filter((e) => e.dataset_id === "nwe_fire_perimeters").length;
    const syC = app.catalog.filter((e) => e.dataset_id === "phase5_synthetic").length;
    const wxC = Object.keys(app.era5).length;
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head"><div><h2>Data Provenance &amp; Evidence Architecture</h2><div class="sub">Six strictly separated evidence classes powering KAIROS</div></div></div>
      <div class="grid-3">
        <div class="card"><div class="card-head"><h3>PT-FireSprd v2.0</h3><span class="badge recon">Reconstructed</span></div><div class="card-body"><div class="kv-grid"><div class="kv-k">Events</div><div class="kv-v">${ptC} (50 ERA5-aligned)</div><div class="kv-k">Source</div><div class="kv-v">Zenodo DOI 10.5281/zenodo.16279793</div><div class="kv-k">Native CRS</div><div class="kv-v">EPSG:32629 (UTM 29N)</div><div class="kv-k">Caveat</div><div class="kv-v">Multi-source reconstructed polygons, not raw 100 m / 10 min sensors</div></div></div></div>
        <div class="card"><div class="card-head"><h3>NW Europe Perimeters</h3><span class="badge obs">Observed VIIRS</span></div><div class="card-body"><div class="kv-grid"><div class="kv-k">Events</div><div class="kv-v">${nwC} (24 ERA5-aligned)</div><div class="kv-k">Source</div><div class="kv-v">Zenodo DOI 10.5281/zenodo.7019770</div><div class="kv-k">Native CRS</div><div class="kv-v">EPSG:4326 (KML)</div><div class="kv-k">Caveat</div><div class="kv-v">VIIRS overpass footprint != continuous active flaming front</div></div></div></div>
        <div class="card"><div class="card-head"><h3>ERA5 Archive Weather</h3><span class="badge fcst">Forecast (Retrospective)</span></div><div class="card-body"><div class="kv-grid"><div class="kv-k">Aligned Events</div><div class="kv-v">${wxC}</div><div class="kv-k">Source</div><div class="kv-v">Open-Meteo ERA5 Reanalysis</div><div class="kv-k">Wind Rule</div><div class="kv-v">to = (from + 180) mod 360</div><div class="kv-k">Caveat</div><div class="kv-v">Reanalysis archive, NOT archived operational forecasts</div></div></div></div>
      </div>
      <div class="card"><div class="card-head"><h3>6 Strictly Separated Evidence Classes</h3></div><div class="card-body"><table>
        <thead><tr><th>Class</th><th>Badge</th><th>What It Covers</th><th>Never Misrepresented As</th></tr></thead>
        <tbody>
          <tr><td>Synthetic simulation</td><td><span class="badge sim">Synthetic</span></td><td>${syC} Phase 5 events, Scenario Lab, Track B PF, Response Planner</td><td>Observed wildfire evidence</td></tr>
          <tr><td>Real reconstructed progression</td><td><span class="badge recon">Reconstructed</span></td><td>PT-FireSprd v2.0 L2 multi-source fire progressions</td><td>Direct continuous satellite truth</td></tr>
          <tr><td>Real satellite-derived observation</td><td><span class="badge obs">Observed</span></td><td>NW Europe VIIRS KML overpass perimeters</td><td>Live active flaming front</td></tr>
          <tr><td>Derived fire-behaviour descriptor</td><td><span class="badge der">Derived</span></td><td>L3 ROS/intensity, Soft IoU, SMD/KS, conformal intervals</td><td>Raw field measurement</td></tr>
          <tr><td>Forecast (retrospective ERA5)</td><td><span class="badge fcst">Forecast ERA5</span></td><td>Open-Meteo ERA5 hourly meteorology, model rollouts</td><td>Real-time operational forecast</td></tr>
          <tr><td>Instructional text</td><td><span class="badge txt">Instr. Text</span></td><td>Quarantined prose CSVs (verified_evidence=false)</td><td>Numeric ground truth or training data</td></tr>
        </tbody>
      </table></div></div>
      <div class="note-box warn"><b>Missing Evidence Explicitly Disclosed:</b> No real-world 100 m / 10-minute operational validation · No Western Ghats / tropical biome validation · No live satellite feed · No field suppression effectiveness validation.</div>
    </div>`;
  }

  // -------------------- 10. Model Registry -------------------- //
  function renderRegistry(el, app) {
    const mc = app.modelsCap;
    if (!mc) { el.innerHTML = `<div class="page-wrap"><div class="empty-state">Model capability map missing.</div></div>`; return; }
    el.innerHTML = `<div class="page-wrap">
      <div class="page-head"><div><h2>Model Registry &amp; Runtime Capability Map</h2><div class="sub">Distinguishes runtime-invocable engines from precomputed / git-ignored research checkpoints</div></div></div>
      <div class="card"><div class="card-head"><h3>Runtime Capability Matrix</h3></div><div class="card-body"><table>
        <thead><tr><th>Model / Engine</th><th>Kind</th><th>Ver</th><th>Browser JS</th><th>FastAPI</th><th>Weights in Repo</th><th>Provenance</th><th>Notes</th></tr></thead>
        <tbody>${mc.runtime_capabilities.map((m) => `<tr>
          <td><b>${esc(m.name)}</b><br/><code style="font-size:10px;color:var(--dim);">${esc(m.id)}</code></td>
          <td>${esc(m.kind)}</td><td>${esc(m.version)}</td>
          <td>${m.runtime_browser ? '<span class="badge ok">LIVE</span>' : '<span class="badge warn">NO</span>'}</td>
          <td>${m.runtime_api ? '<span class="badge ok">LIVE</span>' : '<span class="badge warn">NO</span>'}</td>
          <td>${m.weights_in_deploy_repo ? '<span class="badge ok">YES</span>' : '<span class="badge sim">LOCAL ONLY</span>'}</td>
          <td><span class="badge der">${esc(m.provenance)}</span></td>
          <td style="font-size:10.5px;color:var(--muted);">${esc(m.note)}</td>
        </tr>`).join("")}</tbody>
      </table></div></div>
      ${(() => {
        const fr = mc.full_registry || {};
        const allModels = [
          ...(fr.preserved_v1_models || []).map((m) => ({ id: m.id, subsystem: m.subsystem, type: m.component_type, verdict: m.verdict, prov: m.provenance, wp: m.weights_present ? "Local/tracked" : "No" })),
          ...(fr.phase5_models || []).map((m) => ({ id: m.id || m.name, subsystem: "kairos_phase5", type: m.type || "temporal", verdict: m.verdict || "PRESERVED", prov: m.provenance || "simulated-trained", wp: m.weights_present ? "Local/tracked" : "No" })),
          ...(fr.phase5_1_components || []).map((m) => ({ id: m.id || m.name, subsystem: "kairos_phase5_1", type: m.type || "component", verdict: m.verdict || "PRESERVED", prov: m.provenance || "simulated", wp: m.weights_present ? "Local/tracked" : "No" })),
          ...((fr.phase6_scientific_recovery && fr.phase6_scientific_recovery.components) || []).map((m) => ({ id: m.id, subsystem: m.subsystem || "kairos_phase6", type: m.component_type || "calibrated", verdict: m.verdict || "PRESERVED", prov: m.provenance || "real_data", wp: "Formula/Config" })),
        ];
        return `<div class="card"><div class="card-head"><h3>Preserved Unified Registry v2 Entries (${allModels.length} total: ${mc.registry_summary.preserved_v1_count} v1 + ${mc.registry_summary.phase5_count} P5 + ${mc.registry_summary.phase5_1_count} P5.1 + P6)</h3></div><div class="card-body" style="max-height:380px;overflow-y:auto;"><table>
        <thead><tr><th>ID</th><th>Subsystem</th><th>Type</th><th>Verdict</th><th>Provenance</th><th>Weights Present</th></tr></thead>
        <tbody>${allModels.map((m) => `<tr><td><code>${esc(m.id)}</code></td><td>${esc(m.subsystem)}</td><td>${esc(m.type)}</td><td><span class="badge ${String(m.verdict).includes("KEEP") || String(m.verdict).includes("KEPT") || String(m.verdict).includes("VALID") || String(m.verdict).includes("SURVIVE") || String(m.verdict).includes("PASS") ? "ok" : "warn"}">${esc(m.verdict)}</span></td><td>${esc(m.prov)}</td><td>${esc(m.wp)}</td></tr>`).join("")}</tbody>
      </table></div></div>`;
      })()}
    </div>`;
  }

  global.KAIROSViews = { renderEvents, renderProgression, renderForecast, renderScenario, renderPlanner, renderPerformance, renderResearch, renderData, renderRegistry };
})(window);
