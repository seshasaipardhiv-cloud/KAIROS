/* KAIROS 2D/3D Perspective Geospatial Map Engine (app_map3d.js)
 * Zero-dependency HTML5 Canvas engine featuring:
 *  - True 2D <-> 3D tilted perspective camera (drag pan, wheel zoom, Shift+drag/right-drag orbit & tilt)
 *  - Default 100% OFFLINE Dark Vector / Flat Metric Grid basemaps (0 external requests!)
 *  - Optional user-initiated Esri World Imagery / OpenTopoMap XYZ tile draping via affine-mapped
 *    perspective triangle quads, with automatic graceful offline fallback notice.
 *  - Real WGS84 multi-timestep progression polygons, derived spread vectors, ERA5 wind streaks,
 *    runtime Rothermel burn_prob raster overlay, uncertainty contours, and simulated unit markers.
 */
(function (global) {
  "use strict";

  const TILE_SOURCES = {
    esri_sat: {
      url: (z, x, y) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`,
      attrib: "Imagery © Esri, Maxar, Earthstar Geographics (online optional)",
      maxZoom: 16,
    },
    opentopo: {
      url: (z, x, y) => `https://tile.opentopomap.org/${z}/${x}/${y}.png`,
      attrib: "Map © OpenTopoMap (CC-BY-SA), OpenStreetMap (online optional)",
      maxZoom: 15,
    },
  };

  function lonLatToWorldTile(lon, lat, z) {
    const n = Math.pow(2, z);
    const x = ((lon + 180) / 360) * n;
    const latR = (Math.max(-85, Math.min(85, lat)) * Math.PI) / 180;
    const y = ((1 - Math.log(Math.tan(latR) + 1 / Math.cos(latR)) / Math.PI) / 2) * n;
    return [x, y];
  }
  function worldTileToLonLat(x, y, z) {
    const n = Math.pow(2, z);
    const lon = (x / n) * 360 - 180;
    const latR = Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n)));
    return [lon, (latR * 180) / Math.PI];
  }

  function drawTexturedTri(ctx, img, sx0, sy0, sx1, sy1, sx2, sy2, dx0, dy0, dx1, dy1, dx2, dy2) {
    const denom = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
    if (Math.abs(denom) < 1e-6) return;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(dx0, dy0); ctx.lineTo(dx1, dy1); ctx.lineTo(dx2, dy2); ctx.closePath();
    ctx.clip();
    const a = ((dx1 - dx0) * (sy2 - sy0) - (dx2 - dx0) * (sy1 - sy0)) / denom;
    const b = ((dy1 - dy0) * (sy2 - sy0) - (dy2 - dy0) * (sy1 - sy0)) / denom;
    const c = ((dx2 - dx0) * (sx1 - sx0) - (dx1 - dx0) * (sx2 - sx0)) / denom;
    const d = ((dy2 - dy0) * (sx1 - sx0) - (dy1 - dy0) * (sx2 - sx0)) / denom;
    const e = dx0 - a * sx0 - c * sy0;
    const f = dy0 - b * sx0 - d * sy0;
    ctx.transform(a, b, c, d, e, f);
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }

  class KairosMap3D {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onHover = opts.onHover || (() => {});
      this.onTileStatus = opts.onTileStatus || (() => {});

      // Origin in WGS84 (updated per event)
      this.lon0 = -7.72;
      this.lat0 = 39.83;
      this.mLat = 111132.0;
      this.mLon = 85000.0;

      // Camera in local meters relative to (lon0, lat0)
      this.panX = 0;
      this.panY = 0;
      this.zoomPxPerM = 0.09; // ~11 m/px
      this.pitchDeg = 46; // Default 3D tilted perspective matching reference UX!
      this.targetPitchDeg = 46;
      this.yawDeg = -10;
      this.basemap = "dark_vector"; // 100% offline default!
      this.opacity = 0.72;
      this.layers = {
        prog_all: true,
        prog_current: true,
        prog_t0: true,
        derived_vectors: true,
        model_forecast: true,
        uncertainty_env: true,
        weather_wind: true,
        metric_grid: false,
        response_units: true,
      };

      // Data payload
      this.eventMeta = null;
      this.geoData = null; // { steps: [...] }
      this.currentStepIdx = 0;
      this.weatherRow = null; // [t, ws, wfrom, wto, temp, rh, precip]
      this.forecastGrid = null; // { lon0, lat0, rows, cols, cell_m, burn_prob, arr_p20, ... }
      this.planData = null; // { units, cut_cells, assets, rows, cols, cell_m, lon0, lat0 }
      this.synthEvent = null; // Phase 5 32x32 synthetic fallback
      this.windPhase = 0;

      this.tileCache = new Map();
      this.tileFailedCount = 0;
      this.hoveredInfo = null;
      this._raf = null;
      this._animating = false;
      this._bindEvents();
      this._resize();
      this._startLoop();
    }

    _updateMetricScale() {
      const latR = (this.lat0 * Math.PI) / 180;
      this.mLat = 111132.92 - 559.82 * Math.cos(2 * latR) + 1.175 * Math.cos(4 * latR);
      this.mLon = 111412.84 * Math.cos(latR) - 93.5 * Math.cos(3 * latR);
    }

    toLocal(lon, lat) {
      return [(lon - this.lon0) * this.mLon, (lat - this.lat0) * this.mLat];
    }
    toLonLat(x, y) {
      return [this.lon0 + x / this.mLon, this.lat0 + y / this.mLat];
    }

    // 3D tilted ground-plane projection
    project(x, y, z = 0) {
      const W = this.width, H = this.height;
      const dx = x - this.panX;
      const dy = y - this.panY;
      const yaw = (this.yawDeg * Math.PI) / 180;
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const rx = dx * cy - dy * sy;
      const ry = dx * sy + dy * cy;

      const pitch = (this.pitchDeg * Math.PI) / 180;
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const sx0 = rx * this.zoomPxPerM;
      const sy0 = ry * this.zoomPxPerM;
      const sz0 = z * this.zoomPxPerM;

      // Rotate ground plane around X axis (camera tilt)
      const camY = sy0 * cp + sz0 * sp;
      const camZ = -sy0 * sp + sz0 * cp;
      const focal = Math.max(W, H) * 1.15;
      const depth = focal + camZ;
      if (depth < 40) return null; // behind camera
      const persp = focal / depth;
      return [W * 0.5 + sx0 * persp, H * 0.53 - camY * persp, persp, depth];
    }

    screenToLocal(sx, sy) {
      // Iterative inverse onto z=0 plane (fast, accurate to <1m)
      const W = this.width, H = this.height;
      const yaw = (this.yawDeg * Math.PI) / 180;
      const pitch = (this.pitchDeg * Math.PI) / 180;
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const focal = Math.max(W, H) * 1.15;
      const u = sx - W * 0.5;
      const v = H * 0.53 - sy;
      const denom = cp * focal - sp * v;
      if (Math.abs(denom) < 20) return null;
      const ry = (v * focal) / denom / Math.max(1e-6, this.zoomPxPerM);
      const camZ = -ry * this.zoomPxPerM * sp;
      const persp = focal / Math.max(40, focal + camZ);
      const rx = u / Math.max(1e-5, persp * this.zoomPxPerM);
      const cy = Math.cos(-yaw), syw = Math.sin(-yaw);
      return [this.panX + rx * cy - ry * syw, this.panY + rx * syw + ry * cy];
    }

    setEvent(meta, geoData, synthEvent = null) {
      this.eventMeta = meta;
      this.geoData = geoData;
      this.synthEvent = synthEvent;
      this.forecastGrid = null;
      this.planData = null;
      this.currentStepIdx = geoData && geoData.steps ? Math.max(0, geoData.steps.length - 1) : 0;
      if (meta && meta.lon != null && meta.lat != null) {
        this.lon0 = meta.lon;
        this.lat0 = meta.lat;
      } else {
        this.lon0 = 0; this.lat0 = 0;
      }
      this._updateMetricScale();
      this.fitBounds();
      this.requestDraw();
    }

    fitBounds() {
      this.panX = 0;
      this.panY = 0;
      let spanM = 3200;
      if (this.geoData && this.geoData.steps && this.geoData.steps.length) {
        let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
        for (const st of this.geoData.steps) {
          for (const r of (st.rings || [])) {
            for (const [lo, la] of r) {
              const [x, y] = this.toLocal(lo, la);
              if (x < xmin) xmin = x; if (x > xmax) xmax = x;
              if (y < ymin) ymin = y; if (y > ymax) ymax = y;
            }
          }
        }
        if (Number.isFinite(xmin)) {
          this.panX = (xmin + xmax) * 0.5;
          this.panY = (ymin + ymax) * 0.5;
          spanM = Math.max(xmax - xmin, ymax - ymin, 600);
        }
      } else if (this.synthEvent) {
        spanM = 3200;
      }
      const refDim = Math.min(this.width || 800, this.height || 600);
      this.zoomPxPerM = Math.max(0.002, Math.min(1.5, (refDim * 0.56) / spanM));
      this.requestDraw();
    }

    setBasemap(mode) {
      this.basemap = mode;
      this.tileFailedCount = 0;
      if (mode === "dark_vector" || mode === "flat_grid") {
        this.onTileStatus(null);
      }
      this.requestDraw();
    }

    set3D(is3D) {
      this.targetPitchDeg = is3D ? 50 : 0;
      if (!is3D) this.yawDeg = 0;
      this._animating = true;
      this.requestDraw();
    }

    zoomBy(factor) {
      this.zoomPxPerM = Math.max(0.0015, Math.min(3.0, this.zoomPxPerM * factor));
      this.requestDraw();
    }

    _resize() {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      this.width = Math.max(200, Math.round(rect.width));
      this.height = Math.max(200, Math.round(rect.height));
      this.canvas.width = Math.round(this.width * dpr);
      this.canvas.height = Math.round(this.height * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    _bindEvents() {
      let dragging = false;
      let orbit = false;
      let lx = 0, ly = 0;

      const onDown = (e) => {
        dragging = true;
        orbit = e.shiftKey || e.button === 2;
        lx = e.clientX; ly = e.clientY;
        this.canvas.setPointerCapture?.(e.pointerId);
      };
      const onMove = (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        if (dragging) {
          const dx = e.clientX - lx;
          const dy = e.clientY - ly;
          lx = e.clientX; ly = e.clientY;
          if (orbit) {
            this.yawDeg = (this.yawDeg + dx * 0.45) % 360;
            this.pitchDeg = Math.max(0, Math.min(64, this.pitchDeg - dy * 0.35));
            this.targetPitchDeg = this.pitchDeg;
          } else {
            const yaw = (this.yawDeg * Math.PI) / 180;
            const cy = Math.cos(-yaw), syw = Math.sin(-yaw);
            const scale = 1 / Math.max(1e-5, this.zoomPxPerM);
            const pitchScale = 1 / Math.max(0.32, Math.cos((this.pitchDeg * Math.PI) / 180));
            const mx = -dx * scale;
            const my = dy * scale * pitchScale;
            this.panX += mx * cy - my * syw;
            this.panY += mx * syw + my * cy;
          }
          this.requestDraw();
          return;
        }
        // Hit test cursor coordinate + polygon info
        const loc = this.screenToLocal(sx, sy);
        if (loc && this.eventMeta && this.eventMeta.lon != null) {
          const [lo, la] = this.toLonLat(loc[0], loc[1]);
          this.onHover({ sx, sy, lon: lo, lat: la, step: this._hitTestStep(lo, la) });
        } else {
          this.onHover(null);
        }
      };
      const onUp = () => { dragging = false; };
      const onWheel = (e) => {
        e.preventDefault();
        const f = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        this.zoomBy(f);
      };
      this.canvas.addEventListener("pointerdown", onDown);
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      this.canvas.addEventListener("wheel", onWheel, { passive: false });
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      new ResizeObserver(() => { this._resize(); this.requestDraw(); }).observe(this.canvas);
    }

    _hitTestStep(lon, lat) {
      if (!this.geoData || !this.geoData.steps || !this.geoData.steps.length) return null;
      const st = this.geoData.steps[Math.min(this.currentStepIdx, this.geoData.steps.length - 1)];
      if (!st || !st.rings) return null;
      for (const ring of st.rings) {
        let inside = false;
        for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
          const xi = ring[i][0], yi = ring[i][1];
          const xj = ring[j][0], yj = ring[j][1];
          if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / ((yj - yi) || 1e-12) + xi) inside = !inside;
        }
        if (inside) return st;
      }
      return null;
    }

    _startLoop() {
      const tick = () => {
        this._raf = requestAnimationFrame(tick);
        let need = false;
        if (Math.abs(this.pitchDeg - this.targetPitchDeg) > 0.25) {
          this.pitchDeg += (this.targetPitchDeg - this.pitchDeg) * 0.16;
          need = true;
        } else if (this._animating) {
          this.pitchDeg = this.targetPitchDeg;
          this._animating = false;
          need = true;
        }
        if (this.layers.weather_wind && this.weatherRow && this.weatherRow[1] > 0) {
          this.windPhase = (this.windPhase + 0.015) % 1;
          need = true;
        }
        if (this._dirty || need) {
          this._dirty = false;
          this.draw();
        }
      };
      this._raf = requestAnimationFrame(tick);
    }

    requestDraw() { this._dirty = true; }

    _drawBackgroundAndGrid(ctx, W, H) {
      const is3D = this.pitchDeg > 8;
      // Sky / deep charcoal backdrop
      const grad = ctx.createLinearGradient(0, 0, 0, H);
      if (is3D) {
        grad.addColorStop(0, "#142230");
        grad.addColorStop(0.22, "#0d1a24");
        grad.addColorStop(0.42, "#09131b");
        grad.addColorStop(1, "#060b10");
      } else {
        grad.addColorStop(0, "#081017");
        grad.addColorStop(1, "#060b10");
      }
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      // Compute visible ground extent for offline terrain/grid
      const halfSpan = Math.max(W, H) / Math.max(1e-4, this.zoomPxPerM) * 0.9;
      const step = this._niceStep(halfSpan / 5.5);

      if (this.basemap === "dark_vector" || this.basemap === "flat_grid") {
        // Subtle ground surface sheen
        const gPts = [
          this.project(this.panX - halfSpan * 1.4, this.panY - halfSpan * 1.4),
          this.project(this.panX + halfSpan * 1.4, this.panY - halfSpan * 1.4),
          this.project(this.panX + halfSpan * 1.4, this.panY + halfSpan * 1.4),
          this.project(this.panX - halfSpan * 1.4, this.panY + halfSpan * 1.4),
        ];
        if (gPts.every(Boolean)) {
          ctx.beginPath();
          ctx.moveTo(gPts[0][0], gPts[0][1]);
          for (let i = 1; i < 4; i++) ctx.lineTo(gPts[i][0], gPts[i][1]);
          ctx.closePath();
          const tg = ctx.createRadialGradient(W * 0.5, H * 0.54, 40, W * 0.5, H * 0.54, Math.max(W, H) * 0.72);
          tg.addColorStop(0, this.basemap === "flat_grid" ? "#111c26" : "#152530");
          tg.addColorStop(0.55, "#0d1720");
          tg.addColorStop(1, "#081017");
          ctx.fillStyle = tg;
          ctx.fill();
        }
      }

      // Draw optional online XYZ tiles draped on perspective ground plane
      if (TILE_SOURCES[this.basemap] && this.eventMeta && this.eventMeta.lon != null) {
        this._drawOnlineTiles(ctx, W, H, this.basemap);
      }

      // Subtle offline topographic-contour/coordinate lines
      const showGrid = this.basemap === "dark_vector" || this.basemap === "flat_grid" || this.layers.metric_grid;
      if (showGrid) {
        const gMinX = Math.floor((this.panX - halfSpan * 1.2) / step) * step;
        const gMaxX = Math.ceil((this.panX + halfSpan * 1.2) / step) * step;
        const gMinY = Math.floor((this.panY - halfSpan * 1.2) / step) * step;
        const gMaxY = Math.ceil((this.panY + halfSpan * 1.2) / step) * step;
        ctx.strokeStyle = this.layers.metric_grid ? "rgba(112,207,190,0.22)" : "rgba(65,98,122,0.22)";
        ctx.lineWidth = 1;
        for (let x = gMinX; x <= gMaxX; x += step) {
          const p0 = this.project(x, gMinY);
          const p1 = this.project(x, gMaxY);
          if (p0 && p1) { ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke(); }
        }
        for (let y = gMinY; y <= gMaxY; y += step) {
          const p0 = this.project(gMinX, y);
          const p1 = this.project(gMaxX, y);
          if (p0 && p1) { ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke(); }
        }
        // Subtle lat/lon tick labels along bottom edge
        if (this.eventMeta && this.eventMeta.lon != null) {
          ctx.fillStyle = "rgba(142,165,183,0.45)";
          ctx.font = "9.5px monospace";
          ctx.textAlign = "center";
          for (let x = gMinX; x <= gMaxX; x += step * 2) {
            const p = this.project(x, gMinY + step);
            if (p && p[0] > 40 && p[0] < W - 40 && p[1] > 40 && p[1] < H - 45) {
              const [lo] = this.toLonLat(x, 0);
              ctx.fillText(`${lo.toFixed(3)}°`, p[0], p[1]);
            }
          }
        }
      }
    }

    _drawOnlineTiles(ctx, W, H, mode) {
      const src = TILE_SOURCES[mode];
      const [cLon, cLat] = this.toLonLat(this.panX, this.panY);
      // Pick WebMercator zoom approximating current zoomPxPerM
      const mPerPx = 1 / Math.max(1e-5, this.zoomPxPerM);
      const latFactor = Math.cos((cLat * Math.PI) / 180);
      const zFloat = Math.log2((156543.03 * latFactor) / Math.max(0.5, mPerPx));
      const z = Math.max(4, Math.min(src.maxZoom, Math.round(zFloat)));
      const [txC, tyC] = lonLatToWorldTile(cLon, cLat, z);
      const radius = this.pitchDeg > 20 ? 3 : 2;
      const maxT = Math.pow(2, z);

      for (let dy = -radius; dy <= radius; dy++) {
        for (let dx = -radius; dx <= radius; dx++) {
          const tx = Math.floor(txC) + dx;
          const ty = Math.floor(tyC) + dy;
          if (tx < 0 || tx >= maxT || ty < 0 || ty >= maxT) continue;
          const key = `${mode}/${z}/${tx}/${ty}`;
          let rec = this.tileCache.get(key);
          if (!rec) {
            const img = new Image();
            img.crossOrigin = "anonymous";
            rec = { img, status: "loading" };
            img.onload = () => { rec.status = "ok"; this.requestDraw(); };
            img.onerror = () => {
              rec.status = "err";
              this.tileFailedCount += 1;
              if (this.tileFailedCount >= 2) {
                this.onTileStatus("Online tiles unreachable or blocked — showing self-contained offline basemap.");
              }
            };
            img.src = src.url(z, tx, ty);
            this.tileCache.set(key, rec);
            continue;
          }
          if (rec.status !== "ok") continue;

          const [lonW, latN] = worldTileToLonLat(tx, ty, z);
          const [lonE, latS] = worldTileToLonLat(tx + 1, ty + 1, z);
          const [x0, y0] = this.toLocal(lonW, latN);
          const [x1, y1] = this.toLocal(lonE, latS);
          const p00 = this.project(x0, y0);
          const p10 = this.project(x1, y0);
          const p11 = this.project(x1, y1);
          const p01 = this.project(x0, y1);
          if (!p00 || !p10 || !p11 || !p01) continue;
          const iw = rec.img.naturalWidth || 256;
          const ih = rec.img.naturalHeight || 256;
          drawTexturedTri(ctx, rec.img, 0, 0, iw, 0, iw, ih, p00[0], p00[1], p10[0], p10[1], p11[0], p11[1]);
          drawTexturedTri(ctx, rec.img, 0, 0, iw, ih, 0, ih, p00[0], p00[1], p11[0], p11[1], p01[0], p01[1]);
        }
      }
      // Subtle horizon haze for 3D realism matching reference UI
      if (this.pitchDeg > 18) {
        const haze = ctx.createLinearGradient(0, 0, 0, H * 0.28);
        haze.addColorStop(0, "rgba(13, 25, 36, 0.85)");
        haze.addColorStop(1, "rgba(13, 25, 36, 0)");
        ctx.fillStyle = haze;
        ctx.fillRect(0, 0, W, H * 0.28);
      }
    }

    _drawRing(ctx, ringWgs, fill, stroke, lineW = 1.4, dash = []) {
      if (!ringWgs || ringWgs.length < 3) return;
      ctx.beginPath();
      let started = false;
      for (const [lo, la] of ringWgs) {
        const [lx, ly] = this.toLocal(lo, la);
        const p = this.project(lx, ly);
        if (!p) continue;
        if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
        else ctx.lineTo(p[0], p[1]);
      }
      if (!started) return;
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = lineW; ctx.stroke(); ctx.setLineDash([]); }
    }

    _drawGridLayer(ctx, gridObj) {
      if (!gridObj || !gridObj.burn_prob) return;
      const { rows, cols, cell_m: cm, burn_prob: bp, lon0, lat0 } = gridObj;
      const [ox, oy] = lon0 != null ? this.toLocal(lon0, lat0) : [0, 0];
      const halfW = (cols * cm) / 2;
      const halfH = (rows * cm) / 2;
      for (let r = 0; r < rows; r++) {
        const y0 = oy + halfH - r * cm;
        const y1 = y0 - cm;
        for (let c = 0; c < cols; c++) {
          const pVal = bp[r * cols + c];
          if (pVal < 0.06) continue;
          const x0 = ox - halfW + c * cm;
          const x1 = x0 + cm;
          const a = Math.min(0.85, pVal * this.opacity);
          if (this.layers.model_forecast) {
            const p00 = this.project(x0, y0);
            const p10 = this.project(x1, y0);
            const p11 = this.project(x1, y1);
            const p01 = this.project(x0, y1);
            if (!p00 || !p10 || !p11 || !p01) continue;
            ctx.beginPath();
            ctx.moveTo(p00[0], p00[1]); ctx.lineTo(p10[0], p10[1]);
            ctx.lineTo(p11[0], p11[1]); ctx.lineTo(p01[0], p01[1]); ctx.closePath();
            let col;
            if (pVal > 0.72) col = `rgba(244, 128, 56, ${a})`;
            else if (pVal > 0.42) col = `rgba(224, 80, 62, ${a * 0.9})`;
            else col = `rgba(124, 180, 240, ${a * 0.75})`;
            ctx.fillStyle = col;
            ctx.fill();
            if (this.layers.uncertainty_env && pVal >= 0.12 && pVal <= 0.65) {
              ctx.strokeStyle = `rgba(184,152,238,${0.4 * this.opacity})`;
              ctx.lineWidth = 0.8;
              ctx.stroke();
            }
          }
        }
      }
    }

    _drawPin(ctx, x, y, label, kind) {
      const p = this.project(x, y, 18);
      const base = this.project(x, y, 0);
      if (!p || !base) return;
      ctx.save();
      // Drop stem
      ctx.strokeStyle = kind === "asset" ? "rgba(184,152,238,0.65)" : "rgba(89,185,230,0.72)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(base[0], base[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      // Circular aerial/unit badge inspired by reference screenshot
      const fill = kind === "asset" ? "#7e57c2" : kind === "drop" ? "#2e9ad6" : kind === "ignition" ? "#e58c34" : "#3a89c9";
      ctx.fillStyle = fill;
      ctx.strokeStyle = "#e6f5ff";
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(p[0], p[1], kind === "ignition" ? 7 : 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 8.5px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, p[0], p[1] + 0.5);
      ctx.restore();
    }

    _drawSyntheticEvent(ctx) {
      const ev = this.synthEvent;
      if (!ev || !ev.layers_u8_b64) return;
      const N = 32, cm = 100;
      const decode = (b64) => {
        const bin = atob(b64);
        const a = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
        return a;
      };
      const burn = decode(ev.layers_u8_b64.burning_hyb);
      const fcst = decode(ev.layers_u8_b64.new_60m_hyb);
      const unc = decode(ev.layers_u8_b64.uncertainty);
      const nb = decode(ev.layers_u8_b64.non_burnable);
      const assets = decode(ev.layers_u8_b64.assets);
      const half = (N * cm) / 2;

      for (let r = 0; r < N; r++) {
        const y0 = half - r * cm, y1 = y0 - cm;
        for (let c = 0; c < N; c++) {
          const i = r * N + c;
          const x0 = -half + c * cm, x1 = x0 + cm;
          const p00 = this.project(x0, y0), p10 = this.project(x1, y0), p11 = this.project(x1, y1), p01 = this.project(x0, y1);
          if (!p00 || !p10 || !p11 || !p01) continue;
          const drawCell = (col) => {
            ctx.beginPath(); ctx.moveTo(p00[0], p00[1]); ctx.lineTo(p10[0], p10[1]); ctx.lineTo(p11[0], p11[1]); ctx.lineTo(p01[0], p01[1]); ctx.closePath();
            ctx.fillStyle = col; ctx.fill();
          };
          if (nb[i] > 127) drawCell("rgba(34, 62, 92, 0.85)");
          else if (this.layers.prog_current && burn[i] > 20) drawCell(`rgba(234, 88, 54, ${(burn[i] / 255) * this.opacity})`);
          else if (this.layers.model_forecast && fcst[i] > 20) drawCell(`rgba(240, 175, 75, ${(fcst[i] / 255) * this.opacity * 0.85})`);
          else if (this.layers.uncertainty_env && unc[i] > 28) drawCell(`rgba(184, 152, 238, ${(unc[i] / 255) * 0.5})`);
          if (assets[i] > 10 && this.layers.response_units) {
            this._drawPin(ctx, x0 + cm / 2, y0 - cm / 2, "★", "asset");
          }
        }
      }
      if (this.layers.response_units) {
        const pol = ev.policies && ev.policies.P3_RiskAware_CVaR_VOI;
        if (pol && pol.unit_records) {
          for (const u of pol.unit_records) {
            const [sr, sc] = u.start_rc;
            const [tr, tc] = u.target_rc;
            const sx = -half + (sc + 0.5) * cm, sy = half - (sr + 0.5) * cm;
            const tx = -half + (tc + 0.5) * cm, ty = half - (tr + 0.5) * cm;
            const ps = this.project(sx, sy), pt = this.project(tx, ty);
            if (ps && pt && u.action !== "hold") {
              ctx.strokeStyle = "rgba(88,201,185,0.85)"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.6;
              ctx.beginPath(); ctx.moveTo(ps[0], ps[1]); ctx.lineTo(pt[0], pt[1]); ctx.stroke(); ctx.setLineDash([]);
            }
            this._drawPin(ctx, tx, ty, u.unit_id, u.action === "drop" ? "drop" : "unit");
          }
        }
      }
      const [ir, ic] = ev.ignition_rc;
      this._drawPin(ctx, -half + (ic + 0.5) * cm, half - (ir + 0.5) * cm, "▲", "ignition");
    }

    _drawWindVectors(ctx, W, H) {
      if (!this.layers.weather_wind || !this.weatherRow || this.weatherRow[1] == null) return;
      const ws = this.weatherRow[1];
      const wto = this.weatherRow[3] != null ? this.weatherRow[3] : 90;
      const rad = (wto * Math.PI) / 180;
      const vx = Math.sin(rad), vy = Math.cos(rad);
      const len = Math.min(26, 8 + ws * 2.2);
      ctx.save();
      ctx.strokeStyle = "rgba(122,179,242,0.45)";
      ctx.lineWidth = 1.3;
      const cols = 6, rows = 4;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const sx = (c + 0.5 + (this.windPhase - 0.5) * vx * 0.45) * (W / cols);
          const sy = (r + 0.5 - (this.windPhase - 0.5) * vy * 0.45) * (H / rows);
          if (sy < 60 || sy > H - 60) continue;
          const ex = sx + vx * len, ey = sy - vy * len * 0.65;
          ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
          ctx.fillStyle = "rgba(122,179,242,0.55)";
          ctx.beginPath(); ctx.arc(ex, ey, 1.8, 0, Math.PI * 2); ctx.fill();
        }
      }
      ctx.restore();
    }

    _drawPlanOverlay(ctx) {
      if (!this.layers.response_units || !this.planData) return;
      const pl = this.planData;
      const [ox, oy] = pl.lon0 != null ? this.toLocal(pl.lon0, pl.lat0) : [0, 0];
      const cm = pl.cell_m || 100;
      const halfW = (pl.cols * cm) / 2;
      const halfH = (pl.rows * cm) / 2;
      for (const cc of (pl.cut_cells || [])) {
        const x = ox - halfW + (cc.c + 0.5) * cm;
        const y = oy + halfH - (cc.r + 0.5) * cm;
        const p = this.project(x, y);
        if (p) {
          ctx.fillStyle = cc.feasible ? "rgba(88,201,185,0.85)" : "rgba(234,180,91,0.85)";
          ctx.fillRect(p[0] - 3, p[1] - 3, 6, 6);
        }
      }
      for (const u of (pl.units || [])) {
        const [tr, tc] = u.target_rc;
        const tx = ox - halfW + (tc + 0.5) * cm;
        const ty = oy + halfH - (tr + 0.5) * cm;
        this._drawPin(ctx, tx, ty, u.unit_id, u.action === "drop" ? "drop" : "unit");
      }
    }

    draw() {
      const ctx = this.ctx;
      const W = this.width, H = this.height;
      this._drawBackgroundAndGrid(ctx, W, H);

      if (this.synthEvent) {
        this._drawSyntheticEvent(ctx);
      } else if (this.geoData && this.geoData.steps && this.geoData.steps.length) {
        const steps = this.geoData.steps;
        const curIdx = Math.min(this.currentStepIdx, steps.length - 1);

        // Model forecast raster underneath or blended with current perimeter
        if (this.forecastGrid) this._drawGridLayer(ctx, this.forecastGrid);

        // Historical progression polygons up to currentStepIdx (translucent ember shade like ref UI)
        if (this.layers.prog_all) {
          for (let i = 0; i < curIdx; i++) {
            const frac = (i + 1) / Math.max(1, curIdx + 1);
            const alpha = (0.14 + 0.24 * frac) * this.opacity;
            for (const r of (steps[i].rings || [])) {
              this._drawRing(ctx, r, `rgba(201,109,92,${alpha})`, `rgba(235,175,160,${0.42 * this.opacity})`, 1.0);
            }
          }
        }
        // Current active perimeter with crisp white/orange boundary like reference screenshot
        if (this.layers.prog_current && steps[curIdx]) {
          for (const r of (steps[curIdx].rings || [])) {
            this._drawRing(
              ctx, r,
              `rgba(222, 102, 74, ${0.42 * this.opacity})`,
              "rgba(248, 250, 252, 0.92)",
              1.9,
            );
          }
        }
        // Initial t0 perimeter dashed amber
        if (this.layers.prog_t0 && steps[0]) {
          for (const r of (steps[0].rings || [])) {
            this._drawRing(ctx, r, null, "rgba(234,180,91,0.92)", 1.6, [5, 4]);
          }
          if (steps[0].centroid) {
            const [ix, iy] = this.toLocal(steps[0].centroid[0], steps[0].centroid[1]);
            this._drawPin(ctx, ix, iy, "t₀", "ignition");
          }
        }
        // Derived centroid progression vectors
        if (this.layers.derived_vectors && curIdx >= 1) {
          ctx.strokeStyle = "rgba(184,152,238,0.82)";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          let started = false;
          for (let i = 0; i <= curIdx; i++) {
            if (!steps[i].centroid) continue;
            const [cx, cy] = this.toLocal(steps[i].centroid[0], steps[i].centroid[1]);
            const p = this.project(cx, cy);
            if (!p) continue;
            if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
            else ctx.lineTo(p[0], p[1]);
          }
          ctx.stroke();
          ctx.setLineDash([]);
        }
        this._drawPlanOverlay(ctx);
      } else {
        ctx.fillStyle = "#8ea5b7";
        ctx.font = "13px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Select an event to inspect spatial evidence.", W * 0.5, H * 0.5);
      }

      this._drawWindVectors(ctx, W, H);
      this._updateScaleBar();
    }

    _niceStep(raw) {
      const p = Math.pow(10, Math.floor(Math.log10(Math.max(1, raw))));
      const m = raw / p;
      if (m <= 1.5) return p;
      if (m <= 3.5) return 2 * p;
      if (m <= 7.5) return 5 * p;
      return 10 * p;
    }

    _updateScaleBar() {
      const lbl = document.getElementById("map-scale-lbl");
      const ln = document.getElementById("map-scale-line");
      if (!lbl || !ln) return;
      const targetPx = 76;
      const mPerPx = 1 / Math.max(1e-5, this.zoomPxPerM);
      const niceM = this._niceStep(mPerPx * targetPx);
      const px = Math.max(24, Math.min(130, niceM / mPerPx));
      ln.style.width = `${Math.round(px)}px`;
      lbl.textContent = niceM >= 1000 ? `${niceM / 1000} km` : `${niceM} m`;
    }
  }

  global.KairosMap3D = KairosMap3D;
  global.KAIROS_TILE_ATTRIB = {
    dark_vector: "KAIROS Self-Contained Vector Grid (100% offline)",
    flat_grid: "KAIROS Metric Cell Grid (100% offline)",
    esri_sat: TILE_SOURCES.esri_sat.attrib,
    opentopo: TILE_SOURCES.opentopo.attrib,
  };
})(window);
