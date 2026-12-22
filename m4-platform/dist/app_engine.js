  /* Exact port of m2-physics/py/physics.py (head_spread, directional_spread_m_min) and
   * 16-neighbor substep edge-progress propagation (m2-physics/py/engine.py), plus an
   * exact Dinic max-flow primal node-split s-t vertex-cut solver & M3 Byram safety gate rules.
   * Zero external dependencies. Runs 100% offline or in Render Static Site previews.
   */
(function (global) {
  "use strict";

  const M_TO_FT = 3.280839895;
  const M2_TO_FT2 = 0.2048161436;
  const KG_M3_TO_LB_FT3 = 0.0624279606;
  const M_INV_TO_FT_INV = 0.3048;
  const KJ_KG_TO_BTU_LB = 0.429922614;
  const MPS_TO_FT_MIN = 196.8503937008;

  // Aligned with m1-data/configs/fuels.yaml IDs 0..7 and m2-physics/py/physics.py physical params for 1..3.
  const FUEL_TABLE = {
    0: { name: "Non-burnable (0)", burnable: false, depth_m: 0.0, sav_m_inv: 0.0, rho_p: 512.0, heat_kj: 0.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.30, burn_dur_min: 0.0, default_load: 0.0 },
    1: { name: "Grass (1)", burnable: true, depth_m: 0.20, sav_m_inv: 5000.0, rho_p: 512.0, heat_kj: 18600.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.30, burn_dur_min: 20.0, default_load: 0.45 },
    2: { name: "Shrub (2)", burnable: true, depth_m: 0.50, sav_m_inv: 3000.0, rho_p: 512.0, heat_kj: 18600.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.25, burn_dur_min: 45.0, default_load: 1.60 },
    3: { name: "Timber (3)", burnable: true, depth_m: 1.00, sav_m_inv: 1500.0, rho_p: 512.0, heat_kj: 18600.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.20, burn_dur_min: 90.0, default_load: 3.80 },
    4: { name: "Litter (4)", burnable: true, depth_m: 0.15, sav_m_inv: 4000.0, rho_p: 512.0, heat_kj: 18600.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.25, burn_dur_min: 60.0, default_load: 1.10 },
    5: { name: "Road (5)", burnable: false, depth_m: 0.0, sav_m_inv: 0.0, rho_p: 512.0, heat_kj: 0.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.25, burn_dur_min: 0.0, default_load: 0.0 },
    6: { name: "Water (6)", burnable: false, depth_m: 0.0, sav_m_inv: 0.0, rho_p: 512.0, heat_kj: 0.0, tot_min: 0.055, eff_min: 0.010, m_ext: 1.00, burn_dur_min: 0.0, default_load: 0.0 },
    7: { name: "Urban (7)", burnable: false, depth_m: 0.0, sav_m_inv: 0.0, rho_p: 512.0, heat_kj: 0.0, tot_min: 0.055, eff_min: 0.010, m_ext: 0.20, burn_dur_min: 0.0, default_load: 0.10 },
  };

  function getFuel(fuelId) {
    if (!Number.isInteger(fuelId) || !Object.prototype.hasOwnProperty.call(FUEL_TABLE, fuelId)) {
      throw new Error(`Unknown fuel_id: ${fuelId}`);
    }
    return FUEL_TABLE[fuelId];
  }

  // Exact 16-neighbor stencil matching m2-physics/py/engine.py `_NEIGHBORS`
  const NEIGHBORS_16 = [
    [-2, -1], [-2, 1], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2],
    [0, -1], [0, 1],
    [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [2, -1], [2, 1],
  ];
  const NBR_META = NEIGHBORS_16.map(([dr, dc]) => ({
    dr, dc,
    distUnits: Math.hypot(dr, dc),
    bearingDeg: ((Math.atan2(dc, -dr) * 180) / Math.PI + 360) % 360,
  }));

  // Canonical SplitMix64 counter RNG matching m2-physics/spec/rng.md
  const MASK64 = 0xffffffffffffffffn;
  const SM_GAMMA = 0x9e3779b97f4a7c15n;
  const SM_MUL1 = 0xbf58476d1ce4e5b9n;
  const SM_MUL2 = 0x94d049bb133111ebn;
  const TWO_POW_52 = 4503599627370496; // 2**52

  function splitmix64(x) {
    let z = (BigInt(x) + SM_GAMMA) & MASK64;
    z = ((z ^ (z >> 30n)) * SM_MUL1) & MASK64;
    z = ((z ^ (z >> 27n)) * SM_MUL2) & MASK64;
    return (z ^ (z >> 31n)) & MASK64;
  }

  function counterNoise(seed, cellId, step, streamId) {
    let x = splitmix64(BigInt(seed) ^ BigInt(cellId));
    x = splitmix64(x ^ BigInt(step));
    return splitmix64(x ^ BigInt(streamId));
  }

  function counterUniform(seed, cellId, step, streamId) {
    const n = counterNoise(seed, cellId, step, streamId) >> 12n;
    return (Number(n) + 0.5) / TWO_POW_52;
  }

  function counterNormal(seed, cellId, step, stream1 = 10, stream2 = 11) {
    const u1 = counterUniform(seed, cellId, step, stream1);
    const u2 = counterUniform(seed, cellId, step, stream2);
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function headSpread(fuelId, fuelLoadKgM2, moisture, windSpeedMs, windToDeg, slopeRad, downslopeAspectRad) {
    const fuel = getFuel(fuelId);
    const fl = Math.max(0, Number(fuelLoadKgM2));
    const moist = Math.max(0, Number(moisture));
    const ws = Math.max(0, Number(windSpeedMs));
    const slp = Math.min(Math.PI / 2 - 1e-6, Math.max(0, Number(slopeRad ?? 0)));
    const asp = Number(downslopeAspectRad ?? 0);
    if (!fuel.burnable || fl <= 0 || moist >= fuel.m_ext) return { rate: 0, heading: null, rxnIntBtus: 0 };

    const w0 = fl * M2_TO_FT2;
    const depth = fuel.depth_m * M_TO_FT;
    const sigma = fuel.sav_m_inv * M_INV_TO_FT_INV;
    const rhoP = fuel.rho_p * KG_M3_TO_LB_FT3;
    const heat = fuel.heat_kj * KJ_KG_TO_BTU_LB;
    const rhoB = w0 / depth;
    const beta = rhoB / rhoP;
    const betaOpt = 3.348 * Math.pow(sigma, -0.8189);
    const rxnA = 1.0 / (4.774 * Math.pow(sigma, 0.1) - 7.27);
    const rxnMax = Math.pow(sigma, 1.5) / (495.0 + 0.0594 * Math.pow(sigma, 1.5));
    const ratioB = Math.max(beta / betaOpt, 1e-12);
    const rxnVel = rxnMax * Math.pow(ratioB, rxnA) * Math.exp(rxnA * (1.0 - ratioB));
    const mr = moist / fuel.m_ext;
    const mDamp = Math.max(0, 1.0 - 2.59 * mr + 5.11 * mr * mr - 3.52 * mr * mr * mr);
    const minDamp = 0.174 * Math.pow(fuel.eff_min, -0.19);
    // Rothermel (1972) Eq. 24: net fuel loading excludes total inorganic mineral content S_T.
    const netLoad = w0 * (1.0 - fuel.tot_min);
    const rxnInt = rxnVel * netLoad * heat * mDamp * minDamp;
    const propFlux = Math.exp((0.792 + 0.681 * Math.sqrt(sigma)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma);
    const effHeat = Math.exp(-138.0 / sigma);
    const heatIgn = 250.0 + 1116.0 * moist;
    const windC = 7.47 * Math.exp(-0.133 * Math.pow(sigma, 0.55));
    const windB = 0.02526 * Math.pow(sigma, 0.54);
    const windE = 0.715 * Math.exp(-3.59e-4 * sigma);
    const windFtMin = ws * MPS_TO_FT_MIN;
    const windFactor = windFtMin > 0 ? windC * Math.pow(windFtMin, windB) * Math.pow(beta / betaOpt, -windE) : 0;
    const slopeFactor = 5.275 * Math.pow(beta, -0.3) * Math.pow(Math.tan(slp), 2);
    const rateFtMin = (rxnInt * propFlux * (1.0 + windFactor + slopeFactor)) / (rhoB * effHeat * heatIgn);
    const rateMMin = Math.max(0, rateFtMin / M_TO_FT);
    const wRad = ((windToDeg % 360) * Math.PI) / 180;
    const upRad = asp + Math.PI;
    const east = windFactor * Math.sin(wRad) + slopeFactor * Math.sin(upRad);
    const north = windFactor * Math.cos(wRad) + slopeFactor * Math.cos(upRad);
    const heading = Math.hypot(east, north) <= 1e-14 ? null : (((Math.atan2(east, north) * 180) / Math.PI) + 360) % 360;
    return { rate: rateMMin, heading, rxnIntBtus: rxnInt };
  }

  function directionalSpreadMMin(fuelId, fuelLoad, moist, ws, wto, slopeRad, aspRad, bearingDeg, lbr) {
    const h = headSpread(fuelId, fuelLoad, moist, ws, wto, slopeRad, aspRad);
    if (h.heading === null || lbr <= 1.0) return h.rate;
    const ecc = Math.sqrt(1.0 - 1.0 / (lbr * lbr));
    const ang = ((bearingDeg - h.heading) * Math.PI) / 180;
    return (h.rate * (1.0 - ecc)) / Math.max(1e-4, 1.0 - ecc * Math.cos(ang));
  }

  function estimateByramKwM(fuelId, fuelLoad, rateMMin) {
    const fuel = getFuel(fuelId);
    const rMs = Math.max(0, rateMMin) / 60.0;
    return fuel.heat_kj * Math.max(0, fuelLoad) * rMs; // kJ/kg * kg/m2 * m/s = kW/m
  }

  function moistureFromRhTemp(rhPct, tempC, precipMm) {
    const rhVal = rhPct ?? 40;
    const tcVal = tempC ?? 22;
    const prVal = precipMm ?? 0;
    const rh = Math.min(100, Math.max(5, Number(rhVal)));
    const tc = Number(tcVal);
    const pr = Math.max(0, Number(prVal));
    const eqm = 0.03 + 0.0021 * rh - 0.0008 * (tc - 20) + 0.04 * Math.min(pr, 3);
    return Math.min(0.42, Math.max(0.035, eqm));
  }

  function rasterizeRingsToGrid(ringsList, lon0, lat0, rows, cols, cellM) {
    const lat0R = (lat0 * Math.PI) / 180;
    const mLat = 111132.92 - 559.82 * Math.cos(2 * lat0R) + 1.175 * Math.cos(4 * lat0R);
    const mLon = 111412.84 * Math.cos(lat0R) - 93.5 * Math.cos(3 * lat0R);
    const halfW = (cols * cellM) / 2;
    const halfH = (rows * cellM) / 2;
    const mask = new Uint8Array(rows * cols);
    const polysM = ringsList.map((ring) => ring.map(([lo, la]) => [(lo - lon0) * mLon, (la - lat0) * mLat]));

    function insideRing(x, y, poly) {
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i][0], yi = poly[i][1];
        const xj = poly[j][0], yj = poly[j][1];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / ((yj - yi) || 1e-12) + xi) inside = !inside;
      }
      return inside;
    }
    for (let r = 0; r < rows; r++) {
      const y = halfH - (r + 0.5) * cellM;
      for (let c = 0; c < cols; c++) {
        const x = -halfW + (c + 0.5) * cellM;
        for (let p = 0; p < polysM.length; p++) {
          if (insideRing(x, y, polysM[p])) { mask[r * cols + c] = 1; break; }
        }
      }
    }
    // Guarantee at least the centroid cell is ignited if polygon was smaller than 1 cell
    if (!mask.some((v) => v === 1)) {
      const cr = Math.floor(rows / 2), cc = Math.floor(cols / 2);
      mask[cr * cols + cc] = 1;
    }
    return { mask, mLon, mLat, halfW, halfH };
  }

  function runSingleMember({
    rows, cols, cellM, dtMin, nSteps, initMask, weatherFn,
    fuelId, fuelLoad, moistureBase, slopeRad, aspRad, lbr, rosScale, suppressMask,
  }) {
    const N = rows * cols;
    const fuel = getFuel(fuelId);
    const state = new Int8Array(N); // 0 unburned, 1 burning, 2 burned, 3 contained
    const arr = new Float32Array(N).fill(Infinity);
    const burnout = new Float32Array(N).fill(Infinity);
    const edgeProg = new Float32Array(16 * N);
    const stateHist = [];

    for (let i = 0; i < N; i++) {
      if (suppressMask && suppressMask[i]) state[i] = 3;
      else if (initMask[i]) { state[i] = 1; arr[i] = 0; burnout[i] = fuel.burn_dur_min; }
    }
    let maxByram = 0;
    let headRateLast = 0;
    let headingLast = null;

    for (let k = 0; k < nSteps; k++) {
      const t0 = k * dtMin;
      const wx = weatherFn(k);
      const moist = Math.max(0.02, wx.moisture != null ? wx.moisture : moistureBase);
      const h = headSpread(fuelId, fuelLoad, moist, wx.ws_ms, wx.wto_deg, slopeRad, aspRad);
      const effHead = h.rate * rosScale;
      // Adaptive CFL substeps matching m2-physics/py/engine.py:427
      const subN = Math.max(5, Math.ceil((effHead * dtMin) / (0.5 * cellM)));
      const subDt = dtMin / subN;
      headRateLast = effHead;
      headingLast = h.heading;
      const byram = estimateByramKwM(fuelId, fuelLoad, effHead);
      if (byram > maxByram) maxByram = byram;
      const ecc = h.heading === null || lbr <= 1.0 ? 0 : Math.sqrt(1.0 - 1.0 / (lbr * lbr));
      const dirRates = NBR_META.map((nb) => {
        if (effHead <= 0) return 0;
        const df = ecc === 0 ? 1.0 : (1.0 - ecc) / Math.max(1e-4, 1.0 - ecc * Math.cos(((nb.bearingDeg - h.heading) * Math.PI) / 180));
        return (effHead * df) / (nb.distUnits * cellM);
      });

      for (let sub = 0; sub < subN; sub++) {
        const ss = t0 + sub * subDt;
        const cand = new Float32Array(N).fill(Infinity);
        for (let i = 0; i < N; i++) {
          if (state[i] === 1 && burnout[i] <= ss) state[i] = 2;
        }
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const si = r * cols + c;
            if (state[si] !== 1) continue;
            for (let ni = 0; ni < 16; ni++) {
              const rateFrac = dirRates[ni];
              if (rateFrac <= 0) continue;
              const nr = r + NBR_META[ni].dr;
              const nc = c + NBR_META[ni].dc;
              if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
              const di = nr * cols + nc;
              if (state[di] !== 0) continue;
              const ei = ni * N + si;
              const prev = edgeProg[ei];
              const nextP = prev + rateFrac * subDt;
              if (nextP >= 1.0) {
                const tHit = ss + Math.max(0, 1.0 - prev) / Math.max(rateFrac, 1e-8);
                if (tHit < cand[di]) cand[di] = tHit;
                edgeProg[ei] = 1.0;
              } else {
                edgeProg[ei] = nextP;
              }
            }
          }
        }
        for (let i = 0; i < N; i++) {
          if (state[i] === 0 && Number.isFinite(cand[i])) {
            state[i] = 1; arr[i] = cand[i]; burnout[i] = cand[i] + fuel.burn_dur_min;
          }
        }
      }
      stateHist.push(new Int8Array(state));
    }

    let affected = 0;
    for (let i = 0; i < N; i++) if (state[i] === 1 || state[i] === 2) affected++;
    return { state, stateHist, arr, affectedHa: (affected * cellM * cellM) / 10000.0, maxByramKwM: maxByram, headRateMMin: headRateLast, headingDeg: headingLast };
  }

  function runEnsembleForecast(opts) {
    const tStart = performance.now();
    const {
      rows = 32, cols = 32, cellM = 100, dtMin = 10, nSteps = 6,
      initMask, baseWeather, fuelId = 2, fuelLoad = 0.85, slopeRad = 0.08, aspRad = 0.0,
      rosScaleMean = 0.40, rosLogSigma = 0.35, nMembers = 24, seed = 42, lbr = 2.0,
    } = opts;
    const seed64 = BigInt(Math.max(0, Math.trunc(Number(seed ?? 0))));
    const N = rows * cols;
    const burnCount = new Float32Array(N);
    const arrSum = new Float32Array(N);
    const arrCnt = new Uint16Array(N);
    const memberAreas = [];
    const memberArrs = [];
    let maxByram = 0;
    let headingDeg = null;
    let meanHeadRate = 0;

    for (let m = 0; m < nMembers; m++) {
      const ctrl = m === 0;
      const du = ctrl ? 0 : counterNormal(seed64, m, 0, 10, 11) * 1.4;
      const dv = ctrl ? 0 : counterNormal(seed64, m, 1, 10, 11) * 1.4;
      const mMult = ctrl ? 1 : Math.min(1.85, Math.max(0.55, Math.exp(counterNormal(seed64, m, 2, 10, 11) * 0.16)));
      const flMult = ctrl ? 1 : Math.min(1.85, Math.max(0.55, Math.exp(counterNormal(seed64, m, 3, 10, 11) * 0.16)));
      const rMult = rosScaleMean * (ctrl ? 1 : Math.min(3.5, Math.max(0.25, Math.exp(counterNormal(seed64, m, 4, 10, 11) * rosLogSigma))));
      const res = runSingleMember({
        rows, cols, cellM, dtMin, nSteps, initMask,
        fuelId, fuelLoad: fuelLoad * flMult, slopeRad, aspRad, lbr, rosScale: rMult,
        moistureBase: 0.08,
        weatherFn: (k) => {
          const w = baseWeather[Math.min(k, baseWeather.length - 1)];
          const rad = (((w.wto_deg ?? 0) * Math.PI) / 180);
          const u = (w.ws_ms ?? 0) * Math.sin(rad) + du;
          const v = (w.ws_ms ?? 0) * Math.cos(rad) + dv;
          const ws = Math.hypot(u, v);
          const wto = (((Math.atan2(u, v) * 180) / Math.PI) + 360) % 360;
          const moist = Math.max(0.03, moistureFromRhTemp(w.rh_pct, w.temp_c, w.precip_mm) * mMult);
          return { ws_ms: ws, wto_deg: wto, moisture: moist };
        },
      });
      memberAreas.push(res.affectedHa);
      memberArrs.push(res.arr);
      if (res.maxByramKwM > maxByram) maxByram = res.maxByramKwM;
      if (ctrl) { headingDeg = res.headingDeg; meanHeadRate = res.headRateMMin; }
      for (let i = 0; i < N; i++) {
        if (res.state[i] === 1 || res.state[i] === 2) burnCount[i] += 1;
        if (Number.isFinite(res.arr[i])) { arrSum[i] += res.arr[i]; arrCnt[i] += 1; }
      }
    }

    const burnProb = new Float32Array(N);
    const arrP20 = new Float32Array(N).fill(Infinity);
    const arrP50 = new Float32Array(N).fill(Infinity);
    const arrP80 = new Float32Array(N).fill(Infinity);
    for (let i = 0; i < N; i++) {
      burnProb[i] = burnCount[i] / nMembers;
      if (arrCnt[i] >= Math.max(2, Math.floor(nMembers * 0.15))) {
        const vals = [];
        for (let m = 0; m < nMembers; m++) vals.push(Number.isFinite(memberArrs[m][i]) ? memberArrs[m][i] : Infinity);
        vals.sort((a, b) => a - b);
        arrP20[i] = vals[Math.floor(0.20 * (nMembers - 1))];
        arrP50[i] = vals[Math.floor(0.50 * (nMembers - 1))];
        arrP80[i] = vals[Math.floor(0.80 * (nMembers - 1))];
      }
    }
    const sortedA = [...memberAreas].sort((a, b) => a - b);
    const q = (p) => {
      const pos = p * (sortedA.length - 1);
      const lo = Math.floor(pos);
      const hi = Math.ceil(pos);
      return sortedA[lo] + (sortedA[hi] - sortedA[lo]) * (pos - lo);
    };
    return {
      rows, cols, cellM, dtMin, nSteps,
      burnProb: Array.from(burnProb),
      arrP20: Array.from(arrP20, (v) => (Number.isFinite(v) ? +v.toFixed(1) : null)),
      arrP50: Array.from(arrP50, (v) => (Number.isFinite(v) ? +v.toFixed(1) : null)),
      arrP80: Array.from(arrP80, (v) => (Number.isFinite(v) ? +v.toFixed(1) : null)),
      areaQ05Ha: +q(0.05).toFixed(2),
      areaQ50Ha: +q(0.50).toFixed(2),
      areaQ95Ha: +q(0.95).toFixed(2),
      maxByramKwM: +maxByram.toFixed(1),
      headRateMMin: +meanHeadRate.toFixed(2),
      headingDeg: headingDeg === null ? null : +headingDeg.toFixed(1),
      nMembers,
      execMs: +(performance.now() - tStart).toFixed(1),
      device: "browser_cpu_js",
    };
  }

  function requiredActionMinutes(r, c, assets, cellM, crewSpeedMMin = 80, buildRateMMin = 15, egressMin = 5) {
    let minCells = Infinity;
    for (const [ar, ac] of assets) {
      const d = Math.hypot(r - ar, c - ac);
      if (d < minCells) minCells = d;
    }
    const distM = Number.isFinite(minCells) ? minCells * cellM : cellM * 5;
    const travelMin = distM / crewSpeedMMin;
    const buildMin = cellM / buildRateMMin;
    return travelMin + buildMin + egressMin;
  }

  // Exact Dinic max-flow for primal node-split s-t vertex-cut (separates burning cells from assets)
  function solveMinCutPlan({
    rows, cols, burningMask, assets, arrP20, safetyMarginFrac = 0.25,
    nCrews = 3, crewCapacity = 10, nEngines = 2, nAirDrops = 1, maxByramKwM = 600,
    cellM = 100,
  }) {
    const t0 = performance.now();
    const N = rows * cols;
    const S = 2 * N;
    const T = 2 * N + 1;
    const V = 2 * N + 2;
    const adj = Array.from({ length: V }, () => []);
    const addEdge = (u, v, cap) => {
      const a = { to: v, rev: adj[v].length, cap };
      const b = { to: u, rev: adj[u].length, cap: 0 };
      adj[u].push(a); adj[v].push(b);
    };
    const assetSet = new Set(assets.map(([r, c]) => r * cols + c));
    const INF = 1e6;

    // Node capacities: burning or asset nodes cannot be cut; infeasible late cells get high penalty
    const totalLineBudget = nCrews * crewCapacity;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const uIn = 2 * i, uOut = 2 * i + 1;
        if (burningMask[i]) {
          addEdge(S, uIn, INF); addEdge(uIn, uOut, INF);
        } else if (assetSet.has(i)) {
          addEdge(uIn, uOut, INF); addEdge(uOut, T, INF);
        } else {
          const p20 = arrP20 && arrP20[i] != null ? arrP20[i] : 9999;
          const reqMin = requiredActionMinutes(r, c, assets, cellM);
          const feasible = p20 >= reqMin * (1 + safetyMarginFrac);
          const cap = feasible ? 1.0 : 40.0;
          addEdge(uIn, uOut, cap);
        }
        const nbrs = [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]];
        for (const [nr, nc] of nbrs) {
          if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
            addEdge(uOut, 2 * (nr * cols + nc), INF);
          }
        }
      }
    }

    const level = new Int32Array(V);
    const iter = new Int32Array(V);
    function bfs() {
      level.fill(-1);
      const q = [S]; level[S] = 0;
      for (let qi = 0; qi < q.length; qi++) {
        const u = q[qi];
        for (const e of adj[u]) {
          if (e.cap > 1e-9 && level[e.to] < 0) { level[e.to] = level[u] + 1; q.push(e.to); }
        }
      }
      return level[T] >= 0;
    }
    function dfs(u, pushed) {
      if (u === T || pushed < 1e-9) return pushed;
      for (; iter[u] < adj[u].length; iter[u]++) {
        const e = adj[u][iter[u]];
        if (e.cap > 1e-9 && level[e.to] === level[u] + 1) {
          const tr = dfs(e.to, Math.min(pushed, e.cap));
          if (tr > 1e-9) {
            e.cap -= tr; adj[e.to][e.rev].cap += tr; return tr;
          }
        }
      }
      return 0;
    }
    let flow = 0;
    while (bfs()) {
      iter.fill(0);
      let pushed;
      while ((pushed = dfs(S, INF)) > 1e-9) flow += pushed;
    }
    // Extract S-reachable vertices
    const vis = new Uint8Array(V);
    const q = [S]; vis[S] = 1;
    for (let qi = 0; qi < q.length; qi++) {
      const u = q[qi];
      for (const e of adj[u]) {
        if (e.cap > 1e-9 && !vis[e.to]) { vis[e.to] = 1; q.push(e.to); }
      }
    }
    const cutCells = [];
    for (let i = 0; i < N; i++) {
      if (vis[2 * i] && !vis[2 * i + 1] && !burningMask[i] && !assetSet.has(i)) {
        const r = Math.floor(i / cols), c = i % cols;
        const p20 = arrP20 && arrP20[i] != null ? arrP20[i] : null;
        const reqMin = +requiredActionMinutes(r, c, assets, cellM).toFixed(1);
        cutCells.push({ r, c, p20_min: p20, req_min: reqMin, feasible: p20 === null || p20 >= reqMin * (1 + safetyMarginFrac) });
      }
    }
    cutCells.sort((a, b) => (a.p20_min ?? 999) - (b.p20_min ?? 999));
    const byramRegime = maxByramKwM < 346 ? "low" : maxByramKwM < 1730 ? "moderate" : "extreme";
    const allowedTactics = byramRegime === "low" ? ["direct_attack", "build_line", "drop", "observe"]
      : byramRegime === "moderate" ? ["build_line", "drop", "observe"] : ["drop", "observe", "indirect_line"];
    const allocatedLine = cutCells.slice(0, totalLineBudget);
    const unallocated = Math.max(0, cutCells.length - allocatedLine.length);

    // Build simulated unit assignments (crews, engines, aerial drop)
    const units = [];
    let ptr = 0;
    for (let u = 0; u < nCrews; u++) {
      const chunk = allocatedLine.slice(ptr, ptr + crewCapacity);
      ptr += chunk.length;
      const anchor = chunk[0] || { r: Math.floor(rows * 0.2), c: Math.floor(cols * 0.8), feasible: true };
      const allFeas = chunk.every((x) => x.feasible);
      const action = chunk.length ? (byramRegime === "extreme" ? "indirect_line" : "build_line") : "hold";
      const safetyOk = action === "hold" ? true : (byramRegime !== "extreme" && allFeas);
      units.push({
        unit_id: `C${u + 1}`, unit_type: "Hand Crew", action,
        start_rc: [Math.min(rows - 1, anchor.r + 2), Math.max(0, anchor.c - 2)],
        target_rc: [anchor.r, anchor.c],
        cells: chunk.map((x) => [x.r, x.c]),
        safety_ok: safetyOk,
        rationale: chunk.length
          ? `Assigned ${chunk.length} primal s-t vertex-cut cells (Byram=${byramRegime}${safetyOk ? "" : ", SAFETY GATED"})`
          : "No remaining vertex-cut cells inside budget",
      });
    }
    for (let e = 0; e < nEngines; e++) {
      const idx = Math.min(Math.max(0, cutCells.length - 1), e * 3);
      const tgt = cutCells[idx] || { r: Math.floor(rows / 2), c: Math.floor(cols / 2), feasible: true };
      const engSafe = byramRegime !== "extreme" && Boolean(tgt.feasible);
      units.push({
        unit_id: `E${e + 1}`, unit_type: "Engine", action: byramRegime === "low" ? "direct_attack" : "observe",
        start_rc: [Math.max(0, tgt.r - 3), Math.min(cols - 1, tgt.c + 2)],
        target_rc: [tgt.r, tgt.c],
        cells: [[tgt.r, tgt.c]],
        safety_ok: engSafe,
        rationale: byramRegime === "low"
          ? "Direct attack allowed under Byram low threshold (<346 kW/m [VERIFY])"
          : byramRegime === "extreme"
            ? `Byram extreme (${maxByramKwM.toFixed(0)} kW/m): direct attack gated off; standoff/override required`
            : `Byram ${byramRegime} (${maxByramKwM.toFixed(0)} kW/m): direct attack gated off; assigned to scout/structure protection`,
      });
    }
    for (let a = 0; a < nAirDrops; a++) {
      const hot = cutCells[0] || { r: Math.floor(rows / 2), c: Math.floor(cols / 2), feasible: true };
      const dropSafe = byramRegime !== "extreme" && Boolean(hot.feasible);
      units.push({
        unit_id: `A${a + 1}`, unit_type: "Aerial Drop", action: "drop",
        start_rc: [1, Math.min(cols - 2, hot.c)],
        target_rc: [hot.r, hot.c],
        cells: [[hot.r, hot.c]],
        safety_ok: dropSafe,
        rationale: dropSafe
          ? "Retardant/water drop on earliest-arrival bottleneck cell protecting downstream assets"
          : `Byram ${byramRegime}: aerial drop requires incident commander override (turbulence/ineffective risk)`,
      });
    }
    const protectedEst = unallocated === 0 ? assets.length : Math.max(0, +(assets.length * (allocatedLine.length / Math.max(1, cutCells.length))).toFixed(1));
    const expectedLossJ = +(((assets.length - protectedEst) * 25.0) + (cutCells.length * 0.4) + (unallocated * 4.5)).toFixed(2);
    return {
      solver: "browser_js_dinic_primal_vertex_cut",
      provenance: "SIMULATED_PLANNING_NOT_LIVE_DISPATCH",
      byram_regime: byramRegime,
      max_byram_kw_m: +maxByramKwM.toFixed(1),
      allowed_tactics: allowedTactics,
      min_cut_size: cutCells.length,
      allocated_cells: allocatedLine.length,
      unallocated_gap_cells: unallocated,
      max_flow_value: +flow.toFixed(2),
      assets_total: assets.length,
      assets_protected_est: protectedEst,
      expected_loss_J: expectedLossJ,
      cut_cells: cutCells,
      units,
      line_km: +((allocatedLine.length * cellM) / 1000).toFixed(2),
      exec_ms: +(performance.now() - t0).toFixed(1),
      safety_note: "Encoded M3 simulator rules only (Byram thresholds [VERIFY] 346/1730 kW/m) — NOT real-world firefighting certification.",
    };
  }

  global.KAIROSEngine = {
    FUEL_TABLE,
    getFuel,
    splitmix64,
    counterNoise,
    counterUniform,
    counterNormal,
    headSpread,
    directionalSpreadMMin,
    estimateByramKwM,
    moistureFromRhTemp,
    rasterizeRingsToGrid,
    runSingleMember,
    runEnsembleForecast,
    solveMinCutPlan,
  };
})(window);
