// S6: Canvas 2D layer renderers with explicit provenance tags.
import type { LayerMeta } from "./types.ts";

export const UI_LAYERS: LayerMeta[] = [
  { key: "hillshade", label: "Hillshade", tag: "derived" },
  { key: "fuel", label: "Fuel Load", tag: "simulated" },
  { key: "moisture", label: "Dead Moisture", tag: "simulated" },
  { key: "wind", label: "Wind Field (to)", tag: "forecast" },
  { key: "burn_prob", label: "Burn Prob / Vuln", tag: "derived" },
  { key: "posterior_ghost", label: "Burn Prob Band [0.45–0.85] (proxy)", tag: "derived" },
  { key: "trust", label: "Trust Overlay", tag: "derived" },
  { key: "firelines", label: "Firelines / Suppressed", tag: "simulated" },
  { key: "units", label: "Units & Paths", tag: "simulated" },
];

export interface RenderInput {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  rows: number;
  cols: number;
  stateGrid: number[][];
  unitsTick: number[][];
  unitsHistory: number[][][];
  elevation: number[][];
  fuelLoad: number[][];
  mDead: number[][];
  trust: number[][];
  roadMask?: number[][];
  waterMask?: number[][];
  burnProb: number[][];
  windSpeedMs: number;
  windToDeg: number;
  activeLayers: Record<string, boolean>;
  killedUnits: Set<number>;
}

export function renderFireCanvas(inp: RenderInput): void {
  const { ctx, width, height, rows, cols } = inp;
  const cw = width / cols;
  const ch = height / rows;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#12161c";
  ctx.fillRect(0, 0, width, height);

  // Base terrain / hillshade / fuel / moisture / burn_prob / trust
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let fill = "#20262e";
      if (inp.activeLayers.hillshade && inp.elevation[r]) {
        // Simple NW-illuminated gradient hillshade (sun azimuth 315 deg)
        const e = inp.elevation[r][c];
        const eL = inp.elevation[r][Math.max(0, c - 1)] ?? e;
        const eR = inp.elevation[r][Math.min(cols - 1, c + 1)] ?? e;
        const eU = inp.elevation[Math.max(0, r - 1)]?.[c] ?? e;
        const eD = inp.elevation[Math.min(rows - 1, r + 1)]?.[c] ?? e;
        const dzdx = (eR - eL) * 0.5;
        const dzdy = (eD - eU) * 0.5;
        const slopeShade = (dzdx * -0.7071 + dzdy * -0.7071) * 0.8;
        const shade = Math.max(25, Math.min(220, Math.round(80 + (e - 100) * 0.28 + slopeShade * 8)));
        fill = `rgb(${Math.max(0, shade - 8)}, ${shade}, ${Math.max(0, shade - 4)})`;
      }
      ctx.fillStyle = fill;
      ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);

      if (inp.roadMask?.[r]?.[c]) {
        ctx.fillStyle = "rgba(180, 185, 195, 0.55)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
      if (inp.waterMask?.[r]?.[c]) {
        ctx.fillStyle = "rgba(41, 128, 185, 0.65)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }

      if (inp.activeLayers.fuel && inp.fuelLoad[r]) {
        const v = Math.min(1, inp.fuelLoad[r][c] / 3.0);
        ctx.fillStyle = `rgba(92, 148, 72, ${(0.12 + 0.35 * v).toFixed(2)})`;
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
      if (inp.activeLayers.moisture && inp.mDead[r]) {
        const v = Math.min(1, inp.mDead[r][c] / 0.35);
        ctx.fillStyle = `rgba(52, 152, 219, ${(0.08 + 0.4 * v).toFixed(2)})`;
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
      if (inp.activeLayers.burn_prob && inp.burnProb[r]) {
        const p = inp.burnProb[r][c];
        if (p > 0.1) {
          ctx.fillStyle = `rgba(243, 156, 18, ${(0.45 * p).toFixed(2)})`;
          ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
        }
      }
      if (inp.activeLayers.posterior_ghost && inp.burnProb[r]) {
        const p = inp.burnProb[r][c];
        if (p >= 0.45 && p <= 0.85) {
          ctx.strokeStyle = "rgba(155, 89, 182, 0.75)";
          ctx.lineWidth = 1;
          ctx.strokeRect(c * cw + 1, r * ch + 1, cw - 2, ch - 2);
        }
      }
      if (inp.activeLayers.trust && inp.trust[r]) {
        const t = inp.trust[r][c];
        if (t < 0.75) {
          ctx.fillStyle = `rgba(231, 76, 60, ${((0.75 - t) * 0.45).toFixed(2)})`;
          ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
        }
      }

      // Fire state overlay
      const st = inp.stateGrid[r]?.[c] ?? 0;
      if (st === 1) {
        ctx.fillStyle = "rgba(255, 87, 34, 0.90)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      } else if (st === 2) {
        ctx.fillStyle = "rgba(44, 44, 44, 0.85)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      } else if (st === 3 && inp.activeLayers.firelines) {
        ctx.fillStyle = "rgba(46, 204, 113, 0.85)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      } else if (st === 4) {
        ctx.fillStyle = "rgba(41, 128, 185, 0.80)";
        ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
  }

  // Wind arrows (wind_to_deg: 0=N clockwise)
  if (inp.activeLayers.wind) {
    const rad = (inp.windToDeg * Math.PI) / 180;
    const dx = Math.sin(rad);
    const dy = -Math.cos(rad);
    const len = Math.min(cw, ch) * (0.9 + inp.windSpeedMs * 0.08);
    ctx.strokeStyle = "rgba(236, 240, 241, 0.55)";
    ctx.lineWidth = 1.2;
    for (let r = 2; r < rows; r += 4) {
      for (let c = 2; c < cols; c += 4) {
        const cx = (c + 0.5) * cw;
        const cy = (r + 0.5) * ch;
        ctx.beginPath();
        ctx.moveTo(cx - dx * len * 0.4, cy - dy * len * 0.4);
        ctx.lineTo(cx + dx * len * 0.6, cy + dy * len * 0.6);
        ctx.stroke();
      }
    }
  }

  // Unit paths & markers
  if (inp.activeLayers.units && inp.unitsHistory.length > 0) {
    const nUnits = inp.unitsTick.length;
    for (let u = 0; u < nUnits; u++) {
      if (inp.killedUnits.has(u)) continue;
      ctx.strokeStyle = "rgba(52, 211, 153, 0.75)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      inp.unitsHistory.forEach((frame, idx) => {
        const pos = frame[u];
        if (!pos) return;
        const px = (pos[1] + 0.5) * cw;
        const py = (pos[0] + 0.5) * ch;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      const cur = inp.unitsTick[u];
      if (cur) {
        const px = (cur[1] + 0.5) * cw;
        const py = (cur[0] + 0.5) * ch;
        ctx.fillStyle = "#10b981";
        ctx.beginPath();
        ctx.arc(px, py, Math.max(3.5, Math.min(cw, ch) * 0.35), 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#0b1218";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }
}
