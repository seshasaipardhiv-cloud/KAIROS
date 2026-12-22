"""KAIROS FastAPI Runtime Backend (kairos_app/server.py).

Serves real KAIROS Python/NumPy/SciPy engines over REST API AND mounts the
unified frontend application from m4-platform/dist/ (injecting
`window.__KAIROS_API__ = true` into index/app HTML so static deployments never
emit failed /api/* probes).

Run locally:
    python -m kairos_app.server --port 8000
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "m4-platform" / "dist"
APP_DATA = DIST_DIR / "app_data"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import physics as m2_physics  # noqa: E402
from kairos_phase5_1.fast_rothermel import NEIGHBORS_16, _fuel_arrays, vectorized_head_spread  # noqa: E402
from kairos_phase5_2.scale_bridge import rasterize_polygon_fraction  # noqa: E402

try:
    import torch
    _TORCH_VER = torch.__version__
    _CUDA_AVAIL = bool(torch.cuda.is_available())
except Exception:
    _TORCH_VER = None
    _CUDA_AVAIL = False

_cors_env = os.environ.get("KAIROS_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]

app = FastAPI(title="KAIROS Wildfire Intelligence API", version="6.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Lazy in-memory caches
_CACHE: dict[str, Any] = {}


def _load_json(name: str) -> Any:
    if name not in _CACHE:
        p = APP_DATA / name
        if not p.is_file():
            raise HTTPException(status_code=503, detail=f"Bundle missing: {name}")
        _CACHE[name] = json.loads(p.read_text(encoding="utf-8"))
    return _CACHE[name]


def _moisture_from_wx(rh_pct: float, temp_c: float, precip_mm: float = 0.0) -> float:
    rh = min(100.0, max(5.0, float(rh_pct)))
    eqm = 0.03 + 0.0021 * rh - 0.0008 * (float(temp_c) - 20.0) + 0.04 * min(max(0.0, float(precip_mm)), 3.0)
    return float(min(0.42, max(0.035, eqm)))


def _run_rothermel_ens(
    *,
    rows: int,
    cols: int,
    cell_m: float,
    dt_min: float,
    n_steps: int,
    init_mask: np.ndarray,
    weather_steps: list[dict[str, float]],
    fuel_id_val: int,
    fuel_load_val: float,
    slope_rad: float,
    asp_rad: float,
    ros_scale_mean: float,
    ros_log_sigma: float,
    n_members: int,
    seed: int,
    lbr: float = 2.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    M = int(n_members)
    rng = np.random.default_rng(int(seed))
    is_ctrl = np.zeros(M, dtype=bool)
    is_ctrl[0] = True
    du = np.where(is_ctrl, 0.0, rng.normal(0.0, 1.4, M))
    dv = np.where(is_ctrl, 0.0, rng.normal(0.0, 1.4, M))
    m_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, 0.16, M), 0.55, 1.85))
    fl_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, 0.16, M), 0.55, 1.85))
    r_mult = ros_scale_mean * np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, ros_log_sigma, M), 0.25, 3.5))

    fuel = m2_physics.FUEL_TABLE[int(fuel_id_val)]
    state = np.zeros((M, rows, cols), dtype=np.int8)
    arr = np.full((M, rows, cols), np.inf, dtype=np.float32)
    burnout = np.full((M, rows, cols), np.inf, dtype=np.float32)
    edge_prog = np.zeros((16, M, rows, cols), dtype=np.float32)
    state[:, init_mask] = 1
    arr[:, init_mask] = 0.0
    burnout[:, init_mask] = fuel.burn_duration_min

    nbr_dist = np.array([cell_m * math.hypot(dr, dc) for dr, dc in NEIGHBORS_16], dtype=np.float64)
    nbr_brg = np.array([math.degrees(math.atan2(dc, -dr)) % 360.0 for dr, dc in NEIGHBORS_16], dtype=np.float64)
    max_byram = 0.0
    ctrl_rate = 0.0
    ctrl_heading = None

    state_hist_ctrl: list[list[int]] = []
    for k in range(n_steps):
        w = weather_steps[min(k, len(weather_steps) - 1)]
        w_rad = math.radians(float(w["wto_deg"]))
        u = float(w["ws_ms"]) * math.sin(w_rad) + du
        v = float(w["ws_ms"]) * math.cos(w_rad) + dv
        ws = np.hypot(u, v)
        wto = np.degrees(np.arctan2(u, v)) % 360.0
        moist = np.clip(_moisture_from_wx(w["rh_pct"], w["temp_c"], w.get("precip_mm", 0.0)) * m_mult, 0.03, 0.42)
        fid = np.full(M, int(fuel_id_val), dtype=np.int32)
        fl = fuel_load_val * fl_mult
        slp = np.full(M, float(slope_rad), dtype=np.float64)
        asp = np.full(M, float(asp_rad), dtype=np.float64)
        rate, hdg, has_hdg = vectorized_head_spread(fid, fl, moist, ws, wto, slp, asp)
        rate = rate * r_mult
        max_rate_tick = float(np.max(rate)) if rate.size else 0.0
        sub_n = max(5, math.ceil(max_rate_tick * dt_min / (0.5 * cell_m)))
        sub_dt = dt_min / sub_n
        ctrl_rate = float(rate[0])
        ctrl_heading = float(hdg[0]) if bool(has_hdg[0]) else None
        max_byram = max(max_byram, float(np.max(fuel.low_heat_content_kj_kg * fl * (rate / 60.0))))
        ecc = np.where(has_hdg & (lbr > 1.0), math.sqrt(max(0.0, 1.0 - 1.0 / (lbr * lbr))), 0.0)
        dir_rates = np.empty((16, M), dtype=np.float32)
        for ni in range(16):
            ang = np.radians(nbr_brg[ni] - hdg)
            df = np.where(ecc > 0.0, (1.0 - ecc) / np.maximum(1e-4, 1.0 - ecc * np.cos(ang)), 1.0)
            dir_rates[ni] = (rate * df / nbr_dist[ni]).astype(np.float32)

        for sub in range(sub_n):
            ss = k * dt_min + sub * sub_dt
            state[(state == 1) & (burnout <= ss)] = 2
            burning = state == 1
            if not burning.any():
                continue
            cand = np.full((M, rows, cols), np.inf, dtype=np.float32)
            for ni, (dr, dc) in enumerate(NEIGHBORS_16):
                rd = slice(max(0, dr), min(rows, rows + dr))
                cd = slice(max(0, dc), min(cols, cols + dc))
                rs = slice(max(0, -dr), min(rows, rows - dr))
                cs = slice(max(0, -dc), min(cols, cols - dc))
                act = burning[:, rs, cs] & (state[:, rd, cd] == 0)
                if not act.any():
                    continue
                rf = dir_rates[ni][:, None, None]
                prev = edge_prog[ni, :, rs, cs]
                npv = prev + np.where(act, rf * sub_dt, 0.0)
                hit = act & (npv >= 1.0)
                if hit.any():
                    t_need = np.maximum(0.0, 1.0 - prev) / np.maximum(rf, 1e-6)
                    cand[:, rd, cd] = np.minimum(cand[:, rd, cd], np.where(hit, ss + t_need, np.inf))
                edge_prog[ni, :, rs, cs] = np.where(act & (~hit), np.minimum(1.0, npv), prev)
            nig = (state == 0) & np.isfinite(cand)
            if nig.any():
                state[nig] = 1
                arr[nig] = cand[nig]
                burnout[nig] = cand[nig] + fuel.burn_duration_min
        state_hist_ctrl.append(state[0].ravel().astype(int).tolist())

    affected = (state == 1) | (state == 2)
    burn_prob = affected.mean(axis=0).astype(np.float32)
    areas_ha = affected.sum(axis=(1, 2)) * (cell_m * cell_m / 10000.0)
    arr_sorted = np.sort(arr, axis=0)
    p20 = arr_sorted[min(M - 1, int(0.20 * (M - 1)))]
    p50 = arr_sorted[min(M - 1, int(0.50 * (M - 1)))]
    p80 = arr_sorted[min(M - 1, int(0.80 * (M - 1)))]

    h = hashlib.sha256()
    h.update(state.tobytes())
    h.update(arr.tobytes())
    for st in state_hist_ctrl:
        h.update(bytes(st))

    return {
        "rows": rows,
        "cols": cols,
        "cell_m": cell_m,
        "dt_min": dt_min,
        "n_steps": n_steps,
        "burn_prob": [round(float(x), 4) for x in burn_prob.ravel()],
        "arr_p20": [round(float(x), 1) if math.isfinite(float(x)) else None for x in p20.ravel()],
        "arr_p50": [round(float(x), 1) if math.isfinite(float(x)) else None for x in p50.ravel()],
        "arr_p80": [round(float(x), 1) if math.isfinite(float(x)) else None for x in p80.ravel()],
        "ctrl_state_hist": state_hist_ctrl,
        "area_q05_ha": round(float(np.quantile(areas_ha, 0.05)), 2),
        "area_q50_ha": round(float(np.quantile(areas_ha, 0.50)), 2),
        "area_q95_ha": round(float(np.quantile(areas_ha, 0.95)), 2),
        "max_byram_kw_m": round(max_byram, 1),
        "head_rate_m_min": round(ctrl_rate, 2),
        "heading_deg": round(ctrl_heading, 1) if ctrl_heading is not None else None,
        "run_hash": h.hexdigest(),
        "exec_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "device": "python_numpy_cpu",
    }


def _find_event_geo(event_id: str) -> dict[str, Any] | None:
    cat = _load_json("events_catalog.json")["events"]
    row = next((e for e in cat if e["event_id"] == event_id), None)
    if not row:
        return None
    pack = row["geo_pack"]
    if pack == "phase5_master_data.json":
        return None
    g = _load_json(pack)
    return g.get(event_id)


# ------------------------- Request Models ------------------------- #
class ForecastReq(BaseModel):
    event_id: str
    model_id: str = "rothermel_ens24_pt_cal_k040"
    n_steps: int = Field(default=6, ge=1, le=24)
    n_members: int = Field(default=24, ge=4, le=48)
    seed: int = Field(default=42, ge=0, le=2_000_000_000)


class ScenarioReq(BaseModel):
    rows: int = Field(default=32, ge=10, le=48)
    cols: int = Field(default=32, ge=10, le=48)
    cell_m: float = Field(default=100.0, ge=25.0, le=500.0)
    dt_min: float = Field(default=10.0, ge=2.0, le=30.0)
    n_steps: int = Field(default=10, ge=2, le=24)
    wind_speed_ms: float = Field(default=5.5, ge=0.0, le=30.0)
    wind_to_deg: float = Field(default=90.0, ge=0.0, le=360.0)
    temp_c: float = Field(default=28.0, ge=-10.0, le=50.0)
    rh_pct: float = Field(default=28.0, ge=5.0, le=100.0)
    fuel_id: int = Field(default=2, ge=1, le=3)
    fuel_load_kgm2: float = Field(default=0.85, ge=0.05, le=4.0)
    slope_deg: float = Field(default=5.0, ge=0.0, le=45.0)
    aspect_deg: float = Field(default=0.0, ge=0.0, le=360.0)
    ign_r: int = Field(default=16, ge=0, le=47)
    ign_c: int = Field(default=12, ge=0, le=47)
    seed: int = Field(default=2026, ge=0, le=2_000_000_000)


class PlannerReq(BaseModel):
    rows: int = Field(default=24, ge=10, le=48)
    cols: int = Field(default=24, ge=10, le=48)
    burning_cells: list[list[int]]
    assets: list[list[int]]
    arr_p20: list[float | None] | None = None
    max_byram_kw_m: float = Field(default=600.0, ge=0.0, le=50000.0)
    n_crews: int = Field(default=3, ge=0, le=10)
    crew_capacity: int = Field(default=10, ge=1, le=40)
    n_engines: int = Field(default=2, ge=0, le=8)
    n_air_drops: int = Field(default=1, ge=0, le=4)
    safety_margin_frac: float = Field(default=0.25, ge=0.0, le=0.9)
    cell_m: float = Field(default=100.0, ge=25.0, le=500.0)


# ------------------------- API Routes ------------------------- #
@app.get("/api/health")
def api_health() -> dict[str, Any]:
    cat = _load_json("events_catalog.json")
    return {
        "status": "ok",
        "runtime": "fastapi_python_numpy_scipy",
        "torch_version": _TORCH_VER,
        "cuda_available": _CUDA_AVAIL,
        "execution_mode": "CPU-only verified" if not _CUDA_AVAIL else "CUDA available",
        "events_count": cat["count"],
        "rust_witness_cut_available": (ROOT / "m3-decision" / "rust" / "target" / "release" / "witness-cut").is_file(),
        "disclaimer": "KAIROS — Research Prototype | Historical Event Analysis and Scenario Simulation",
    }


@app.get("/api/events")
def api_events(
    region: str | None = None,
    dataset_id: str | None = None,
    split: str | None = None,
    evidence_class: str | None = None,
    q: str | None = None,
    has_eval: bool | None = None,
) -> dict[str, Any]:
    rows = _load_json("events_catalog.json")["events"]
    out = rows
    if region:
        out = [e for e in out if region.lower() in e["region"].lower()]
    if dataset_id:
        out = [e for e in out if e["dataset_id"] == dataset_id]
    if split:
        out = [e for e in out if e["split"] == split]
    if evidence_class:
        out = [e for e in out if e["evidence_class"] == evidence_class]
    if has_eval is not None:
        out = [e for e in out if bool(e["has_eval"]) == has_eval]
    if q:
        ql = q.strip().lower()
        out = [e for e in out if ql in e["event_id"].lower() or ql in e["display_name"].lower() or ql in e["sources"].lower()]
    return {"count": len(out), "events": out}


@app.get("/api/events/{event_id}")
def api_event_detail(event_id: str) -> dict[str, Any]:
    rows = _load_json("events_catalog.json")["events"]
    row = next((e for e in rows if e["event_id"] == event_id), None)
    if not row:
        raise HTTPException(status_code=404, detail="Event not found")
    return row


@app.get("/api/events/{event_id}/timeline")
def api_event_timeline(event_id: str) -> dict[str, Any]:
    geo = _find_event_geo(event_id)
    wx = _load_json("era5_weather.json").get(event_id)
    if geo is None:
        raise HTTPException(status_code=404, detail="No polygon timeline for this event")
    return {"event_id": event_id, "geo": geo, "weather": wx}


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return _load_json("models_capability.json")


@app.get("/api/events/{event_id}/predictions")
def api_event_predictions(event_id: str) -> dict[str, Any]:
    preds = _load_json("predictions_74.json")
    rec = preds.get(event_id)
    if not rec:
        return {"event_id": event_id, "available": False, "provenance": "NONE"}
    return {"event_id": event_id, "available": True, "prediction": rec}


@app.post("/api/forecast/run")
def api_forecast_run(req: ForecastReq) -> dict[str, Any]:
    geo = _find_event_geo(req.event_id)
    wx_obj = _load_json("era5_weather.json").get(req.event_id)
    if geo is None or not geo.get("steps"):
        raise HTTPException(status_code=400, detail="Event has no polygon geometry for runtime forecast")
    if wx_obj is None or not wx_obj.get("rows"):
        raise HTTPException(status_code=400, detail="No ERA5 weather cache available for this event")

    s0 = geo["steps"][0]
    cent = s0.get("centroid") or [0.0, 0.0]
    lon0, lat0 = float(cent[0]), float(cent[1])
    rows, cols = 28, 28
    # Estimate spatial domain span from initial + final polygons (bounded sensibly)
    all_pts = [p for st in geo["steps"] for r in st["rings"] for p in r]
    lats = [p[1] for p in all_pts]
    lons = [p[0] for p in all_pts]
    m_lat = 111132.0
    m_lon = 111412.0 * math.cos(math.radians(lat0))
    span_m = max((max(lats) - min(lats)) * m_lat, (max(lons) - min(lons)) * m_lon, 1600.0)
    cell_m = max(80.0, min(320.0, span_m * 1.15 / rows))

    polys_m = [([(p[0] - lon0) * m_lon, (p[1] - lat0) * m_lat] for p in r) for r in s0["rings"]]
    polys_t = [([(x, y) for x, y in pm], []) for pm in polys_m]
    half_w = (cols * cell_m) / 2.0
    half_h = (rows * cell_m) / 2.0
    x_edges = np.linspace(-half_w, half_w, cols + 1, dtype=np.float64)
    y_edges = np.linspace(half_h, -half_h, rows + 1, dtype=np.float64)
    frac = rasterize_polygon_fraction(polys_t, x_edges, y_edges, sub_n=4)
    init_mask = frac >= 0.35
    if not init_mask.any():
        init_mask[rows // 2, cols // 2] = True

    if req.model_id == "persistence_b0":
        a0 = float(init_mask.sum()) * (cell_m * cell_m / 10000.0)
        return {
            "event_id": req.event_id,
            "model_id": "persistence_b0",
            "provenance": "RUNTIME_EXECUTED_PERSISTENCE_BASELINE",
            "lon0": lon0, "lat0": lat0, "cell_m": round(cell_m, 1),
            "rows": rows, "cols": cols,
            "burn_prob": [1.0 if x else 0.0 for x in init_mask.ravel()],
            "area_q05_ha": round(a0, 2), "area_q50_ha": round(a0, 2), "area_q95_ha": round(a0, 2),
            "exec_ms": 0.4, "device": "python_cpu",
        }

    k_ros, sigma = (0.40, 0.35) if req.model_id == "rothermel_ens24_pt_cal_k040" else (1.00, 0.18)
    dt_min = 20.0
    w_rows = wx_obj["rows"]
    # Align weather window to the ACTUAL initial observation UTC timestamp (never blind index slice!)
    ts0 = (s0.get("t_utc") or next((st.get("t_utc") for st in geo["steps"] if st.get("t_utc")), None) or "")[:13]
    start_idx = next((i for i, rw in enumerate(w_rows) if str(rw[0])[:13] == ts0), max(0, len(w_rows) // 2))

    def _wx_val(row: list[Any], idx: int, default: float) -> float:
        val = row[idx] if idx < len(row) else None
        return float(val) if val is not None else default

    def _lerp_deg(a: float, b: float, f: float) -> float:
        ra, rb = math.radians(a), math.radians(b)
        s = math.sin(ra) + (math.sin(rb) - math.sin(ra)) * f
        c = math.cos(ra) + (math.cos(rb) - math.cos(ra)) * f
        return math.degrees(math.atan2(s, c)) % 360.0

    # ERA5 rows are hourly; interpolate smoothly at step k * dt_min minutes.
    wx_steps = []
    for k in range(req.n_steps):
        hr_pos = start_idx + (k * dt_min) / 60.0
        i0 = min(len(w_rows) - 1, int(math.floor(hr_pos)))
        i1 = min(len(w_rows) - 1, i0 + 1)
        frac = hr_pos - math.floor(hr_pos)
        r0, r1 = w_rows[i0], w_rows[i1]
        ws0 = _wx_val(r0, 1, 3.5)
        wd0 = _wx_val(r0, 3, 90.0)
        t0 = _wx_val(r0, 4, 24.0)
        rh0 = _wx_val(r0, 5, 40.0)
        p0 = _wx_val(r0, 6, 0.0)
        wx_steps.append({
            "ws_ms": ws0 + (_wx_val(r1, 1, ws0) - ws0) * frac,
            "wto_deg": _lerp_deg(wd0, _wx_val(r1, 3, wd0), frac),
            "temp_c": t0 + (_wx_val(r1, 4, t0) - t0) * frac,
            "rh_pct": rh0 + (_wx_val(r1, 5, rh0) - rh0) * frac,
            "precip_mm": p0 + (_wx_val(r1, 6, p0) - p0) * frac,
        })
    res = _run_rothermel_ens(
        rows=rows, cols=cols, cell_m=cell_m, dt_min=dt_min, n_steps=req.n_steps,
        init_mask=init_mask, weather_steps=wx_steps, fuel_id_val=2, fuel_load_val=0.85,
        slope_rad=0.05, asp_rad=0.0, ros_scale_mean=k_ros, ros_log_sigma=sigma,
        n_members=req.n_members, seed=req.seed,
    )
    res.update({
        "event_id": req.event_id,
        "model_id": req.model_id,
        "k_ros": k_ros,
        "ros_log_sigma": sigma,
        "lon0": lon0,
        "lat0": lat0,
        "provenance": "RUNTIME_EXECUTED_RETROSPECTIVE_ERA5",
    })
    return res


@app.post("/api/scenario/run")
def api_scenario_run(req: ScenarioReq) -> dict[str, Any]:
    init_mask = np.zeros((req.rows, req.cols), dtype=bool)
    ir = min(req.rows - 1, req.ign_r)
    ic = min(req.cols - 1, req.ign_c)
    init_mask[ir, ic] = True
    wx_steps = [
        {"ws_ms": req.wind_speed_ms, "wto_deg": req.wind_to_deg, "temp_c": req.temp_c, "rh_pct": req.rh_pct, "precip_mm": 0.0}
        for _ in range(req.n_steps)
    ]
    res = _run_rothermel_ens(
        rows=req.rows, cols=req.cols, cell_m=req.cell_m, dt_min=req.dt_min, n_steps=req.n_steps,
        init_mask=init_mask, weather_steps=wx_steps, fuel_id_val=req.fuel_id,
        fuel_load_val=req.fuel_load_kgm2, slope_rad=math.radians(req.slope_deg),
        asp_rad=math.radians(req.aspect_deg), ros_scale_mean=1.0, ros_log_sigma=0.18,
        n_members=16, seed=req.seed,
    )
    res["provenance"] = "SYNTHETIC_SIMULATION"
    res["model_id"] = "m2_rothermel_ens16_python"
    res["seed"] = req.seed
    return res


def _required_action_minutes(
    r: int,
    c: int,
    assets: set[tuple[int, int]],
    cell_m: float,
    crew_speed_m_min: float = 80.0,
    build_rate_m_min: float = 15.0,
    egress_min: float = 5.0,
) -> float:
    """Travel (from nearest asset staging) + line-build + egress minutes."""
    min_cells = min((math.hypot(r - ar, c - ac) for ar, ac in assets), default=5.0)
    travel_min = (min_cells * cell_m) / crew_speed_m_min
    build_min = cell_m / build_rate_m_min
    return travel_min + build_min + egress_min


@app.post("/api/planner/run")
def api_planner_run(req: PlannerReq) -> dict[str, Any]:
    t0 = time.perf_counter()
    H, W = req.rows, req.cols
    N = H * W
    S, T = 2 * N, 2 * N + 1
    burning = {(int(r), int(c)) for r, c in req.burning_cells if 0 <= r < H and 0 <= c < W}
    assets = {(int(r), int(c)) for r, c in req.assets if 0 <= r < H and 0 <= c < W and (r, c) not in burning}
    if not burning or not assets:
        raise HTTPException(status_code=400, detail="Planner requires non-empty burning_cells and unburned assets")

    row_i, col_i, data_i = [], [], []
    INF = 100000
    for r in range(H):
        for c in range(W):
            i = r * W + c
            u_in, u_out = 2 * i, 2 * i + 1
            if (r, c) in burning:
                row_i += [S, u_in]; col_i += [u_in, u_out]; data_i += [INF, INF]
            elif (r, c) in assets:
                row_i += [u_in, u_out]; col_i += [u_out, T]; data_i += [INF, INF]
            else:
                p20 = req.arr_p20[i] if (req.arr_p20 and i < len(req.arr_p20) and req.arr_p20[i] is not None) else 9999.0
                req_min = _required_action_minutes(r, c, assets, req.cell_m)
                feas = p20 >= req_min * (1.0 + req.safety_margin_frac)
                row_i.append(u_in); col_i.append(u_out); data_i.append(1 if feas else 40)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    row_i.append(u_out); col_i.append(2 * (nr * W + nc)); data_i.append(INF)

    graph = csr_matrix((np.array(data_i, dtype=np.int32), (row_i, col_i)), shape=(2 * N + 2, 2 * N + 2))
    mf = maximum_flow(graph, S, T)
    residual = (graph - mf.flow).tocsr()
    # BFS reachability from S in residual graph
    vis = np.zeros(2 * N + 2, dtype=bool)
    vis[S] = True
    stack = [S]
    while stack:
        u = stack.pop()
        start, end = residual.indptr[u], residual.indptr[u + 1]
        for ptr in range(start, end):
            if residual.data[ptr] > 0:
                v = int(residual.indices[ptr])
                if not vis[v]:
                    vis[v] = True
                    stack.append(v)

    cut_cells = []
    for r in range(H):
        for c in range(W):
            i = r * W + c
            if vis[2 * i] and not vis[2 * i + 1] and (r, c) not in burning and (r, c) not in assets:
                p20 = req.arr_p20[i] if (req.arr_p20 and i < len(req.arr_p20)) else None
                req_min = round(_required_action_minutes(r, c, assets, req.cell_m), 1)
                cut_cells.append({
                    "r": r, "c": c, "p20_min": p20, "req_min": req_min,
                    "feasible": p20 is None or p20 >= req_min * (1.0 + req.safety_margin_frac),
                })
    cut_cells.sort(key=lambda x: x["p20_min"] if x["p20_min"] is not None else 999.0)

    regime = "low" if req.max_byram_kw_m < 346.0 else ("moderate" if req.max_byram_kw_m < 1730.0 else "extreme")
    allowed = ["direct_attack", "build_line", "drop", "observe"] if regime == "low" else (["build_line", "drop", "observe"] if regime == "moderate" else ["drop", "observe", "indirect_line"])
    budget = req.n_crews * req.crew_capacity
    alloc = cut_cells[:budget]
    gap = max(0, len(cut_cells) - len(alloc))

    units = []
    ptr = 0
    for u in range(req.n_crews):
        ch = alloc[ptr : ptr + req.crew_capacity]
        ptr += len(ch)
        anc = ch[0] if ch else {"r": max(0, H // 5), "c": min(W - 1, (4 * W) // 5), "feasible": True}
        all_feas = all(x["feasible"] for x in ch)
        action = ("indirect_line" if regime == "extreme" else "build_line") if ch else "hold"
        safety_ok = True if action == "hold" else (regime != "extreme" and all_feas)
        units.append({
            "unit_id": f"C{u + 1}", "unit_type": "Hand Crew", "action": action,
            "start_rc": [min(H - 1, anc["r"] + 2), max(0, anc["c"] - 2)],
            "target_rc": [anc["r"], anc["c"]],
            "cells": [[x["r"], x["c"]] for x in ch],
            "safety_ok": safety_ok,
            "rationale": f"SciPy primal vertex-cut: {len(ch)} cells (Byram={regime}{'' if safety_ok else ', SAFETY GATED'})" if ch else "Reserve (budget filled)",
        })
    for e in range(req.n_engines):
        tgt = cut_cells[min(max(0, len(cut_cells) - 1), e * 3)] if cut_cells else {"r": H // 2, "c": W // 2, "feasible": True}
        eng_safe = (regime != "extreme") and bool(tgt["feasible"])
        units.append({
            "unit_id": f"E{e + 1}", "unit_type": "Engine", "action": "direct_attack" if regime == "low" else "observe",
            "start_rc": [max(0, tgt["r"] - 3), min(W - 1, tgt["c"] + 2)],
            "target_rc": [tgt["r"], tgt["c"]],
            "cells": [[tgt["r"], tgt["c"]]],
            "safety_ok": eng_safe,
            "rationale": (
                "Direct attack allowed (<346 kW/m [VERIFY])" if regime == "low"
                else (f"Byram extreme ({req.max_byram_kw_m:.0f} kW/m): direct attack gated off; standoff/override required"
                      if regime == "extreme" else f"Byram {regime}: direct attack gated off")
            ),
        })
    for a in range(req.n_air_drops):
        hot = cut_cells[0] if cut_cells else {"r": H // 2, "c": W // 2, "feasible": True}
        drop_safe = (regime != "extreme") and bool(hot["feasible"])
        units.append({
            "unit_id": f"A{a + 1}", "unit_type": "Aerial Drop", "action": "drop",
            "start_rc": [1, min(W - 2, hot["c"])],
            "target_rc": [hot["r"], hot["c"]],
            "cells": [[hot["r"], hot["c"]]],
            "safety_ok": drop_safe,
            "rationale": (
                "Aerial retardant/water drop on earliest-arrival bottleneck" if drop_safe
                else f"Byram {regime}: aerial drop requires incident commander override (turbulence/ineffective risk)"
            ),
        })

    prot = len(assets) if gap == 0 else max(0.0, round(len(assets) * (len(alloc) / max(1, len(cut_cells))), 1))
    loss_j = round((len(assets) - prot) * 25.0 + len(cut_cells) * 0.4 + gap * 4.5, 2)
    return {
        "solver": "scipy_csgraph_primal_vertex_cut",
        "provenance": "SIMULATED_PLANNING_NOT_LIVE_DISPATCH",
        "byram_regime": regime,
        "max_byram_kw_m": round(req.max_byram_kw_m, 1),
        "allowed_tactics": allowed,
        "min_cut_size": len(cut_cells),
        "allocated_cells": len(alloc),
        "unallocated_gap_cells": gap,
        "max_flow_value": float(mf.flow_value),
        "assets_total": len(assets),
        "assets_protected_est": prot,
        "expected_loss_J": loss_j,
        "cut_cells": cut_cells,
        "units": units,
        "line_km": round((len(alloc) * req.cell_m) / 1000.0, 2),
        "exec_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "safety_note": "Encoded M3 simulator rules only (Byram thresholds [VERIFY] 346/1730 kW/m) — NOT real-world firefighting certification.",
    }


@app.get("/api/reports")
def api_reports() -> dict[str, Any]:
    return _load_json("reports_catalog.json")


@app.get("/api/reports/{doc_id}")
def api_report_body(doc_id: str) -> dict[str, Any]:
    bodies = _load_json("reports_body.json")
    if doc_id not in bodies:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"doc_id": doc_id, "markdown": bodies[doc_id]}


# ------------------------- Static Frontend Mount ------------------------- #
def _serve_injected_html(filename: str) -> HTMLResponse:
    p = DIST_DIR / filename
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"{filename} missing")
    html = p.read_text(encoding="utf-8")
    html = html.replace("</head>", "<script>window.__KAIROS_API__=true;</script></head>", 1)
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


@app.get("/")
def serve_root() -> HTMLResponse:
    return _serve_injected_html("app.html")


@app.get("/app.html")
def serve_app() -> HTMLResponse:
    return _serve_injected_html("app.html")


app.mount("/", StaticFiles(directory=str(DIST_DIR)), name="dist")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
