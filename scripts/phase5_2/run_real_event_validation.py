"""Phase 5.2 — Real-Event Weather Alignment, Frozen 4-Track External Validation,
L2/L3 Behaviour Descriptor Audit, Real Posterior Calibration & Cross-Region Transfer.

Evidence provenance STRICTLY preserved:
  - PT-FireSprd v2.0 polygons: RECONSTRUCTED
  - PT-FireSprd v2.0 L2/L3 ROS & direction: DERIVED
  - NW Europe VIIRS KML polygons: OBSERVED (overpass footprint != active flaming)
  - Open-Meteo ERA5 archive: FORECAST/REANALYSIS (RETROSPECTIVE — NOT archived operational forecast!)
  - Fuel/moisture mapping: [ASSUMPTION] generic biome prior (zero real-eval tuning!)
  - Existing Phase 5 ConvLSTM-ens3: FROZEN zero-shot sim-to-real test (zero retraining!)
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import engine as m2_engine  # noqa: E402
import physics as m2_physics  # noqa: E402
from kairos_phase5.event_contract import UnifiedEventRecord  # noqa: E402
from kairos_phase5.multievent_corpus import _to_npy  # noqa: E402
from kairos_phase5.temporal_models import ConvLSTM4Head, TARGETS, event_bootstrap_ci, predict_torch_temporal  # noqa: E402
from kairos_phase5_1.fast_rothermel import rothermel_matched_rollout_ensemble  # noqa: E402
from kairos_phase5_2.geo_io import multipolygon_area_and_centroid, wgs84_to_local_m  # noqa: E402
from kairos_phase5_2.real_event_contract import parse_iso_utc  # noqa: E402
from kairos_phase5_2.scale_bridge import (  # noqa: E402
    bearing_diff_deg,
    evaluate_grid_against_native_polygon,
    interval_censored_arrival_score,
    rasterize_polygon_fraction,
)
from scripts.phase5_2.ingest_real_events import ingest_nwe_perimeters, ingest_pt_firesprd  # noqa: E402

P5_MODEL_DIR = ROOT / "experiments" / "phase5" / "models"
WX_CACHE = ROOT / "data" / "real_progression" / "weather_cache"
OUT_DIR = ROOT / "experiments" / "phase5_2" / "metrics"

# Phase 5.1 synthetic val-only per-head weights (NEVER tuned on real events!)
VAL_PER_HEAD_ALPHA = {"burning_now": 0.4, "affected_now": 0.8, "new_affected_3": 0.3, "new_affected_6": 0.1}


def _fetch_era5_hourly(event_id: str, lon: float, lat: float, start_dt: datetime, end_dt: datetime) -> dict[str, Any] | None:
    WX_CACHE.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in event_id)[:80]
    cache_p = WX_CACHE / f"{safe_name}.json"
    if cache_p.exists():
        try:
            return json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    s_date = (start_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    e_date = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat:.4f}&longitude={lon:.4f}&start_date={s_date}&end_date={e_date}"
        f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m"
        f"&wind_speed_unit=ms&timezone=UTC"
    )
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KAIROS-research/5.2"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cache_p.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.18)  # polite pacing
            return data
        except Exception:
            time.sleep(0.6)
    return None


def _sample_era5_window(wx_json: dict[str, Any], t0: datetime, t1: datetime, n_steps: int) -> dict[str, np.ndarray] | None:
    hr = wx_json.get("hourly") or {}
    times_s = hr.get("time") or []
    if not times_s:
        return None
    t_base = datetime.fromisoformat(times_s[0])
    t_arr = np.array([(datetime.fromisoformat(x) - t_base).total_seconds() / 3600.0 for x in times_s], dtype=np.float64)
    def _col(k: str, fill: float) -> np.ndarray:
        vals = hr.get(k) or [fill] * len(times_s)
        arr = np.array([float(v) if v is not None else np.nan for v in vals], dtype=np.float64)
        good = np.isfinite(arr)
        if not good.any():
            return np.full(len(times_s), fill, dtype=np.float64)
        return np.interp(t_arr, t_arr[good], arr[good])

    def _col_deg(k: str, fill: float) -> np.ndarray:
        vals = hr.get(k) or [fill] * len(times_s)
        arr = np.array([float(v) if v is not None else np.nan for v in vals], dtype=np.float64)
        good = np.isfinite(arr)
        if not good.any():
            return np.full(len(times_s), fill, dtype=np.float64)
        rad = np.radians(arr[good])
        s = np.interp(t_arr, t_arr[good], np.sin(rad))
        c = np.interp(t_arr, t_arr[good], np.cos(rad))
        return np.degrees(np.arctan2(s, c)) % 360.0

    ws = _col("wind_speed_10m", 4.0)
    wfrom = _col_deg("wind_direction_10m", 0.0)
    # Meteorological "from" -> CONTRACT_v0.1 "toward" ONCE at load: to = (from + 180) mod 360!
    wto_rad = np.radians((wfrom + 180.0) % 360.0)
    u = ws * np.sin(wto_rad)
    v = ws * np.cos(wto_rad)
    temp = _col("temperature_2m", 24.0)
    rh = np.clip(_col("relative_humidity_2m", 45.0), 5.0, 100.0)
    pr = np.maximum(0.0, _col("precipitation", 0.0))

    q0 = (t0.replace(tzinfo=None) - t_base).total_seconds() / 3600.0
    q1 = (t1.replace(tzinfo=None) - t_base).total_seconds() / 3600.0
    tq = np.linspace(q0, q1, n_steps)
    uq = np.interp(tq, t_arr, u).astype(np.float32)
    vq = np.interp(tq, t_arr, v).astype(np.float32)
    wsq = np.hypot(uq, vq).astype(np.float32)
    wtoq = (np.degrees(np.arctan2(uq, vq)) % 360.0).astype(np.float32)
    return {
        "wind_speed_ms": wsq,
        "wind_to_deg": wtoq,
        "u": uq,
        "v": vq,
        "temp_c": np.interp(tq, t_arr, temp).astype(np.float32),
        "rh_pct": np.interp(tq, t_arr, rh).astype(np.float32),
        "precip_mm": np.interp(tq, t_arr, pr).astype(np.float32),
        "elevation_m": float(wx_json.get("elevation", 200.0) or 200.0),
    }


def _polys_to_local_m(polys_nat, crs: str, lon0: float, lat0: float):
    """Project native polygon coordinates (EPSG:32629 or EPSG:4326) to local `(east_m, north_m)`."""
    from kairos_phase5_2.geo_io import crs_to_wgs84
    is_geo = "4326" in crs or "4258" in crs
    out = []
    for outer, holes in polys_nat:
        if is_geo:
            o_m = [wgs84_to_local_m(x, y, lon0, lat0) for x, y in outer]
            h_m = [[wgs84_to_local_m(x, y, lon0, lat0) for x, y in hr] for hr in holes]
        else:
            o_m = [wgs84_to_local_m(*crs_to_wgs84(x, y, crs), lon0, lat0) for x, y in outer]
            h_m = [[wgs84_to_local_m(*crs_to_wgs84(x, y, crs), lon0, lat0) for x, y in hr] for hr in holes]
        out.append((o_m, h_m))
    return out


def _select_eval_pairs(events, dataset_id: str, max_per_split: dict[str, int]) -> list[dict[str, Any]]:
    """Select clean, chronologically ordered multi-step pairs `(P_0 -> P_1)` strictly WITHOUT peeking at metrics."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        if ev.dataset_id != dataset_id:
            continue
        if ev.meta.get("centroid_jump_gt15km_flag", False):
            continue
        # Require >=2 dated polygon observations with valid geometry
        dated = [
            (parse_iso_utc(o.observation_time), o)
            for o in ev.observations
            if o.geometry is not None and o.geometry.polygons and o.geometry.area_m2 >= 20_000.0 and parse_iso_utc(o.observation_time) is not None
        ]
        if len(dated) < 2:
            continue
        dated.sort(key=lambda pair: (pair[0].replace(tzinfo=None), pair[1].geometry.area_m2))
        # Pick the first pair (t_0, t_1) with realistic positive growth & interval 0.5h..24h (36h for NWE)
        max_dt_h = 36.0 if dataset_id == "nwe_fire_perimeters" else 24.0
        chosen = None
        for i in range(len(dated) - 1):
            t0, o0 = dated[i]
            t1, o1 = dated[i + 1]
            dt_h = (t1.replace(tzinfo=None) - t0.replace(tzinfo=None)).total_seconds() / 3600.0
            a0 = o0.geometry.area_m2 / 10_000.0
            a1 = o1.geometry.area_m2 / 10_000.0
            if 0.5 <= dt_h <= max_dt_h and 2.0 <= a0 <= 8_000.0 and 5.0 <= a1 <= 15_000.0 and a1 >= a0 * 0.90:
                chosen = (t0.replace(tzinfo=None), o0, t1.replace(tzinfo=None), o1, dt_h)
                break
        if chosen is None:
            continue
        t0, o0, t1, o1, dt_h = chosen
        by_split.setdefault(ev.split, []).append({
            "ev": ev, "t0": t0, "o0": o0, "t1": t1, "o1": o1, "dt_h": dt_h,
            "a0_ha": o0.geometry.area_m2 / 10_000.0, "a1_ha": o1.geometry.area_m2 / 10_000.0,
        })

    selected: list[dict[str, Any]] = []
    for sp, items in sorted(by_split.items()):
        cap = max_per_split.get(sp, 0)
        if cap <= 0:
            continue
        # Deterministic uniform stride across chronologically sorted events
        items.sort(key=lambda d: (d["t0"].isoformat(), d["ev"].event_id))
        if len(items) > cap:
            idxs = np.linspace(0, len(items) - 1, cap).round().astype(int)
            items = [items[int(k)] for k in idxs]
        selected.extend(items)
    return selected


def _load_frozen_convlstm_ens3():
    ens = []
    for sd in (42, 102, 202):
        ck = torch.load(P5_MODEL_DIR / f"best_dl_ensemble_seed{sd}.pt", map_location="cpu", weights_only=False)
        m = ConvLSTM4Head(in_ch=20, enc_ch=24, hid_ch=32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        ens.append((m, ck["meta"]))
    return ens


def _run_m2_from_init_mask(
    obs0_frac: np.ndarray,
    cell_m: float,
    dt_min: float,
    n_steps: int,
    wx: dict[str, np.ndarray],
    fuel_id_val: int,
    fuel_load_val: float,
    m_dead_val: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run untouched m2-physics/py/engine.py starting from P_0 burned core + active perimeter ring!"""
    H, W = obs0_frac.shape
    m0 = obs0_frac >= 0.50
    padded = np.pad(m0, 1, mode="constant", constant_values=False)
    interior = m0 & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    ring = m0 & (~interior)
    if not ring.any():
        ring = m0
    rr, cc = np.where(ring)
    # Limit simultaneous ignition ring points slightly only if giant (>120) by striding for bounded CPU runtime
    if len(rr) > 120:
        pick = np.linspace(0, len(rr) - 1, 120).round().astype(int)
        rr, cc = rr[pick], cc[pick]
    ign_list = [{"row": int(r), "col": int(c), "t_min": 0.0} for r, c in zip(rr.tolist(), cc.tolist(), strict=True)]

    ls_npy = {
        "elevation_m": _to_npy(np.full((H, W), 200.0, np.float32), "<f4"),
        "slope_rad": _to_npy(np.zeros((H, W), np.float32), "<f4"),
        "aspect_rad": _to_npy(np.zeros((H, W), np.float32), "<f4"),
        "fuel_id": _to_npy(np.full((H, W), fuel_id_val, np.int16), "<i2"),
        "fuel_load_kgm2": _to_npy(np.full((H, W), fuel_load_val, np.float32), "<f4"),
        "canopy_cover": _to_npy(np.full((H, W), 0.35, np.float32), "<f4"),
        "m_dead": _to_npy(np.full((H, W), m_dead_val, np.float32), "<f4"),
        "road_mask": _to_npy(np.zeros((H, W), np.uint8), "|u1"),
        "water_mask": _to_npy(np.zeros((H, W), np.uint8), "|u1"),
        "valid_mask": _to_npy(np.ones((H, W), np.uint8), "|u1"),
        "asset_value": _to_npy(np.zeros((H, W), np.float32), "<f4"),
        "trust": _to_npy(np.ones((H, W), np.float32), "<f4"),
    }
    wx_npy = {
        "t_min": _to_npy(np.arange(n_steps, dtype=np.float64) * dt_min, "<f8"),
        "wind_speed_ms": _to_npy(wx["wind_speed_ms"], "<f4"),
        "wind_to_deg": _to_npy(wx["wind_to_deg"], "<f4"),
        "temp_c": _to_npy(wx["temp_c"], "<f4"),
        "rh_pct": _to_npy(wx["rh_pct"], "<f4"),
        "precip_mm": _to_npy(wx["precip_mm"], "<f4"),
    }
    sc = {
        "id": "real_eval", "seed": int(seed),
        "config": {"grid": {"rows": H, "cols": W, "cell_m": float(cell_m), "dt_min": float(dt_min)}, "fire": {"ellipse_lbr": 2.0}},
        "ignitions": ign_list, "units": [],
    }
    st = m2_engine.init(ls_npy, wx_npy, sc)
    # Mark interior cells of P_0 as already BURNED so spread originates cleanly at the perimeter!
    ir_l, ic_l = np.where(interior)
    for r, c in zip(ir_l.tolist(), ic_l.tolist(), strict=True):
        idx = r * W + c
        st.state[idx] = m2_engine.BURNED
        st.arrival_min[idx] = 0.0
    for k in range(n_steps - 1):
        st, _ = m2_engine.step(st, [], k)
    fs = np.asarray(st.state, dtype=np.int8).reshape(H, W)
    aff_mask = np.isin(fs, (1, 2, 3)).astype(np.float32)
    arr = np.asarray(st.arrival_min, dtype=np.float32).reshape(H, W)
    return aff_mask, arr


def _run_rothermel_ens_from_init(
    obs0_frac: np.ndarray,
    cell_m: float,
    dt_min: float,
    n_steps: int,
    wx: dict[str, np.ndarray],
    fuel_id_val: int,
    fuel_load_val: float,
    m_dead_val: float,
    seed: int,
    n_members: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized Rothermel-matched M=24 ensemble from P_0 mask (exact physics.py kernel!)."""
    from kairos_phase5_1.fast_rothermel import NEIGHBORS_16, vectorized_head_spread, _fuel_arrays
    H, W = obs0_frac.shape
    M = int(n_members)
    rng = np.random.default_rng(int(seed) + 5201)
    is_ctrl = np.zeros(M, dtype=bool)
    is_ctrl[0] = True

    du = np.where(is_ctrl, 0.0, rng.normal(0.0, 1.8, M))
    dv = np.where(is_ctrl, 0.0, rng.normal(0.0, 1.8, M))
    ddir = np.where(is_ctrl, 0.0, rng.normal(0.0, 12.0, M))
    m_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, 0.18, M), 0.55, 1.85))
    fl_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, 0.18, M), 0.55, 1.85))
    ros_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, 0.18, M), 0.50, 2.00))

    m0 = obs0_frac >= 0.50
    padded = np.pad(m0, 1, mode="constant", constant_values=False)
    interior = m0 & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    ring = m0 & (~interior)
    if not ring.any():
        ring = m0

    fp = _fuel_arrays(np.array([fuel_id_val]))
    bd_min = float(fp["burn_dur_min"][0]) * 3.0  # multi-hour persistence across coarse real-fire timestep [ASSUMPTION]

    state = np.zeros((M, H, W), dtype=np.int8)
    state[:, interior] = 2
    state[:, ring] = 1
    arr_min = np.full((M, H, W), np.inf, dtype=np.float64)
    arr_min[:, m0] = 0.0
    burnout = np.full((M, H, W), np.inf, dtype=np.float64)
    burnout[:, ring] = max(bd_min, dt_min * 1.5)

    # Precompute neighbor geometry
    ecc = math.sqrt(1.0 - 1.0 / 4.0)
    nbr_info = []
    for dr, dc in NEIGHBORS_16:
        dist_m = cell_m * math.hypot(dr, dc)
        brg = math.degrees(math.atan2(dc, -dr)) % 360.0
        nbr_info.append((
            dist_m, brg,
            slice(max(0, dr), min(H, H + dr)), slice(max(0, dc), min(W, W + dc)),
            slice(max(0, -dr), min(H, H - dr)), slice(max(0, -dc), min(W, W - dc)),
        ))
    edge_prog = np.zeros((len(nbr_info), M, H, W), dtype=np.float32)

    fid_a = np.full((M,), fuel_id_val, dtype=np.int32)
    fl_a = fuel_load_val * fl_mult
    mo_a = m_dead_val * m_mult
    slp_a = np.zeros((M,), dtype=np.float64)
    asp_a = np.zeros((M,), dtype=np.float64)

    sub_n = 3
    sub_dt = dt_min / sub_n
    ca = np.cos(np.radians(ddir))
    sa = np.sin(np.radians(ddir))
    for tick in range(n_steps - 1):
        t0 = float(tick) * dt_min
        u0, v0 = float(wx["u"][tick]), float(wx["v"][tick])
        ur = u0 * ca + v0 * sa + du
        vr = -u0 * sa + v0 * ca + dv
        ws_t = np.hypot(ur, vr)
        wto_t = np.degrees(np.arctan2(ur, vr)) % 360.0
        hr_m, hdg_m, has_h = vectorized_head_spread(fid_a, fl_a, mo_a, ws_t, wto_t, slp_a, asp_a)
        hr_m = hr_m * ros_mult
        dir_f = []
        for dist_m, brg, *_ in nbr_info:
            ang = np.radians(brg - hdg_m)
            df = np.where(has_h, (1.0 - ecc) / np.maximum(1.0 - ecc * np.cos(ang), 1e-6), 1.0)
            dir_f.append((hr_m * df / dist_m).astype(np.float32))

        for sub in range(sub_n):
            ss = t0 + sub * sub_dt
            se = ss + sub_dt
            bo = (state == 1) & (burnout <= ss)
            state[bo] = 2
            burning = state == 1
            if not burning.any():
                continue
            cand = np.full((M, H, W), np.inf, dtype=np.float64)
            for ni, (_, _, rd, cd, rs, cs) in enumerate(nbr_info):
                sb = burning[:, rs, cs]
                if not sb.any():
                    continue
                du_mask = state[:, rd, cd] == 0
                act = sb & du_mask
                if not act.any():
                    continue
                rf = dir_f[ni][:, None, None]
                inc = rf * sub_dt
                prev = edge_prog[ni, :, rs, cs]
                np_v = prev + np.where(act, inc, 0.0)
                hit = act & (rf > 0.0) & (np_v >= 1.0)
                if hit.any():
                    t_need = np.maximum(0.0, 1.0 - prev) / np.maximum(rf, 1e-12)
                    cand[:, rd, cd] = np.minimum(cand[:, rd, cd], np.where(hit, ss + t_need, np.inf))
                edge_prog[ni, :, rs, cs] = np.where(act & (~hit), np.minimum(1.0, np_v), prev)
            nig = (state == 0) & np.isfinite(cand)
            if nig.any():
                state[nig] = 1
                arr_min[nig] = cand[nig]
                burnout[nig] = cand[nig] + max(bd_min, dt_min * 1.5)

    aff_mem = np.isin(state, (1, 2, 3))
    p_aff = aff_mem.mean(axis=0).astype(np.float32)
    areas_ha = aff_mem.sum(axis=(1, 2)) * ((cell_m * cell_m) / 10_000.0)
    return p_aff, areas_ha.astype(np.float64), arr_min.astype(np.float32)


def _zero_shot_convlstm_pred(ens, obs0_frac: np.ndarray, wx: dict[str, np.ndarray], phys_prior: np.ndarray, cell_m: float, fuel_load: float, m_dead: float) -> np.ndarray:
    """Zero-shot transfer of frozen Phase 5 ConvLSTM-ens3 (NO retraining on real fires!)."""
    H, W = obs0_frac.shape
    yy, xx = np.mgrid[0:H, 0:W]
    m0 = (obs0_frac >= 0.50).astype(np.float32)
    ys_i, xs_i = np.where(m0 > 0.5)
    cr, cc = (float(ys_i.mean()), float(xs_i.mean())) if len(ys_i) else (H / 2.0, W / 2.0)
    dist_n = (np.hypot(yy - cr, xx - cc) / float(H)).astype(np.float32)
    u0 = np.full((H, W), float(wx["u"][0]) / 10.0, dtype=np.float32)
    v0 = np.full((H, W), float(wx["v"][0]) / 10.0, dtype=np.float32)
    ws0 = np.full((H, W), float(wx["wind_speed_ms"][0]) / 12.0, dtype=np.float32)
    fl_n = np.full((H, W), fuel_load / 2.5, dtype=np.float32)
    md_n = np.full((H, W), m_dead / 0.25, dtype=np.float32)
    zeros = np.zeros((H, W), dtype=np.float32)
    ones = np.ones((H, W), dtype=np.float32)
    new_prior = np.clip(phys_prior - m0, 0.0, 1.0)
    frame = np.stack([
        obs0_frac * 0.78, ones, ones * 0.85, zeros, zeros, obs0_frac * 0.78, obs0_frac * 0.78,
        u0, v0, ws0, zeros, zeros, fl_n, md_n, zeros, dist_n,
        obs0_frac, obs0_frac, new_prior * 0.5, new_prior,
    ], axis=0).astype(np.float32)
    seq = np.stack([frame] * 6, axis=0)[None]  # (1, 6, 20, H, W)
    ps = np.stack([predict_torch_temporal(m, mt, seq)[0] for m, mt in ens], axis=0).mean(axis=0)
    # Cumulative affected at t1 = max(P_0 affected, predicted affected_now + new_affected_6)
    p_cum = np.clip(np.maximum(ps[1], np.clip(m0 + ps[3], 0.0, 1.0)), 0.0, 1.0)
    return p_cum.astype(np.float32)


def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ens = _load_frozen_convlstm_ens3()

    pt_events, _ = ingest_pt_firesprd()
    nwe_events, _ = ingest_nwe_perimeters()

    # Select clean dated multi-step pairs (deterministic, zero metric peeking!)
    pt_pairs = _select_eval_pairs(pt_events, "pt_firesprd_v2", {"train": 16, "cal": 10, "eval": 24})
    nwe_pairs = _select_eval_pairs(nwe_events, "nwe_fire_perimeters", {"external_region_test": 24})
    all_pairs = pt_pairs + nwe_pairs
    print(f"Selected {len(pt_pairs)} PT-FireSprd pairs + {len(nwe_pairs)} NW Europe pairs = {len(all_pairs)} real pairs")

    eval_rows: list[dict[str, Any]] = []
    tab_rows: list[dict[str, Any]] = []
    wx_fail = 0

    for idx_p, item in enumerate(all_pairs, 1):
        ev = item["ev"]
        o0, o1 = item["o0"], item["o1"]
        t0, t1, dt_h = item["t0"], item["t1"], item["dt_h"]
        lon0, lat0 = o0.geometry.centroid_wgs84
        wx_raw = _fetch_era5_hourly(ev.event_id, lon0, lat0, t0, t1)
        if wx_raw is None:
            wx_fail += 1
            continue
        # Step size capped between 10 and 60 min (native-horizon steps = 8..18)
        n_steps = max(7, min(20, int(round(dt_h * 2.0)) + 1))
        dt_min = (dt_h * 60.0) / float(n_steps - 1)
        wx_era5 = _sample_era5_window(wx_raw, t0, t1, n_steps)
        if wx_era5 is None:
            wx_fail += 1
            continue
        # Strictly causal persisted-wind variant (t_0 wind ONLY — no future reanalysis steps!)
        wx_pers = {k: (np.full_like(v, v[0]) if isinstance(v, np.ndarray) else v) for k, v in wx_era5.items()}

        # Biome fuel prior [ASSUMPTION] — generic, zero event-level tuning!
        if ev.dataset_id == "pt_firesprd_v2":
            fid_val, fl_val = 2, 1.4  # Mediterranean shrubland proxy
        else:
            fid_val, fl_val = 1, 1.1  # Temperate grass/heath/peat proxy
        rh0 = float(wx_era5["rh_pct"][0])
        m_dead_val = float(np.clip(0.03 + 0.0028 * rh0, 0.04, 0.25))

        # Adaptive square metric grid centered STRICTLY on P_0 centroid (ZERO P_1 bbox leakage!)
        p0_m = _polys_to_local_m(o0.geometry.polygons, ev.native_crs, lon0, lat0)
        p1_m = _polys_to_local_m(o1.geometry.polygons, ev.native_crs, lon0, lat0)
        a0_m2, _, _ = multipolygon_area_and_centroid(p0_m)
        half_w = max(1600.0, 3.0 * math.sqrt(max(a0_m2, 10_000.0)))
        H = W = 32
        cell_m = (2.0 * half_w) / float(W)
        x_edges = np.linspace(-half_w, half_w, W + 1)
        y_edges = np.linspace(half_w, -half_w, H + 1)  # row 0 = North

        f0 = rasterize_polygon_fraction(p0_m, x_edges, y_edges, sub_n=4)
        f1 = rasterize_polygon_fraction(p1_m, x_edges, y_edges, sub_n=4)
        a1_in_grid_ha = float(f1.sum()) * (cell_m ** 2) / 10_000.0
        a1_true_ha = item["a1_ha"]
        clipped_frac = max(0.0, (a1_true_ha - a1_in_grid_ha) / max(a1_true_ha, 1e-6))

        # Save tabular cross-region features (strictly available at t_0 + dt_h horizon!)
        doy = t0.timetuple().tm_yday
        tab_rows.append({
            "dataset_id": ev.dataset_id, "split": ev.split, "event_id": ev.event_id,
            "year": ev.year, "dt_h": round(dt_h, 3), "area_0_ha": round(item["a0_ha"], 2),
            "area_1_ha": round(a1_true_ha, 2),
            "log_area_0": math.log1p(item["a0_ha"]), "log_dt_h": math.log1p(dt_h),
            "ws_0": float(wx_era5["wind_speed_ms"][0]), "rh_0": rh0,
            "temp_0": float(wx_era5["temp_c"][0]), "precip_0": float(wx_era5["precip_mm"][0]),
            "sin_doy": math.sin(2 * math.pi * doy / 365.25), "cos_doy": math.cos(2 * math.pi * doy / 365.25),
            "target_log_growth": math.log(max(a1_true_ha, 0.1) / max(item["a0_ha"], 0.1)),
        })

        # Run frozen tracks (ZERO retraining!)
        p_b0 = f0.copy()
        p_t1_era5, _ = _run_m2_from_init_mask(f0, cell_m, dt_min, n_steps, wx_era5, fid_val, fl_val, m_dead_val, 1000 + idx_p)
        p_t1_pers, _ = _run_m2_from_init_mask(f0, cell_m, dt_min, n_steps, wx_pers, fid_val, fl_val, m_dead_val, 1000 + idx_p)
        p_t2b, areas_m24, arr_m24 = _run_rothermel_ens_from_init(f0, cell_m, dt_min, n_steps, wx_era5, fid_val, fl_val, m_dead_val, 2000 + idx_p, n_members=24)
        p_t3 = _zero_shot_convlstm_pred(ens, f0, wx_era5, p_t2b, cell_m, fl_val, m_dead_val)
        p_t4 = np.clip(VAL_PER_HEAD_ALPHA["new_affected_6"] * p_t3 + (1.0 - VAL_PER_HEAD_ALPHA["new_affected_6"]) * p_t2b, 0.0, 1.0)

        m_b0 = evaluate_grid_against_native_polygon(p_b0, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)
        m_t1e = evaluate_grid_against_native_polygon(p_t1_era5, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)
        m_t1p = evaluate_grid_against_native_polygon(p_t1_pers, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)
        m_t2b = evaluate_grid_against_native_polygon(p_t2b, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)
        m_t3 = evaluate_grid_against_native_polygon(p_t3, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)
        m_t4 = evaluate_grid_against_native_polygon(p_t4, p1_m, x_edges, y_edges, cell_m=cell_m, sub_n=4)

        # Posterior calibration checks at native polygon observation scale!
        q05_ha, q95_ha = float(np.quantile(areas_m24, 0.05)), float(np.quantile(areas_m24, 0.95))
        area_cov90 = bool(q05_ha <= a1_in_grid_ha <= q95_ha)
        int_sc = interval_censored_arrival_score(arr_m24, f0, f1, 0.0, dt_h * 60.0)

        eval_rows.append({
            "dataset_id": ev.dataset_id, "split": ev.split, "event_id": ev.event_id,
            "year": ev.year, "qc_o1": o1.attributes.get("qc"), "source_o1": o1.attributes.get("source", o1.attributes.get("archive")),
            "lon": round(lon0, 4), "lat": round(lat0, 4),
            "cell_m": round(cell_m, 1), "dt_h": round(dt_h, 2),
            "a0_ha": round(item["a0_ha"], 2), "a1_ha": round(a1_true_ha, 2),
            "clipped_frac": round(clipped_frac, 4),
            "era5_ws0": round(float(wx_era5["wind_speed_ms"][0]), 2),
            "era5_wto0": round(float(wx_era5["wind_to_deg"][0]), 1),
            "era5_rh0": round(rh0, 1),
            "b0_soft_iou": m_b0["soft_iou"], "b0_area_err": m_b0["area_rel_error"], "b0_sym_m": m_b0["sym_mean_m"], "b0_hd95_m": m_b0["hausdorff_p95_m"],
            "t1_era5_soft_iou": m_t1e["soft_iou"], "t1_era5_bin_iou": m_t1e["binary_iou_05"], "t1_era5_dice": m_t1e["binary_dice_05"],
            "t1_era5_area_err": m_t1e["area_rel_error"], "t1_era5_sym_m": m_t1e["sym_mean_m"], "t1_era5_hd95_m": m_t1e["hausdorff_p95_m"], "t1_era5_cent_m": m_t1e["centroid_err_m"],
            "t1_pers_soft_iou": m_t1p["soft_iou"], "t1_pers_area_err": m_t1p["area_rel_error"],
            "t2b_soft_iou": m_t2b["soft_iou"], "t2b_bin_iou": m_t2b["binary_iou_05"], "t2b_dice": m_t2b["binary_dice_05"],
            "t2b_area_err": m_t2b["area_rel_error"], "t2b_sym_m": m_t2b["sym_mean_m"], "t2b_hd95_m": m_t2b["hausdorff_p95_m"], "t2b_cent_m": m_t2b["centroid_err_m"],
            "t2b_aw_prob_in_p1": m_t2b["area_weighted_pred_prob_in_poly"],
            "t3_soft_iou": m_t3["soft_iou"], "t3_bin_iou": m_t3["binary_iou_05"], "t3_area_err": m_t3["area_rel_error"], "t3_sym_m": m_t3["sym_mean_m"],
            "t4_soft_iou": m_t4["soft_iou"], "t4_bin_iou": m_t4["binary_iou_05"], "t4_area_err": m_t4["area_rel_error"], "t4_sym_m": m_t4["sym_mean_m"],
            "ens24_q05_ha": round(q05_ha, 2), "ens24_q95_ha": round(q95_ha, 2),
            "ens24_area_cov90": int(area_cov90),
            "ens24_width_ha": round(q95_ha - q05_ha, 2),
            "ring_cells": int_sc["n_ring_cells"],
            "ring_cov90": int_sc.get("cov90_in_interval"),
            "ring_mean_p": int_sc.get("mean_prob_in_interval"),
        })
        if idx_p % 15 == 0 or idx_p == len(all_pairs):
            print(f"  Progress: {idx_p}/{len(all_pairs)} real events evaluated (wx_fail={wx_fail}, {time.perf_counter()-t0_all:.1f}s)")

    df_ev = pd.DataFrame(eval_rows)
    df_ev.to_csv(OUT_DIR / "real_event_eval_per_event.csv", index=False)
    df_tab = pd.DataFrame(tab_rows)
    df_tab.to_csv(OUT_DIR / "cross_region_area_growth_features.csv", index=False)

    # Aggregate summaries per dataset & split (EVENT-LEVEL means & bootstrap CIs!)
    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {"n_events": 0}
        def _ms(col: str) -> dict[str, Any]:
            vals = sub[col].dropna().tolist()
            if not vals:
                return {"mean": None, "ci95": None}
            return {"mean": round(float(np.mean(vals)), 4), "ci95": event_bootstrap_ci(vals, n_boot=1000)}
        return {
            "n_events": int(len(sub)),
            "median_cell_m": round(float(sub["cell_m"].median()), 1),
            "median_dt_h": round(float(sub["dt_h"].median()), 2),
            "mean_clipped_frac": round(float(sub["clipped_frac"].mean()), 4),
            "b0_persistence_soft_iou": _ms("b0_soft_iou"),
            "t1_era5_soft_iou": _ms("t1_era5_soft_iou"),
            "t1_pers_soft_iou": _ms("t1_pers_soft_iou"),
            "t2b_roth_soft_iou": _ms("t2b_soft_iou"),
            "t3_conv_zero_shot_soft_iou": _ms("t3_soft_iou"),
            "t4_hybrid_soft_iou": _ms("t4_soft_iou"),
            "t1_era5_sym_m": round(float(sub["t1_era5_sym_m"].dropna().mean()), 1) if sub["t1_era5_sym_m"].notna().any() else None,
            "t2b_sym_m": round(float(sub["t2b_sym_m"].dropna().mean()), 1) if sub["t2b_sym_m"].notna().any() else None,
            "t2b_hd95_m": round(float(sub["t2b_hd95_m"].dropna().mean()), 1) if sub["t2b_hd95_m"].notna().any() else None,
            "t2b_area_rel_err_median": round(float(sub["t2b_area_err"].median()), 4),
            "t2b_abs_area_err_mean": round(float(sub["t2b_area_err"].abs().mean()), 4),
            "ens24_area_cov90": round(float(sub["ens24_area_cov90"].mean()), 4),
            "ens24_mean_width_ha": round(float(sub["ens24_width_ha"].mean()), 2),
            "ring_cov90_mean": round(float(sub["ring_cov90"].dropna().mean()), 4) if sub["ring_cov90"].notna().any() else None,
            "paired_t2b_beats_b0_events": int((sub["t2b_soft_iou"] > sub["b0_soft_iou"]).sum()),
            "paired_t4_beats_t2b_events": int((sub["t4_soft_iou"] > sub["t2b_soft_iou"]).sum()),
        }

    # Stratified by PT QC level
    pt_df = df_ev[df_ev["dataset_id"] == "pt_firesprd_v2"]
    by_qc = {}
    for qc_val, g in pt_df.groupby("qc_o1"):
        by_qc[f"qc_{qc_val}"] = {"n_events": int(len(g)), "t2b_soft_iou_mean": round(float(g["t2b_soft_iou"].mean()), 4), "b0_soft_iou_mean": round(float(g["b0_soft_iou"].mean()), 4), "area_cov90": round(float(g["ens24_area_cov90"].mean()), 4)}

    # L2 DERIVED fire-behaviour descriptor audit on PT events with valid ERA5 weather & ros_p / spdir_p!
    ros_errs_rel, dir_diffs = [], []
    pt_by_id = {e.event_id: e for e in pt_events}
    for _, row in pt_df.iterrows():
        ev = pt_by_id[row["event_id"]]
        for ob in ev.observations:
            rp = ob.attributes.get("ros_p_m_h")
            sp = ob.attributes.get("spdir_p_deg")
            if rp is not None and rp > 1.0:
                rh = float(row["era5_rh0"])
                md = float(np.clip(0.03 + 0.0028 * rh, 0.04, 0.25))
                pred_m_min, hdg = m2_physics.head_spread(2, 1.4, md, float(row["era5_ws0"]), float(row["era5_wto0"]), 0.0, 0.0)
                pred_m_h = pred_m_min * 60.0
                ros_errs_rel.append(abs(pred_m_h - rp) / max(rp, 1.0))
                if sp is not None:
                    dir_diffs.append(bearing_diff_deg(float(row["era5_wto0"]), float(sp)))
    l2_desc_audit = {
        "evidence_class": "DERIVED FIRE-BEHAVIOUR DESCRIPTOR (PT-FireSprd L2 vs M2 generic biome prior)",
        "n_l2_polygon_records_checked": len(ros_errs_rel),
        "ros_median_rel_error": round(float(np.median(ros_errs_rel)), 3) if ros_errs_rel else None,
        "wind_vs_spdir_median_deg": round(float(np.median(dir_diffs)), 1) if dir_diffs else None,
    }

    # Cross-Region Area-Growth Transfer (PT-FireSprd <-> NW Europe)
    feat_cols = ["log_area_0", "log_dt_h", "ws_0", "rh_0", "temp_0", "precip_0", "sin_doy", "cos_doy"]
    def _transfer(tr_df: pd.DataFrame, te_df: pd.DataFrame) -> dict[str, Any]:
        if len(tr_df) < 5 or len(te_df) < 3:
            return {"status": "insufficient_samples", "n_train": len(tr_df), "n_test": len(te_df)}
        sc = StandardScaler().fit(tr_df[feat_cols].to_numpy())
        Xtr = sc.transform(tr_df[feat_cols].to_numpy())
        ytr = tr_df["target_log_growth"].to_numpy()
        Xte = sc.transform(te_df[feat_cols].to_numpy())
        yte = te_df["target_log_growth"].to_numpy()
        pred_med = np.full_like(yte, float(np.median(ytr)))
        ridge = Ridge(alpha=5.0).fit(Xtr, ytr)
        pred_r = ridge.predict(Xte)
        return {
            "n_train": int(len(tr_df)),
            "n_test": int(len(te_df)),
            "baseline_median_mae": round(float(mean_absolute_error(yte, pred_med)), 4),
            "ridge_mae": round(float(mean_absolute_error(yte, pred_r)), 4),
            "ridge_r2": round(float(r2_score(yte, pred_r)), 4),
            "beats_baseline": bool(mean_absolute_error(yte, pred_r) < mean_absolute_error(yte, pred_med)),
        }

    pt_tr = df_tab[(df_tab["dataset_id"] == "pt_firesprd_v2") & (df_tab["split"].isin(["train", "cal"]))]
    pt_ev = df_tab[(df_tab["dataset_id"] == "pt_firesprd_v2") & (df_tab["split"] == "eval")]
    nwe_all = df_tab[df_tab["dataset_id"] == "nwe_fire_perimeters"]
    cross_region = {
        "pt_internal_forward_time_to_2023_2024": _transfer(pt_tr, pt_ev),
        "pt_to_nwe_med_to_temperate": _transfer(df_tab[df_tab["dataset_id"] == "pt_firesprd_v2"], nwe_all),
        "nwe_to_pt_eval_temperate_to_med": _transfer(nwe_all, pt_ev),
    }

    summary = {
        "schema": "kairos_phase5_2_real_event_validation_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "weather_provenance": "RETROSPECTIVE_ERA5_OPEN_METEO_ARCHIVE (NOT archived operational forecast!)",
        "fuel_assumption": "Generic biome prior [ASSUMPTION]: PT=(fuel_id=2, load=1.4), NWE=(fuel_id=1, load=1.1), m_dead=clip(0.03+0.0028*RH0, 0.04, 0.25)",
        "zero_retraining_on_real_data": True,
        "selected_pairs_total": len(all_pairs),
        "evaluated_events_total": int(len(df_ev)),
        "weather_fetch_failures": wx_fail,
        "pt_train_cal_n": _agg(pt_df[pt_df["split"].isin(["train", "cal"])]),
        "pt_cal_2022": _agg(pt_df[pt_df["split"] == "cal"]),
        "pt_eval_2023_2024": _agg(pt_df[pt_df["split"] == "eval"]),
        "nwe_external_region_test": _agg(df_ev[df_ev["dataset_id"] == "nwe_fire_perimeters"]),
        "pt_by_qc": by_qc,
        "l2_derived_behaviour_audit": l2_desc_audit,
        "cross_region_area_growth_transfer": cross_region,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
    }
    (OUT_DIR / "real_event_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0_all:.1f}s -> {OUT_DIR / 'real_event_validation.json'}")
    for k in ("pt_cal_2022", "pt_eval_2023_2024", "nwe_external_region_test"):
        d = summary[k]
        if d["n_events"]:
            print(f"  {k:26s} (n={d['n_events']:2d}): B0={d['b0_persistence_soft_iou']['mean']} | T1e={d['t1_era5_soft_iou']['mean']} | T1p={d['t1_pers_soft_iou']['mean']} | T2b={d['t2b_roth_soft_iou']['mean']} | T3={d['t3_conv_zero_shot_soft_iou']['mean']} | T4={d['t4_hybrid_soft_iou']['mean']} | areaCov90={d['ens24_area_cov90']} | ringCov90={d['ring_cov90_mean']}")
    print("  Cross-region transfer:", json.dumps(cross_region))
    print("  L2 descriptor audit:", json.dumps(l2_desc_audit))


if __name__ == "__main__":
    main()
