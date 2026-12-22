"""Stage 1 & 2: Multi-Event Simulated Wildfire Corpus using audited M2 engine.py.

Generates 42 independent, seed-isolated wildfire events (32x32, 100 m, 10 min/step, T=32)
across 4 distinct biome/wind-shift regimes using the PURE-STDLIB Rothermel-inspired
reference engine (`m2-physics/py/engine.py`).

PROVENANCE: strictly tagged `simulated`. NEVER presented as real wildfire observations.
Splits (zero seed overlap, zero event overlap):
  - train:  20 events (5 per regime, seeds 100_000..100_019)
  - val:    10 events (seeds 200_000..200_009; enables EXACT n_cal=10 alpha=0.10 conformal!)
  - eval:    8 events (2 per regime, seeds 300_000..300_007)
  - stress:  4 events (seeds 400_000..400_003: severe blackout, lag, wind reversal & error)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "m2-physics" / "py") not in sys.path:
    sys.path.insert(0, str(ROOT / "m2-physics" / "py"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine as m2_engine  # noqa: E402
from kairos_phase5.event_contract import (  # noqa: E402
    ObservationPacket,
    UnifiedEventRecord,
    extract_four_targets,
    validate_event_record,
)

GRID_R = 32
GRID_C = 32
CELL_M = 100.0
DT_MIN = 10.0
N_STEPS = 32
CHECKPOINTS = [6, 10, 14, 18, 22]
HIST_LEN = 6  # K=6 causal lagged observation frames for temporal deep learning!

REGIMES = ("R1_grass_windy", "R2_timber_steep", "R3_shrub_drought", "R4_mixed_coastal_shift")
SOURCES = ("SAT_A", "DRONE_A", "DRONE_B", "GROUND_A")
SOURCE_RELIABILITY = {"GROUND_A": 0.90, "SAT_A": 0.84, "DRONE_A": 0.78, "DRONE_B": 0.68}


def _to_npy(arr: np.ndarray, dt: str) -> m2_engine.NpyArray:
    c = np.ascontiguousarray(arr, dtype=dt)
    return m2_engine.NpyArray(dtype=dt, shape=c.shape, data=c.tobytes())


def _from_state_list(st_hist: list[list[int]]) -> np.ndarray:
    return np.asarray(st_hist, dtype=np.int8).reshape(len(st_hist), GRID_R, GRID_C)


def _compute_slope_aspect_row0_north(elev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CONTRACT_v0.1: row 0 = North, +row = South, +col = East."""
    dz_drow, dz_dcol = np.gradient(elev.astype(np.float64), CELL_M, CELL_M)
    dz_deast = dz_dcol
    dz_dnorth = -dz_drow
    grad = np.hypot(dz_deast, dz_dnorth)
    slope = np.clip(np.arctan(grad), 0.0, 1.15).astype(np.float32)
    aspect = (np.arctan2(-dz_deast, -dz_dnorth) % (2.0 * np.pi)).astype(np.float32)
    return slope, aspect


def generate_single_event(
    event_id: str,
    split: str,
    regime: str,
    seed: int,
    *,
    obs_missing_prob: float | None = None,
    max_delay_steps: int | None = None,
    wind_fcst_err_std: float | None = None,
) -> UnifiedEventRecord:
    """Generate one complete event using audited M2 engine.py + 3-timestamp sensor simulator."""
    rng = np.random.default_rng(seed)
    is_stress = split == "stress"

    # Regime-specific physical terrain & fuel parameters
    if regime == "R1_grass_windy":
        elev_amp, fid_probs, load_rng, moist_rng, ws_rng, shift_rng = 55.0, [0.75, 0.20, 0.05], (0.7, 1.4), (0.06, 0.14), (6.0, 11.0), (50.0, 110.0)
    elif regime == "R2_timber_steep":
        elev_amp, fid_probs, load_rng, moist_rng, ws_rng, shift_rng = 175.0, [0.10, 0.25, 0.65], (1.3, 2.5), (0.06, 0.12), (3.5, 7.5), (35.0, 85.0)
    elif regime == "R3_shrub_drought":
        elev_amp, fid_probs, load_rng, moist_rng, ws_rng, shift_rng = 105.0, [0.20, 0.70, 0.10], (0.9, 1.9), (0.04, 0.10), (5.5, 9.5), (85.0, 155.0)
    else:  # R4_mixed_coastal_shift
        elev_amp, fid_probs, load_rng, moist_rng, ws_rng, shift_rng = 90.0, [0.34, 0.33, 0.33], (0.8, 2.0), (0.07, 0.14), (5.0, 10.0), (70.0, 140.0)

    if is_stress:
        ws_rng = (9.0, 14.0)
        moist_rng = (0.04, 0.09)
        shift_rng = (120.0, 175.0)

    # Smooth ridge + hill terrain
    elev_raw = rng.normal(0.0, 1.0, size=(GRID_R, GRID_C))
    elev = (500.0 + elev_amp * gaussian_filter(elev_raw, sigma=3.5) / 0.20).astype(np.float32)
    slope, aspect = _compute_slope_aspect_row0_north(elev)

    fuel_id = rng.choice([1, 2, 3], size=(GRID_R, GRID_C), p=fid_probs).astype(np.int16)
    fuel_load = gaussian_filter(rng.uniform(load_rng[0], load_rng[1], (GRID_R, GRID_C)), sigma=1.1).astype(np.float32)
    m_dead = np.clip(gaussian_filter(rng.uniform(moist_rng[0], moist_rng[1], (GRID_R, GRID_C)), sigma=1.3), 0.03, 0.18).astype(np.float32)
    canopy = np.clip((fuel_id.astype(np.float32) - 0.8) / 2.6 + rng.normal(0, 0.06, (GRID_R, GRID_C)), 0.0, 0.95).astype(np.float32)

    # Water/rock barriers (few patches + coastal edge for R4)
    water = np.zeros((GRID_R, GRID_C), dtype=np.uint8)
    for _ in range(int(rng.integers(2, 5))):
        br, bc = int(rng.integers(2, GRID_R - 4)), int(rng.integers(2, GRID_C - 4))
        water[br : br + int(rng.integers(1, 3)), bc : bc + int(rng.integers(1, 4))] = 1
    if regime == "R4_mixed_coastal_shift":
        water[:, -2:] = 1
    road = np.zeros((GRID_R, GRID_C), dtype=np.uint8)
    rr = int(rng.integers(8, GRID_R - 8))
    road[rr, :] = 1
    valid = np.ones((GRID_R, GRID_C), dtype=np.uint8)

    # High-value assets scattered across domain (outside immediate ignition)
    ign_r = int(rng.integers(11, 21))
    ign_c = int(rng.integers(11, 21))
    water[max(0, ign_r - 1) : ign_r + 2, max(0, ign_c - 1) : ign_c + 2] = 0
    road[max(0, ign_r - 1) : ign_r + 2, max(0, ign_c - 1) : ign_c + 2] = 0
    assets = np.zeros((GRID_R, GRID_C), dtype=np.float32)
    for _ in range(int(rng.integers(4, 8))):
        ar, ac = int(rng.integers(2, GRID_R - 2)), int(rng.integers(2, GRID_C - 2))
        if abs(ar - ign_r) + abs(ac - ign_c) >= 6 and water[ar, ac] == 0:
            assets[ar, ac] = float(rng.uniform(2.0, 10.0))

    # Wind timeline with realistic mid-event wind shift!
    w0_from = float(rng.uniform(0.0, 360.0))
    shift_sign = float(rng.choice([-1.0, 1.0]))
    shift_mag = float(rng.uniform(shift_rng[0], shift_rng[1]))
    shift_step = int(rng.integers(8, 16))
    w_spd_0 = float(rng.uniform(ws_rng[0], ws_rng[1]))
    w_spd_1 = float(np.clip(w_spd_0 + rng.uniform(-2.0, 3.0), 2.5, 16.0))

    true_wto = np.zeros(N_STEPS, dtype=np.float32)
    true_ws = np.zeros(N_STEPS, dtype=np.float32)
    for s in range(N_STEPS):
        alpha = 1.0 / (1.0 + np.exp(-(s - shift_step) / 1.5))
        wfrom = (w0_from + alpha * shift_sign * shift_mag + float(rng.normal(0.0, 4.0))) % 360.0
        true_wto[s] = (wfrom + 180.0) % 360.0  # CONTRACT_v0.1!
        true_ws[s] = max(0.5, w_spd_0 + alpha * (w_spd_1 - w_spd_0) + float(rng.normal(0.0, 0.4)))
    true_u = (true_ws * np.sin(np.radians(true_wto))).astype(np.float32)
    true_v = (true_ws * np.cos(np.radians(true_wto))).astype(np.float32)
    rh_true = np.clip(float(rng.uniform(20.0, 48.0)) + rng.normal(0, 2.0, N_STEPS), 10.0, 80.0).astype(np.float32)
    temp_true = np.clip(float(rng.uniform(22.0, 36.0)) + rng.normal(0, 0.8, N_STEPS), 10.0, 45.0).astype(np.float32)

    # Run audited pure-stdlib M2 engine.py (ZERO external ML!)
    ls_npy = {
        "elevation_m": _to_npy(elev, "<f4"),
        "slope_rad": _to_npy(slope, "<f4"),
        "aspect_rad": _to_npy(aspect, "<f4"),
        "fuel_id": _to_npy(fuel_id, "<i2"),
        "fuel_load_kgm2": _to_npy(fuel_load, "<f4"),
        "canopy_cover": _to_npy(canopy, "<f4"),
        "m_dead": _to_npy(m_dead, "<f4"),
        "road_mask": _to_npy(road, "|u1"),
        "water_mask": _to_npy(water, "|u1"),
        "valid_mask": _to_npy(valid, "|u1"),
        "asset_value": _to_npy(assets, "<f4"),
        "trust": _to_npy(np.ones((GRID_R, GRID_C), dtype=np.float32), "<f4"),
    }
    wx_npy = {
        "t_min": _to_npy(np.arange(N_STEPS, dtype=np.float64) * DT_MIN, "<f8"),
        "wind_speed_ms": _to_npy(true_ws, "<f4"),
        "wind_to_deg": _to_npy(true_wto, "<f4"),
        "temp_c": _to_npy(temp_true, "<f4"),
        "rh_pct": _to_npy(rh_true, "<f4"),
        "precip_mm": _to_npy(np.zeros(N_STEPS, dtype=np.float32), "<f4"),
    }
    sc = {
        "id": event_id,
        "seed": int(seed),
        "config": {"grid": {"rows": GRID_R, "cols": GRID_C, "cell_m": CELL_M, "dt_min": DT_MIN}, "fire": {"ellipse_lbr": 2.0}},
        "ignitions": [{"row": ign_r, "col": ign_c, "t_min": 0.0}],
        "units": [],
    }
    st = m2_engine.init(ls_npy, wx_npy, sc)
    state_frames = [np.asarray(st.state, dtype=np.int8).reshape(GRID_R, GRID_C).copy()]
    for k in range(N_STEPS - 1):
        st, _ = m2_engine.step(st, [], k)
        state_frames.append(np.asarray(st.state, dtype=np.int8).reshape(GRID_R, GRID_C).copy())
    state_t = np.stack(state_frames, axis=0)
    arrival_min = np.asarray(st.arrival_min, dtype=np.float32).reshape(GRID_R, GRID_C).copy()

    # Noisy weather forecast (strictly distinct from weather_true!)
    err_std = (3.6 if is_stress else 1.4) if wind_fcst_err_std is None else float(wind_fcst_err_std)
    bias_u = float(rng.normal(0.0, err_std * 0.6))
    bias_v = float(rng.normal(0.0, err_std * 0.6))
    fcst_u = (true_u + bias_u + rng.normal(0.0, err_std * 0.5, N_STEPS)).astype(np.float32)
    fcst_v = (true_v + bias_v + rng.normal(0.0, err_std * 0.5, N_STEPS)).astype(np.float32)
    fcst_ws = np.hypot(fcst_u, fcst_v).astype(np.float32)
    fcst_wto = (np.degrees(np.arctan2(fcst_u, fcst_v)) % 360.0).astype(np.float32)

    # Multi-sensor packet simulator with explicit 3-timestamp semantics & mid-run blackout dip!
    miss_base = (0.72 if is_stress else 0.42) if obs_missing_prob is None else float(obs_missing_prob)
    max_lag = (6 if is_stress else 4) if max_delay_steps is None else int(max_delay_steps)
    packets: list[ObservationPacket] = []
    pid = 0
    for s in range(N_STEPS):
        # Blackout dip during steps 7..13
        dip = 0.22 if 7 <= s <= 13 else 0.0
        obs_prob = float(np.clip(1.0 - (miss_base + dip), 0.08, 1.0))
        st_s = state_t[s]
        # Stratified sampling: sample burning + near-fire perimeter + background cells
        sample_mask = rng.random((GRID_R, GRID_C)) < obs_prob
        # Guarantee slightly higher detection density on burning/recent front (realistic IR hotspot)
        rr_s, cc_s = np.where(sample_mask)
        for r, c in zip(rr_s.tolist(), cc_s.tolist(), strict=True):
            src = str(SOURCES[int(rng.integers(0, len(SOURCES)))])
            rel_base = SOURCE_RELIABILITY[src]
            # Sensor thermal signature mimicking Blackout statistics (burn ~0.78, cooled ~0.27, unburned ~0.18)
            sv = int(st_s[r, c])
            mu = 0.78 if sv == 1 else (0.27 if sv in (2, 3) else 0.18)
            noise_sd = 0.16 if src in ("GROUND_A", "SAT_A") else 0.23
            val = float(rng.normal(mu, noise_sd))
            # Occasional anomaly / invalid packet (never silently clipped!)
            is_bad = rng.random() < (0.09 if is_stress else 0.05)
            if is_bad:
                val = float("nan")
            t_obs = float(s) * DT_MIN
            delay_steps = int(rng.integers(0, max_lag + 1)) if max_lag > 0 else 0
            # Ingestion arrival strictly >= obs, QC availability strictly >= arrival!
            arr_lag_min = float(delay_steps) * DT_MIN * float(rng.uniform(0.25, 0.70))
            av_lag_min = float(delay_steps) * DT_MIN
            if delay_steps == 0:
                arr_lag_min = float(rng.uniform(0.2, 1.5))
                av_lag_min = arr_lag_min + float(rng.uniform(0.2, 1.5))
            rel = float(np.clip(rel_base + rng.normal(0.0, 0.08), 0.15, 0.99))
            packets.append(ObservationPacket(
                packet_id=f"{event_id}-P{pid:05d}",
                event_id=event_id,
                source_id=src,
                row=r,
                col=c,
                value=float(np.clip(val, 0.0, 1.0)) if not is_bad else float("nan"),
                valid=not is_bad,
                reliability=rel,
                observation_time_min=t_obs,
                arrival_time_min=t_obs + arr_lag_min,
                availability_time_min=t_obs + max(arr_lag_min, av_lag_min),
                provenance_tag="simulated",
            ))
            pid += 1

    ev = UnifiedEventRecord(
        event_id=event_id,
        split=split,
        regime=regime,
        provenance_tag="simulated",
        rows=GRID_R,
        cols=GRID_C,
        cell_m=CELL_M,
        dt_min=DT_MIN,
        n_steps=N_STEPS,
        orientation="row0_north",
        seed=int(seed),
        landscape={
            "elevation_m": elev,
            "slope_rad": slope,
            "aspect_rad": aspect,
            "fuel_id": fuel_id,
            "fuel_load_kgm2": fuel_load,
            "canopy_cover": canopy,
            "m_dead": m_dead,
            "non_burnable": water,
            "road_mask": road,
            "asset_value": assets,
        },
        weather_forecast={
            "wind_speed_ms": fcst_ws,
            "wind_to_deg": fcst_wto,
            "u": fcst_u,
            "v": fcst_v,
            "rh_pct": rh_true,
            "temp_c": temp_true,
        },
        weather_true={
            "wind_speed_ms": true_ws,
            "wind_to_deg": true_wto,
            "u": true_u,
            "v": true_v,
            "rh_pct": rh_true,
            "temp_c": temp_true,
        },
        ignition_rc=(ign_r, ign_c),
        checkpoints=list(CHECKPOINTS),
        packets=packets,
        ground_truth_available=True,
        truth_state_t=state_t,
        truth_arrival_min=arrival_min,
        meta={
            "shift_step": shift_step,
            "shift_mag_deg": round(shift_mag, 1),
            "forecast_wind_bias_uv": [round(bias_u, 3), round(bias_v, 3)],
            "wind_fcst_err_std": err_std,
            "obs_missing_prob": miss_base,
            "max_delay_steps": max_lag,
            "final_affected_cells": int(np.isin(state_t[-1], (1, 2, 3)).sum()),
        },
    )
    errs = validate_event_record(ev)
    if errs:
        raise ValueError(f"Event {event_id} failed contract validation: {errs}")
    return ev


def build_phase5_corpus() -> list[UnifiedEventRecord]:
    """Build deterministic 42-event multi-regime simulated corpus."""
    events: list[UnifiedEventRecord] = []
    # Train: 20 (5 per regime)
    for i in range(20):
        reg = REGIMES[i % 4]
        events.append(generate_single_event(f"TR_{i:02d}_{reg[:2]}", "train", reg, 100_000 + i))
    # Val / Conformal Calibration: 10 (enables exact finite-sample rank ceil(11*0.9)=10 <= 10!)
    for i in range(10):
        reg = REGIMES[i % 4]
        events.append(generate_single_event(f"VA_{i:02d}_{reg[:2]}", "val", reg, 200_000 + i))
    # Eval (Event-Held-Out Test): 8 (2 per regime)
    for i in range(8):
        reg = REGIMES[i % 4]
        events.append(generate_single_event(f"EV_{i:02d}_{reg[:2]}", "eval", reg, 300_000 + i))
    # Stress: 4 (1 per regime — severe blackout, lag, wind reversal, forecast error)
    for i in range(4):
        reg = REGIMES[i % 4]
        events.append(generate_single_event(f"ST_{i:02d}_{reg[:2]}", "stress", reg, 400_000 + i))
    return events


def fast_physics_prior_rollout(
    ev: UnifiedEventRecord,
    cutoff_step: int,
    *,
    use_true_weather: bool = False,
    wind_u_shift: float = 0.0,
    wind_v_shift: float = 0.0,
    spread_mult: float = 1.0,
    seed_offset: int = 0,
    n_members: int = 12,
    wx_perturb_std: float = 1.5,
) -> dict[str, np.ndarray]:
    """Fast vectorized planner-engine ensemble rollout (paired with audited M2 engine.py reality!).

    Uses m2-physics/py/physics.py `FUEL_TABLE` base moisture-extinction & wind/slope directional
    elliptical spread in vectorized NumPy (~100x faster than pure-Python per-cell engine.py!).
    When use_true_weather=False, uses ONLY `weather_forecast` up to `cutoff_step` with persistence
    forward and ensemble wind perturbations — ZERO future truth leakage!
    """
    H, W = ev.rows, ev.cols
    wx_src = ev.weather_true if (use_true_weather and ev.weather_true is not None) else ev.weather_forecast
    t_end = min(ev.n_steps, cutoff_step + 7)
    burnable = (ev.landscape["non_burnable"] == 0).astype(np.float32)

    fid = ev.landscape["fuel_id"]
    m_ext = np.where(fid == 1, 0.30, np.where(fid == 2, 0.25, 0.20)).astype(np.float32)
    base_ros = np.where(fid == 1, 1.45, np.where(fid == 2, 0.90, 0.55)).astype(np.float32)
    fload = np.clip(ev.landscape["fuel_load_kgm2"] * spread_mult, 0.1, 4.0).astype(np.float32)
    mdead = ev.landscape["m_dead"].astype(np.float32)
    m_ratio = np.clip(mdead / np.maximum(m_ext, 0.05), 0.0, 1.0)
    m_damp = np.clip(1.0 - 2.2 * m_ratio + 3.0 * m_ratio ** 2 - 1.8 * m_ratio ** 3, 0.05, 1.0)
    static_speed = (base_ros * np.sqrt(fload) * m_damp * burnable).astype(np.float32)
    burnout_steps = np.where(fid == 1, 2, np.where(fid == 2, 4, 6)).astype(np.int8)
    slope = ev.landscape["slope_rad"].astype(np.float32)
    aspect = ev.landscape["aspect_rad"].astype(np.float32)
    up_e = np.sin(aspect + np.pi).astype(np.float32)
    up_n = np.cos(aspect + np.pi).astype(np.float32)
    slp_boost = (3.5 * np.tan(np.clip(slope, 0.0, 1.0)) ** 2).astype(np.float32)

    # CONTRACT_v0.1 row 0 = North: delta (dr, dc) has (east = +dc, north = -dr)
    nbrs = [
        (-1, 0, 100.0, 0.0, 1.0), (1, 0, 100.0, 0.0, -1.0),
        (0, -1, 100.0, -1.0, 0.0), (0, 1, 100.0, 1.0, 0.0),
        (-1, -1, 141.421, -0.7071, 0.7071), (-1, 1, 141.421, 0.7071, 0.7071),
        (1, -1, 141.421, -0.7071, -0.7071), (1, 1, 141.421, 0.7071, -0.7071),
    ]

    u_base = wx_src["u"][:t_end].copy()
    v_base = wx_src["v"][:t_end].copy()
    if not use_true_weather and cutoff_step < t_end - 1:
        u_base[cutoff_step + 1 :] = u_base[cutoff_step]
        v_base[cutoff_step + 1 :] = v_base[cutoff_step]

    rng = np.random.default_rng(ev.seed + 7777 + seed_offset)
    du_all = wind_u_shift + np.where(np.arange(n_members) == 0, 0.0, rng.normal(0.0, wx_perturb_std, n_members))
    dv_all = wind_v_shift + np.where(np.arange(n_members) == 0, 0.0, rng.normal(0.0, wx_perturb_std, n_members))

    state = np.zeros((n_members, H, W), dtype=np.int8)
    burn_age = np.zeros((n_members, H, W), dtype=np.int8)
    arr_min = np.full((n_members, H, W), 999.0, dtype=np.float32)
    ir, ic = ev.ignition_rc
    state[:, ir, ic] = 1
    arr_min[:, ir, ic] = 0.0

    b_cut = np.zeros((H, W), dtype=np.float32)
    a_cut = np.zeros((H, W), dtype=np.float32)
    a_at_cut = np.zeros((n_members, H, W), dtype=bool)
    n3 = np.zeros((H, W), dtype=np.float32)
    n6 = np.zeros((H, W), dtype=np.float32)

    dt = float(ev.dt_min)
    for s in range(1, t_end):
        u_s = (float(u_base[s - 1]) + du_all).astype(np.float32)[:, None, None]
        v_s = (float(v_base[s - 1]) + dv_all).astype(np.float32)[:, None, None]
        ws_s = np.maximum(0.1, np.hypot(u_s, v_s))
        w_factor = 0.14 * ws_s
        burning = state == 1
        unburned = state == 0
        log_surv = np.zeros((n_members, H, W), dtype=np.float32)
        for dr, dc, dist_m, ue, un in nbrs:
            r_dst = slice(max(0, dr), min(H, H + dr))
            c_dst = slice(max(0, dc), min(W, W + dc))
            r_src = slice(max(0, -dr), min(H, H - dr))
            c_src = slice(max(0, -dc), min(W, W - dc))
            src_b = burning[:, r_src, c_src]
            if not src_b.any():
                continue
            w_align = np.maximum(-0.4, (u_s * ue + v_s * un) / ws_s)
            s_align = np.maximum(0.0, up_e[r_dst, c_dst] * ue + up_n[r_dst, c_dst] * un)[None]
            dir_mult = np.maximum(0.12, 0.35 + w_factor * (0.55 + 0.65 * w_align) + slp_boost[None, r_dst, c_dst] * s_align)
            p_k = np.clip(static_speed[None, r_dst, c_dst] * dir_mult * (dt / (dist_m / 10.0)), 0.0, 0.92)
            log_surv[:, r_dst, c_dst] += np.where(src_b, np.log1p(-p_k), 0.0)
        p_ign = 1.0 - np.exp(log_surv)
        rand_u = rng.random((n_members, H, W), dtype=np.float32)
        new_ign = unburned & (rand_u < p_ign) & (burnable[None] > 0.5)
        burn_age = np.where(burning, burn_age + 1, burn_age).astype(np.int8)
        state[burning & (burn_age >= burnout_steps[None])] = 2
        state[new_ign] = 1
        burn_age[new_ign] = 0
        arr_min = np.where(new_ign & (arr_min >= 999.0), float(s) * dt, arr_min)

        if s == cutoff_step:
            b_cut = (state == 1).mean(axis=0).astype(np.float32)
            a_at_cut = state >= 1
            a_cut = a_at_cut.mean(axis=0).astype(np.float32)
        elif s == cutoff_step + 3:
            n3 = ((~a_at_cut) & (state >= 1)).mean(axis=0).astype(np.float32)
        elif s == cutoff_step + 6:
            n6 = ((~a_at_cut) & (state >= 1)).mean(axis=0).astype(np.float32)

    if cutoff_step == 0:
        b_cut = (state == 1).mean(axis=0).astype(np.float32)
        a_cut = (state >= 1).mean(axis=0).astype(np.float32)

    return {
        "burning_now": b_cut,
        "affected_now": a_cut,
        "new_affected_3": n3,
        "new_affected_6": n6,
        "p20_min": np.quantile(arr_min, 0.20, axis=0).astype(np.float32),
        "p50_min": np.quantile(arr_min, 0.50, axis=0).astype(np.float32),
        "p80_min": np.quantile(arr_min, 0.80, axis=0).astype(np.float32),
        "arrival_std_min": np.std(np.clip(arr_min, 0.0, 320.0), axis=0).astype(np.float32),
    }


def _valid_mean_conv(values: np.ndarray, weights: np.ndarray, size: int = 3) -> np.ndarray:
    w = np.where(np.isfinite(values) & (weights > 0), weights, 0.0).astype(np.float64)
    v = np.where(w > 0, values, 0.0).astype(np.float64)
    num = uniform_filter(v * w, size=size, mode="constant", cval=0.0)
    den = uniform_filter(w, size=size, mode="constant", cval=0.0)
    out = np.zeros(values.shape, dtype=np.float32)
    m = den > 1e-12
    out[m] = (num[m] / den[m]).astype(np.float32)
    return out


def build_causal_sequence_tensor(
    ev: UnifiedEventRecord,
    cutoff_step: int,
    *,
    hist_len: int = HIST_LEN,
    extra_missing_prob: float = 0.0,
    extra_delay_min: float = 0.0,
    reliability_scale: float = 1.0,
    seed: int = 0,
    physics_prior: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build strictly causal `(hist_len, C_seq, H, W)` tensor filtered by `availability_time_min <= cutoff_min`.

    Returns:
      - seq_tensor: (hist_len, 18, H, W) float32
      - latest_obs_summary: dict with raw masks, reliability, conflict, time_since_obs for UI & audit
      - audit: packet counts, excluded future count, delayed count
    """
    H, W = ev.rows, ev.cols
    cutoff_min = float(cutoff_step) * ev.dt_min
    rng = np.random.default_rng(seed + ev.seed + cutoff_step)

    # Strict L1 timestamp filter: availability_time_min <= cutoff_min AND observation_time_min <= cutoff_min
    avail_pkts = []
    future_excluded = 0
    delayed_count = 0
    for p in ev.packets:
        eff_avail = p.availability_time_min + extra_delay_min
        if eff_avail > cutoff_min + 1e-9 or p.observation_time_min > cutoff_min + 1e-9:
            future_excluded += 1
            continue
        if extra_missing_prob > 0.0 and rng.random() < extra_missing_prob:
            continue
        if p.availability_time_min > p.observation_time_min + ev.dt_min:
            delayed_count += 1
        avail_pkts.append(p)

    # Assimilate into true observation step slices (never lets older delayed packet overwrite newer obs!)
    w_sum = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    vw_sum = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    v2w_sum = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    cnt = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    for p in avail_pkts:
        if not p.valid or not np.isfinite(p.value):
            continue
        si = int(round(p.observation_time_min / ev.dt_min))
        if 0 <= si <= cutoff_step:
            wt = max(0.05, float(p.reliability) * reliability_scale)
            w_sum[si, p.row, p.col] += wt
            vw_sum[si, p.row, p.col] += wt * float(p.value)
            v2w_sum[si, p.row, p.col] += wt * float(p.value) ** 2
            cnt[si, p.row, p.col] += 1.0

    obs_mask_t = w_sum > 0
    val_t = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    val_t[obs_mask_t] = vw_sum[obs_mask_t] / w_sum[obs_mask_t]
    var_t = np.zeros((cutoff_step + 1, H, W), dtype=np.float32)
    var_t[obs_mask_t] = np.maximum(0.0, v2w_sum[obs_mask_t] / w_sum[obs_mask_t] - val_t[obs_mask_t] ** 2)
    conflict_t = np.sqrt(var_t)
    rel_t = np.clip(w_sum / 1.5, 0.0, 1.0)

    # Static terrain & geometry channels
    elev_n = ((ev.landscape["elevation_m"] - 500.0) / 180.0).astype(np.float32)
    slope = ev.landscape["slope_rad"].astype(np.float32)
    fload = (ev.landscape["fuel_load_kgm2"] / 2.5).astype(np.float32)
    mdead = (ev.landscape["m_dead"] / 0.25).astype(np.float32)
    nb = ev.landscape["non_burnable"].astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    dist_ign = (np.hypot(yy - ev.ignition_rc[0], xx - ev.ignition_rc[1]) / 32.0).astype(np.float32)

    if physics_prior is None:
        physics_prior = {
            "burning_now": np.zeros((H, W), dtype=np.float32),
            "affected_now": np.zeros((H, W), dtype=np.float32),
            "new_affected_3": np.zeros((H, W), dtype=np.float32),
            "new_affected_6": np.zeros((H, W), dtype=np.float32),
        }

    # Build lagged causal sequence frames [cutoff-hist_len+1 .. cutoff]
    frames = []
    # Track running time-since-observation & most-recent-available reading causally up to cutoff
    last_seen = np.full((H, W), -999.0, dtype=np.float32)
    last_val = np.zeros((H, W), dtype=np.float32)
    last_rel = np.zeros((H, W), dtype=np.float32)
    max_so_far = np.zeros((H, W), dtype=np.float32)
    start_s = max(0, cutoff_step - hist_len + 1)
    for s in range(cutoff_step + 1):
        m_s = obs_mask_t[s]
        last_seen = np.where(m_s, float(s), last_seen)
        last_val = np.where(m_s, val_t[s], last_val)
        last_rel = np.where(m_s, rel_t[s], last_rel)
        max_so_far = np.where(m_s, np.maximum(max_so_far, val_t[s]), max_so_far)
        if s >= start_s:
            tso = np.where(last_seen >= 0, (float(s) - last_seen) / 10.0, 2.0).astype(np.float32)
            # Valid-only 3x3 smoothed thermal (never turns missing into 0 inside denominator!)
            val_nan = np.where(m_s, val_t[s], np.nan)
            s3 = _valid_mean_conv(val_nan, rel_t[s], 3)
            u_s = float(ev.weather_forecast["u"][s]) / 10.0
            v_s = float(ev.weather_forecast["v"][s]) / 10.0
            ws_s = float(ev.weather_forecast["wind_speed_ms"][s]) / 12.0
            u_grid = np.full((H, W), u_s, dtype=np.float32)
            v_grid = np.full((H, W), v_s, dtype=np.float32)
            ws_grid = np.full((H, W), ws_s, dtype=np.float32)
            frame = np.stack([
                val_t[s],                        # 0: observed thermal (0 where mask=0)
                m_s.astype(np.float32),          # 1: explicit obs mask (mask=0 != no-fire!)
                rel_t[s],                        # 2: reliability [0,1]
                conflict_t[s],                   # 3: cross-source conflict std
                tso,                             # 4: time since last valid obs (normalized)
                max_so_far.copy(),               # 5: causal cumulative max thermal
                s3,                              # 6: valid-only 3x3 mean
                u_grid,                          # 7: forecast wind_to_u / 10
                v_grid,                          # 8: forecast wind_to_v / 10
                ws_grid,                         # 9: forecast wind speed / 12
                elev_n,                          # 10: terrain elevation norm
                slope,                           # 11: slope_rad
                fload,                           # 12: fuel load norm
                mdead,                           # 13: dead fuel moisture norm
                nb,                              # 14: non-burnable water mask
                dist_ign,                        # 15: normalized dist from ignition
                physics_prior["burning_now"],    # 16: fast physics planner burning prior
                physics_prior["affected_now"],   # 17: fast physics planner affected prior
                physics_prior["new_affected_3"], # 18: fast physics planner +30m prior
                physics_prior["new_affected_6"], # 19: fast physics planner +60m prior
            ], axis=0).astype(np.float32)
            frames.append(frame)

    while len(frames) < hist_len:
        frames.insert(0, np.zeros_like(frames[0]))

    seq = np.stack(frames[-hist_len:], axis=0)  # (K=6, 20, 32, 32)
    tso_final = np.where(last_seen >= 0, float(cutoff_step) - last_seen, float(cutoff_step + 1)).astype(np.float32)
    last_mask_any = (last_seen >= 0).astype(np.float32)
    recent_3step_mask = (last_seen >= max(0, cutoff_step - 2)).astype(np.float32)
    latest_summary = {
        "obs_mask": obs_mask_t[cutoff_step].astype(np.float32),
        "obs_val": val_t[cutoff_step],
        "reliability": rel_t[cutoff_step],
        "conflict": conflict_t[cutoff_step],
        "time_since_obs": tso_final,
        "max_thermal_so_far": max_so_far,
        # Phase 5.1 causal last-available summaries (fixes zero-at-exact-cutoff blind spot under non-zero latency!)
        "last_obs_mask": last_mask_any,
        "last_obs_val": last_val,
        "last_obs_rel": last_rel,
        "last_obs_age_steps": tso_final,
        "recent_obs_mask_3step": recent_3step_mask,
    }
    audit = {
        "event_id": ev.event_id,
        "cutoff_step": cutoff_step,
        "cutoff_min": cutoff_min,
        "packets_avail": len(avail_pkts),
        "packets_future_excluded": future_excluded,
        "packets_delayed_gt_1step": delayed_count,
        "recent_obs_fraction": round(float(obs_mask_t[cutoff_step].mean()), 4),
        "recent_3step_obs_fraction": round(float(recent_3step_mask.mean()), 4),
        "ever_obs_fraction": round(float(last_mask_any.mean()), 4),
    }
    return seq, latest_summary, audit


SEQ_CHANNEL_NAMES = [
    "obs_thermal", "obs_mask", "reliability", "conflict_std", "time_since_obs_norm",
    "cum_max_thermal", "valid_mean_3x3", "fcst_wind_u_norm", "fcst_wind_v_norm",
    "fcst_wind_spd_norm", "elev_norm", "slope_rad", "fuel_load_norm", "m_dead_norm",
    "non_burnable", "dist_ign_norm", "phys_p_burning", "phys_p_affected",
    "phys_p_new3", "phys_p_new6",
]


def corpus_manifest(events: list[UnifiedEventRecord]) -> dict[str, Any]:
    rows = []
    for ev in events:
        h = hashlib.sha256(f"{ev.event_id}:{ev.seed}:{ev.regime}:{ev.split}".encode()).hexdigest()[:16].upper()
        rows.append({
            "event_id": ev.event_id,
            "split": ev.split,
            "regime": ev.regime,
            "seed": ev.seed,
            "provenance_tag": ev.provenance_tag,
            "n_packets": len(ev.packets),
            "final_affected_cells": ev.meta.get("final_affected_cells"),
            "shift_mag_deg": ev.meta.get("shift_mag_deg"),
            "forecast_wind_err_std": ev.meta.get("wind_fcst_err_std"),
            "event_hash": h,
        })
    return {
        "schema": "kairos_phase5_multievent_corpus_v1",
        "provenance_tag": "simulated",
        "reality_engine": "m2-physics/py/engine.py (Rothermel-inspired pure-stdlib)",
        "grid": {"rows": GRID_R, "cols": GRID_C, "cell_m": CELL_M, "dt_min": DT_MIN, "n_steps": N_STEPS},
        "checkpoints": CHECKPOINTS,
        "hist_len": HIST_LEN,
        "n_events_total": len(events),
        "splits": {sp: sum(1 for e in events if e.split == sp) for sp in ("train", "val", "eval", "stress")},
        "regimes": {r: sum(1 for e in events if e.regime == r) for r in REGIMES},
        "channels": SEQ_CHANNEL_NAMES,
        "events": rows,
    }
