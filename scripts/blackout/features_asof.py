"""Central as-of-checkpoint feature builder & delayed-observation assimilation engine.

CRITICAL LEAKAGE GUARANTEE:
Both CAL01 training/validation AND BLIND01/BLIND02 inference call the exact same
function `build_asof_checkpoint(...)`, which IMMEDIATELY filters thermal and weather
packets to `available_step <= cutoff_step` AND `event_step <= cutoff_step`.
Packets with `event_step > cutoff_step` (impossible chronology) are counted and excluded.
Unobserved cells are NEVER treated as no-fire zeros: spatial smoothing uses masked
valid-only normalized convolutions.

COORDINATE CONVENTION (empirically verified on CAL01 steps 30 & 42):
- cell_idx = row * 64 + col, where x_m = col * 100 (East) and y_m = row * 100 (North).
- Vector from (r, c) to (r+dr, c+dc) has (east = dc*100, north = dr*100).
- Wind vector (wind_to_u_ms, wind_to_v_ms) points toward (east, north) where air MOVES.
- North-up display layers apply np.flipud when rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

GRID_ROWS = 64
GRID_COLS = 64
CELL_M = 100.0
DT_MIN = 10.0
SOURCES = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")

# Documented heuristic prior reliability weights (reflecting sensor_sources.csv metadata:
# broad/anchor reliability vs mobile conflicting samplers; actual empirical stats are
# logged alongside and NEVER leaked from BLIND scenarios).
SOURCE_PRIOR_RELIABILITY: dict[str, float] = {
    "GROUND_A": 0.90,
    "SAT_A": 0.85,
    "DRONE_A": 0.80,
    "DRONE_B": 0.72,
}

# 8-connected neighbor offsets: (dr, dc, distance_m, unit_east, unit_north)
NEIGHBORS_8 = [
    (-1, 0, 100.0, 0.0, -1.0),
    (1, 0, 100.0, 0.0, 1.0),
    (0, -1, 100.0, -1.0, 0.0),
    (0, 1, 100.0, 1.0, 0.0),
    (-1, -1, 141.421356, -0.70710678, -0.70710678),
    (-1, 1, 141.421356, 0.70710678, -0.70710678),
    (1, -1, 141.421356, -0.70710678, 0.70710678),
    (1, 1, 141.421356, 0.70710678, 0.70710678),
]


def _valid_mean_conv(values: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    """Valid-only weighted neighborhood mean; returns NaN where neighborhood has zero weight."""
    w = np.where(np.isfinite(values) & (weights > 0), weights, 0.0).astype(np.float64)
    v = np.where(w > 0, values, 0.0).astype(np.float64)
    num = uniform_filter(v * w, size=size, mode="constant", cval=0.0)
    den = uniform_filter(w, size=size, mode="constant", cval=0.0)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    mask = den > 1e-12
    out[mask] = (num[mask] / den[mask]).astype(np.float32)
    return out


def _valid_max_dilate(values: np.ndarray, valid_mask: np.ndarray, radius: int) -> np.ndarray:
    """Valid-only max over square window of half-width `radius`."""
    arr = np.where(valid_mask & np.isfinite(values), values, -1.0).astype(np.float32)
    out = arr.copy()
    H, W = arr.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.full_like(arr, -1.0)
            rs_src = slice(max(0, -dr), min(H, H - dr))
            cs_src = slice(max(0, -dc), min(W, W - dc))
            rs_dst = slice(max(0, dr), min(H, H + dr))
            cs_dst = slice(max(0, dc), min(W, W + dc))
            shifted[rs_dst, cs_dst] = arr[rs_src, cs_src]
            out = np.maximum(out, shifted)
    return np.where(out >= 0.0, out, np.nan).astype(np.float32)


@dataclass
class AsOfCheckpoint:
    scenario_id: str
    cutoff_step: int
    feature_names: list[str]
    features: np.ndarray          # (C, 64, 64) float32
    belief_history: np.ndarray    # (cutoff_step+1, 64, 64) float32 (NaN where step never observed)
    belief_weight: np.ndarray     # (cutoff_step+1, 64, 64) float32
    wind_timeline: np.ndarray     # (cutoff_step+1, 2) float32 [wind_to_u_ms, wind_to_v_ms]
    wx_fields: dict[str, np.ndarray]
    sensor_maps: dict[str, np.ndarray]
    source_stats: dict[str, dict[str, Any]]
    audit: dict[str, Any]


def _reconstruct_belief_history(
    th_avail: pd.DataFrame,
    cutoff_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assimilate valid thermal packets onto their true `event_step` slice.

    Each valid packet contributes strictly at its `event_step` (never overwriting
    a newer valid `event_step`). Within the same `(event_step, cell_idx)`, readings
    across sources and packets are quality-and-reliability weighted.
    """
    T = cutoff_step + 1
    w_sum = np.zeros((T, GRID_ROWS * GRID_COLS), dtype=np.float64)
    vw_sum = np.zeros((T, GRID_ROWS * GRID_COLS), dtype=np.float64)

    valid = th_avail[th_avail["is_valid_value"] & th_avail["thermal_valid"].notna()].copy()
    if len(valid) > 0:
        ev = valid["event_step"].to_numpy(dtype=np.int64)
        idx = valid["cell_idx"].to_numpy(dtype=np.int64)
        val = valid["thermal_valid"].to_numpy(dtype=np.float64)
        q = np.clip(valid["quality_hint"].fillna(0.5).to_numpy(dtype=np.float64), 0.05, 1.0)
        delay = np.maximum(0.0, valid["delay_steps"].to_numpy(dtype=np.float64))
        src_w = np.array([SOURCE_PRIOR_RELIABILITY.get(str(s), 0.7) for s in valid["source_id"]], dtype=np.float64)
        # Weight emphasizes quality_hint and source prior; slight penalty for extreme packet lag
        wt = q * src_w * (1.0 / (1.0 + 0.05 * delay))
        np.add.at(w_sum, (ev, idx), wt)
        np.add.at(vw_sum, (ev, idx), wt * val)

    belief = np.full((T, GRID_ROWS * GRID_COLS), np.nan, dtype=np.float32)
    mask = w_sum > 0
    belief[mask] = (vw_sum[mask] / w_sum[mask]).astype(np.float32)
    return belief.reshape(T, GRID_ROWS, GRID_COLS), w_sum.astype(np.float32).reshape(T, GRID_ROWS, GRID_COLS)


def _interpolate_weather_asof(
    wx_avail: pd.DataFrame,
    cutoff_step: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Interpolate wind vector (u,v), temp, RH as-of cutoff using IDW^2 * recency decay."""
    yy, xx = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]
    grid_x = (xx * CELL_M).astype(np.float64)
    grid_y = (yy * CELL_M).astype(np.float64)

    def _interp_var(df_sub: pd.DataFrame, col: str, decay_tau: float = 6.0, default_val: float = 0.0):
        if len(df_sub) == 0:
            arr = np.full((GRID_ROWS, GRID_COLS), default_val, dtype=np.float32)
            fresh = np.full((GRID_ROWS, GRID_COLS), float(cutoff_step + 1), dtype=np.float32)
            cnt = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
            unc = np.full((GRID_ROWS, GRID_COLS), 1.0, dtype=np.float32)
            return arr, fresh, cnt, unc
        sx = df_sub["x_m"].to_numpy(dtype=np.float64)[:, None, None]
        sy = df_sub["y_m"].to_numpy(dtype=np.float64)[:, None, None]
        vals = df_sub[col].to_numpy(dtype=np.float64)[:, None, None]
        ages = np.maximum(0.0, cutoff_step - df_sub["event_step"].to_numpy(dtype=np.float64))[:, None, None]
        d2 = (grid_x[None] - sx) ** 2 + (grid_y[None] - sy) ** 2 + (200.0 ** 2)
        wt = np.exp(-ages / decay_tau) / d2
        wt_sum = wt.sum(axis=0)
        mean = (wt * vals).sum(axis=0) / np.maximum(wt_sum, 1e-18)
        var = (wt * (vals - mean[None]) ** 2).sum(axis=0) / np.maximum(wt_sum, 1e-18)
        std = np.sqrt(np.maximum(var, 0.0))
        # Recency-weighted nearest age
        min_age = np.min(ages + 0.0 * d2, axis=0)
        # Effective station count (Kish's ESS)
        ess = (wt_sum ** 2) / np.maximum((wt ** 2).sum(axis=0), 1e-18)
        # Latest 6-step station count across domain
        return mean.astype(np.float32), min_age.astype(np.float32), ess.astype(np.float32), std.astype(np.float32)

    valid_wind = wx_avail[wx_avail["ws_is_valid"] & wx_avail["dir_is_valid"] & wx_avail["wind_to_u_ms"].notna()]
    valid_temp = wx_avail[wx_avail["temp_is_valid"] & wx_avail["temp_c_clean"].notna()]
    valid_rh = wx_avail[wx_avail["rh_is_valid"] & wx_avail["humidity_pct_clean"].notna()]

    # Focus recent window for current-state interpolation (fallback to all available)
    recent_w = valid_wind[valid_wind["event_step"] >= max(0, cutoff_step - 12)]
    if len(recent_w) < 4:
        recent_w = valid_wind

    u_map, w_age, w_ess, u_std = _interp_var(recent_w, "wind_to_u_ms", decay_tau=4.0, default_val=0.0)
    v_map, _, _, v_std = _interp_var(recent_w, "wind_to_v_ms", decay_tau=4.0, default_val=0.0)
    ws_map = np.hypot(u_map, v_map).astype(np.float32)
    wto_deg_map = (np.degrees(np.arctan2(u_map, v_map)) % 360.0).astype(np.float32)
    wx_conflict_std = np.hypot(u_std, v_std).astype(np.float32)

    recent_t = valid_temp[valid_temp["event_step"] >= max(0, cutoff_step - 12)]
    if len(recent_t) < 4:
        recent_t = valid_temp
    temp_map, _, _, _ = _interp_var(recent_t, "temp_c_clean", decay_tau=6.0, default_val=25.0)

    recent_rh = valid_rh[valid_rh["event_step"] >= max(0, cutoff_step - 12)]
    if len(recent_rh) < 4:
        recent_rh = valid_rh
    rh_map, _, _, _ = _interp_var(recent_rh, "humidity_pct_clean", decay_tau=6.0, default_val=45.0)

    # Freshness weighted per-cell minimum age among recent wind packets
    if len(recent_w) > 0:
        w_fresh = np.full((GRID_ROWS, GRID_COLS), float(cutoff_step - int(recent_w["event_step"].max())), dtype=np.float32)
        recent_6 = valid_wind[valid_wind["event_step"] >= max(0, cutoff_step - 6)]
        n_st_recent = int(recent_6["station_id"].nunique())
        wx_dist_nearest = np.min(
            np.hypot(
                grid_x[None] - recent_w["x_m"].to_numpy()[:, None, None],
                grid_y[None] - recent_w["y_m"].to_numpy()[:, None, None],
            ),
            axis=0,
        ).astype(np.float32)
    else:
        w_fresh = np.full((GRID_ROWS, GRID_COLS), float(cutoff_step + 1), dtype=np.float32)
        n_st_recent = 0
        wx_dist_nearest = np.full((GRID_ROWS, GRID_COLS), 6400.0, dtype=np.float32)

    wx_unc = np.clip(
        0.3 * (w_fresh / 6.0) + 0.35 * (wx_dist_nearest / 2500.0) + 0.35 * (wx_conflict_std / 8.0),
        0.0,
        3.0,
    ).astype(np.float32)

    # Reconstruct per-step domain wind vector timeline (cutoff_step+1, 2) strictly from wx_avail!
    timeline = np.zeros((cutoff_step + 1, 2), dtype=np.float32)
    observed_steps = np.zeros(cutoff_step + 1, dtype=bool)
    if len(valid_wind) > 0:
        grp = valid_wind.groupby("event_step")[["wind_to_u_ms", "wind_to_v_ms"]].median()
        for s, row in grp.iterrows():
            si = int(s)
            if 0 <= si <= cutoff_step:
                timeline[si, 0] = float(row["wind_to_u_ms"])
                timeline[si, 1] = float(row["wind_to_v_ms"])
                observed_steps[si] = True
    if observed_steps.any():
        obs_idx = np.where(observed_steps)[0]
        all_idx = np.arange(cutoff_step + 1)
        timeline[:, 0] = np.interp(all_idx, obs_idx, timeline[obs_idx, 0]).astype(np.float32)
        timeline[:, 1] = np.interp(all_idx, obs_idx, timeline[obs_idx, 1]).astype(np.float32)

    # Wind shift diagnostic: early steps (0..min(17, cutoff)) vs recent 6 steps
    early_end = min(17, max(0, cutoff_step - 6))
    early_w = valid_wind[valid_wind["event_step"] <= early_end]
    rec_w6 = valid_wind[valid_wind["event_step"] >= max(0, cutoff_step - 6)]
    if len(early_w) > 0 and len(rec_w6) > 0:
        ang_early = float(np.degrees(np.arctan2(early_w["wind_to_u_ms"].median(), early_w["wind_to_v_ms"].median())) % 360.0)
        ang_rec = float(np.degrees(np.arctan2(rec_w6["wind_to_u_ms"].median(), rec_w6["wind_to_v_ms"].median())) % 360.0)
        shift_deg = ((ang_rec - ang_early + 180.0) % 360.0) - 180.0
    else:
        ang_early, ang_rec, shift_deg = 0.0, 0.0, 0.0

    # Use median-filtered latest 3 observed steps for forward persistence wind forecast
    if len(valid_wind) > 0:
        max_ev = int(valid_wind["event_step"].max())
        last_w = valid_wind[valid_wind["event_step"] >= max(0, max_ev - 3)]
        persist_u = float(last_w["wind_to_u_ms"].median())
        persist_v = float(last_w["wind_to_v_ms"].median())
        persist_spd = float(np.hypot(persist_u, persist_v))
        persist_to_deg = float(np.degrees(np.arctan2(persist_u, persist_v)) % 360.0)
    else:
        persist_u, persist_v, persist_spd, persist_to_deg = 0.0, 0.0, 0.0, 0.0

    wx_fields = {
        "wind_to_u_ms": u_map,
        "wind_to_v_ms": v_map,
        "wind_speed_ms": ws_map,
        "wind_to_deg": wto_deg_map,
        "temp_c": temp_map,
        "rh_pct": rh_map,
        "wx_freshness_steps": w_fresh,
        "wx_ess_stations": w_ess,
        "wx_conflict_std": wx_conflict_std,
        "wx_uncertainty": wx_unc,
        "wx_dist_nearest_m": wx_dist_nearest,
    }
    wx_audit = {
        "valid_wind_packets_avail": int(len(valid_wind)),
        "recent_6step_unique_stations": n_st_recent,
        "max_valid_wind_event_step": int(valid_wind["event_step"].max()) if len(valid_wind) else None,
        "domain_persist_wind_to_u_ms": round(persist_u, 3),
        "domain_persist_wind_to_v_ms": round(persist_v, 3),
        "domain_persist_wind_speed_ms": round(persist_spd, 3),
        "domain_persist_wind_to_deg": round(persist_to_deg, 2),
        "domain_persist_wind_from_deg": round((persist_to_deg + 180.0) % 360.0, 2),
        "early_wind_to_deg": round(ang_early, 2),
        "recent_wind_to_deg": round(ang_rec, 2),
        "wind_shift_deg": round(shift_deg, 2),
        "wx_mean_uncertainty": round(float(wx_unc.mean()), 4),
    }
    return wx_fields, timeline, wx_audit


def build_asof_checkpoint_features(
    scenario_id: str,
    cutoff_step: int,
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    ignition_rc: tuple[int, int] = (31, 31),
    prev_cutoff: int | None = None,
    burnable_prob_map: np.ndarray | None = None,
    hazard_prior_maps: dict[str, np.ndarray] | None = None,
) -> AsOfCheckpoint:
    """Build strictly leakage-free as-of features for (scenario_id, cutoff_step)."""
    # ---- STRICT TEMPORAL FILTERING (SINGLE SOURCE OF TRUTH) ----
    th_scen = thermal_df[thermal_df["scenario_id"] == scenario_id]
    wx_scen = weather_df[weather_df["scenario_id"] == scenario_id]

    th_impossible = int(((th_scen["available_step"] <= cutoff_step) & (th_scen["event_step"] > cutoff_step)).sum())
    wx_impossible = int(((wx_scen["available_step"] <= cutoff_step) & (wx_scen["event_step"] > cutoff_step)).sum())
    th_future_excluded = int((th_scen["available_step"] > cutoff_step).sum())
    wx_future_excluded = int((wx_scen["available_step"] > cutoff_step).sum())

    th_avail = th_scen[(th_scen["available_step"] <= cutoff_step) & (th_scen["event_step"] <= cutoff_step)].copy()
    wx_avail = wx_scen[(wx_scen["available_step"] <= cutoff_step) & (wx_scen["event_step"] <= cutoff_step)].copy()

    # ---- DELAYED-OBSERVATION BELIEF HISTORY ----
    belief_history, belief_weight = _reconstruct_belief_history(th_avail, cutoff_step)

    delayed_summary: dict[str, Any] = {
        "prev_cutoff": prev_cutoff,
        "new_packets_total": 0,
        "new_delayed_for_past_cutoff": 0,
        "past_cells_updated": 0,
        "past_belief_l1_mean": 0.0,
        "past_belief_max_abs_delta": 0.0,
    }
    if prev_cutoff is not None and prev_cutoff < cutoff_step:
        th_prev = th_avail[th_avail["available_step"] <= prev_cutoff]
        new_pkts = th_avail[th_avail["available_step"] > prev_cutoff]
        late_for_past = new_pkts[new_pkts["event_step"] <= prev_cutoff]
        delayed_summary["new_packets_total"] = int(len(new_pkts))
        delayed_summary["new_delayed_for_past_cutoff"] = int(len(late_for_past))
        delayed_summary["new_delayed_valid_for_past"] = int(late_for_past["is_valid_value"].sum())
        if len(late_for_past) > 0:
            prev_belief, _ = _reconstruct_belief_history(th_prev, prev_cutoff)
            curr_past = belief_history[: prev_cutoff + 1]
            newly_filled = np.isnan(prev_belief) & ~np.isnan(curr_past)
            both_obs = ~np.isnan(prev_belief) & ~np.isnan(curr_past)
            delta = np.zeros_like(prev_belief)
            delta[both_obs] = np.abs(curr_past[both_obs] - prev_belief[both_obs])
            delta[newly_filled] = np.abs(curr_past[newly_filled])
            changed = (delta > 1e-6) | newly_filled
            delayed_summary["past_cells_updated"] = int(changed.sum())
            delayed_summary["past_newly_filled_cell_steps"] = int(newly_filled.sum())
            delayed_summary["past_existing_cell_steps_revised"] = int((both_obs & (delta > 1e-6)).sum())
            if both_obs.any():
                delayed_summary["past_belief_l1_mean"] = round(float(delta[both_obs].mean()), 5)
            delayed_summary["past_belief_max_abs_delta"] = round(float(delta.max()), 5)

    # ---- WEATHER INTERPOLATION ----
    wx_fields, wind_timeline, wx_audit = _interpolate_weather_asof(wx_avail, cutoff_step)

    # ---- PER-SOURCE & CROSS-SOURCE THERMAL MAPS (AS-OF CUTOFF) ----
    N_CELLS = GRID_ROWS * GRID_COLS
    th_valid = th_avail[th_avail["is_valid_value"] & th_avail["thermal_valid"].notna()].copy()

    # Recent window (last 6 steps = 60 min) and full history up to cutoff
    src_stats: dict[str, dict[str, Any]] = {}
    per_source_latest = np.full((len(SOURCES), N_CELLS), np.nan, dtype=np.float32)
    per_source_age = np.full((len(SOURCES), N_CELLS), float(cutoff_step + 1), dtype=np.float32)
    per_source_delay = np.full((len(SOURCES), N_CELLS), np.nan, dtype=np.float32)
    per_source_q = np.zeros((len(SOURCES), N_CELLS), dtype=np.float32)
    per_source_recent = np.full((len(SOURCES), N_CELLS), np.nan, dtype=np.float32)

    for si, src in enumerate(SOURCES):
        gs_all = th_avail[th_avail["source_id"] == src]
        gs_val = th_valid[th_valid["source_id"] == src]
        gs_rec = gs_val[gs_val["event_step"] >= max(0, cutoff_step - 6)]
        src_stats[src] = {
            "avail_packets": int(len(gs_all)),
            "valid_packets": int(len(gs_val)),
            "valid_fraction": round(float(len(gs_val) / len(gs_all)), 4) if len(gs_all) else 0.0,
            "anomaly_packets": int(gs_all["is_any_anomaly"].sum()) if len(gs_all) else 0,
            "low_quality_packets": int(gs_all["is_low_quality"].sum()) if len(gs_all) else 0,
            "mean_delay_steps": round(float(gs_all["delay_steps"].mean()), 3) if len(gs_all) else 0.0,
            "mean_quality_hint": round(float(gs_all["quality_hint"].mean()), 3) if len(gs_all) else 0.0,
            "recent_6step_valid_cells": int(gs_rec["cell_idx"].nunique()) if len(gs_rec) else 0,
            "prior_reliability_weight": SOURCE_PRIOR_RELIABILITY[src],
        }
        if len(gs_val) > 0:
            # Sort so newest event_step wins; tie-break by quality_hint (never lets older late packet overwrite newer!)
            gs_sorted = gs_val.sort_values(["event_step", "quality_hint"], ascending=[True, True])
            gs_last = gs_sorted.drop_duplicates(subset=["cell_idx"], keep="last")
            cidx = gs_last["cell_idx"].to_numpy(dtype=np.int64)
            per_source_latest[si, cidx] = gs_last["thermal_valid"].to_numpy(dtype=np.float32)
            per_source_age[si, cidx] = (cutoff_step - gs_last["event_step"].to_numpy(dtype=np.float32))
            per_source_delay[si, cidx] = gs_last["delay_steps"].to_numpy(dtype=np.float32)
            per_source_q[si, cidx] = gs_last["quality_hint"].fillna(0.5).to_numpy(dtype=np.float32)
        if len(gs_rec) > 0:
            gr_last = gs_rec.sort_values(["event_step", "quality_hint"]).drop_duplicates(subset=["cell_idx"], keep="last")
            cidx_r = gr_last["cell_idx"].to_numpy(dtype=np.int64)
            per_source_recent[si, cidx_r] = gr_last["thermal_valid"].to_numpy(dtype=np.float32)

    # Cross-source statistics on the recent 6-step window (and fallback all-history latest)
    with np.errstate(all="ignore"):
        rec_count = np.sum(np.isfinite(per_source_recent), axis=0).astype(np.float32)
        rec_any = rec_count > 0
        rec_median = np.full(N_CELLS, np.nan, dtype=np.float32)
        rec_std = np.zeros(N_CELLS, dtype=np.float32)
        rec_range = np.zeros(N_CELLS, dtype=np.float32)
        if rec_any.any():
            sub_r = per_source_recent[:, rec_any]
            rec_median[rec_any] = np.nanmedian(sub_r, axis=0).astype(np.float32)
            rec_std[rec_any] = np.nanstd(sub_r, axis=0).astype(np.float32)
            rec_range[rec_any] = (np.nanmax(sub_r, axis=0) - np.nanmin(sub_r, axis=0)).astype(np.float32)

        all_count = np.sum(np.isfinite(per_source_latest), axis=0).astype(np.float32)
        all_any = all_count > 0
        min_age = np.min(per_source_age, axis=0).astype(np.float32)
        max_delay = np.zeros(N_CELLS, dtype=np.float32)
        if all_any.any():
            max_delay[all_any] = np.nanmax(per_source_delay[:, all_any], axis=0).astype(np.float32)
        max_q = np.max(per_source_q, axis=0).astype(np.float32)

    rec_std = np.where(rec_count >= 2, rec_std, 0.0)
    rec_range = np.where(rec_count >= 2, rec_range, 0.0)
    max_delay = np.where(np.isfinite(max_delay), max_delay, 0.0)
    conflict_flag = ((rec_count >= 2) & ((rec_std > 0.18) | (rec_range > 0.35))).astype(np.float32)

    # Temporal summary from reconstructed belief_history (NO NaN -> 0 confusion!)
    # Window 0: [cutoff-2..cutoff], Window 1: [cutoff-5..cutoff-3], Window 2: [cutoff-11..cutoff-6], Early: [0..cutoff-12]
    def _win_agg(start_s: int, end_s: int, fn: str) -> np.ndarray:
        s0 = max(0, start_s)
        s1 = min(cutoff_step + 1, end_s)
        if s1 <= s0:
            return np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float32)
        sl = belief_history[s0:s1]
        has_any = np.any(np.isfinite(sl), axis=0)
        out = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float32)
        if has_any.any():
            sub = sl[:, has_any]
            if fn == "mean":
                out[has_any] = np.nanmean(sub, axis=0)
            elif fn == "max":
                out[has_any] = np.nanmax(sub, axis=0)
            elif fn == "last":
                # newest finite value in window
                idx_rev = np.argmax(np.isfinite(sub[::-1]), axis=0)
                rows = sub.shape[0] - 1 - idx_rev
                out[has_any] = sub[rows, np.arange(sub.shape[1])]
        return out

    th_last_3 = _win_agg(cutoff_step - 2, cutoff_step + 1, "last")
    th_mean_6 = _win_agg(cutoff_step - 5, cutoff_step + 1, "mean")
    th_max_6 = _win_agg(cutoff_step - 5, cutoff_step + 1, "max")
    th_mean_prev6 = _win_agg(cutoff_step - 11, cutoff_step - 5, "mean")
    th_max_all = _win_agg(0, cutoff_step + 1, "max")
    th_last_all = _win_agg(0, cutoff_step + 1, "last")

    # Step index of latest valid observation & max-thermal event step
    obs_mask_3d = np.isfinite(belief_history)
    any_obs_ever = np.any(obs_mask_3d, axis=0)
    steps_arr = np.arange(cutoff_step + 1, dtype=np.float32)[:, None, None]
    last_obs_step = np.where(any_obs_ever, np.max(np.where(obs_mask_3d, steps_arr, -1.0), axis=0), -1.0)
    obs_age_2d = np.where(any_obs_ever, float(cutoff_step) - last_obs_step, float(cutoff_step + 1)).astype(np.float32)

    # First & last step where belief > 0.55 (strong active-burn signal)
    hot_3d = obs_mask_3d & (belief_history >= 0.55)
    any_hot = np.any(hot_3d, axis=0)
    last_hot_step = np.where(any_hot, np.max(np.where(hot_3d, steps_arr, -1.0), axis=0), -1.0)
    age_since_hot = np.where(any_hot, float(cutoff_step) - last_hot_step, float(cutoff_step + 1)).astype(np.float32)

    # Total packets & anomaly packets per cell (as-of cutoff)
    total_pkt_cell = np.bincount(th_avail["cell_idx"].to_numpy(dtype=np.int64), minlength=N_CELLS).astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    anom_pkt_cell = np.bincount(
        th_avail.loc[th_avail["is_any_anomaly"], "cell_idx"].to_numpy(dtype=np.int64),
        minlength=N_CELLS,
    ).astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    valid_pkt_cell = np.bincount(th_valid["cell_idx"].to_numpy(dtype=np.int64), minlength=N_CELLS).astype(np.float32).reshape(GRID_ROWS, GRID_COLS)

    obs_recent_mask = np.isfinite(th_mean_6)
    blackout_mask = (~obs_recent_mask).astype(np.float32)
    rec_count_2d = rec_count.reshape(GRID_ROWS, GRID_COLS)
    all_count_2d = all_count.reshape(GRID_ROWS, GRID_COLS)
    rec_std_2d = rec_std.reshape(GRID_ROWS, GRID_COLS)
    rec_range_2d = rec_range.reshape(GRID_ROWS, GRID_COLS)
    conflict_2d = conflict_flag.reshape(GRID_ROWS, GRID_COLS)
    max_q_2d = max_q.reshape(GRID_ROWS, GRID_COLS)
    max_delay_2d = max_delay.reshape(GRID_ROWS, GRID_COLS)

    # Per-cell evidence reliability score [0, 1] (0 = completely blind/blackout, 1 = fresh multi-source agreement)
    recency_term = np.exp(-obs_age_2d / 5.0)
    coverage_term = np.clip(rec_count_2d / 2.5, 0.0, 1.0)
    quality_term = np.where(any_obs_ever, np.clip(max_q_2d, 0.1, 1.0), 0.0)
    conflict_pen = 1.0 - 0.5 * np.clip(rec_std_2d / 0.35, 0.0, 1.0)
    reliability_2d = np.clip(
        recency_term * (0.45 * quality_term + 0.35 * coverage_term + 0.20) * conflict_pen,
        0.0,
        1.0,
    ).astype(np.float32)

    # Valid-only spatial smoothing (NEVER treats unobserved as 0!)
    w_recent = np.where(obs_recent_mask, np.clip(reliability_2d, 0.05, 1.0), 0.0)
    w_hist = np.where(np.isfinite(th_max_all), 1.0, 0.0)
    w_last = np.where(any_obs_ever, np.exp(-obs_age_2d / 8.0) * np.clip(max_q_2d, 0.1, 1.0), 0.0)

    th_rec_s3 = _valid_mean_conv(th_mean_6, w_recent, 3)
    th_rec_s5 = _valid_mean_conv(th_mean_6, w_recent, 5)
    th_rec_s7 = _valid_mean_conv(th_mean_6, w_recent, 7)
    th_maxall_s3 = _valid_mean_conv(th_max_all, w_hist, 3)
    th_maxall_s5 = _valid_mean_conv(th_max_all, w_hist, 5)
    th_last_s3 = _valid_mean_conv(th_last_all, w_last, 3)
    th_last_s5 = _valid_mean_conv(th_last_all, w_last, 5)
    th_rec_max3 = _valid_max_dilate(th_mean_6, obs_recent_mask, 1)
    th_hot_recent_frac3 = _valid_mean_conv(
        np.where(obs_recent_mask, (th_max_6 >= 0.50).astype(np.float32), np.nan),
        np.where(obs_recent_mask, 1.0, 0.0),
        3,
    )
    th_hot_all_frac3 = _valid_mean_conv(
        np.where(np.isfinite(th_max_all), (th_max_all >= 0.55).astype(np.float32), np.nan),
        w_hist,
        3,
    )

    # ---- STATIC TERRAIN & IGNITION GEOMETRY (NO TRUTH LABELS!) ----
    elev = terrain_df["elevation_m"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)
    slope_deg = terrain_df["slope_deg"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)
    fuel_d_raw = terrain_df["fuel_density_clean"].to_numpy(dtype=np.float32)
    fuel_d_miss = terrain_df["fuel_density_is_missing"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)
    fuel_d = np.where(np.isfinite(fuel_d_raw), fuel_d_raw, float(np.nanmedian(fuel_d_raw))).reshape(GRID_ROWS, GRID_COLS)
    fuel_m_raw = terrain_df["fuel_moisture_clean"].to_numpy(dtype=np.float32)
    fuel_m_miss = terrain_df["fuel_moisture_is_missing"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)
    fuel_m = np.where(np.isfinite(fuel_m_raw), fuel_m_raw, float(np.nanmedian(fuel_m_raw))).reshape(GRID_ROWS, GRID_COLS)
    lc = terrain_df["land_cover"].to_numpy()
    lc_forest = (lc == "forest").astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    lc_grass = (lc == "grass").astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    lc_shrub = (lc == "shrub").astype(np.float32).reshape(GRID_ROWS, GRID_COLS)
    lc_rock = (lc == "rock").astype(np.float32).reshape(GRID_ROWS, GRID_COLS)

    if burnable_prob_map is None:
        burn_p = (1.0 - lc_rock).astype(np.float32)
    else:
        burn_p = burnable_prob_map.astype(np.float32)

    # Geometry from known initial ignition cell C2015
    yy, xx = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]
    dy_n = (yy - ignition_rc[0]).astype(np.float32) * CELL_M
    dx_e = (xx - ignition_rc[1]).astype(np.float32) * CELL_M
    dist_ign_m = np.hypot(dx_e, dy_n).astype(np.float32)
    inv_d = 1.0 / np.maximum(dist_ign_m, 1.0)
    dir_e = dx_e * inv_d
    dir_n = dy_n * inv_d
    # Alignment with current interpolated wind_to vector and mean historical wind
    w_mag = np.maximum(wx_fields["wind_speed_ms"], 1e-6)
    align_curr_wind = (dir_e * (wx_fields["wind_to_u_ms"] / w_mag) + dir_n * (wx_fields["wind_to_v_ms"] / w_mag)).astype(np.float32)
    mean_u = float(wind_timeline[:, 0].mean())
    mean_v = float(wind_timeline[:, 1].mean())
    mean_spd = max(float(np.hypot(mean_u, mean_v)), 1e-6)
    align_hist_wind = (dir_e * (mean_u / mean_spd) + dir_n * (mean_v / mean_spd)).astype(np.float32)

    # Helper to safely replace NaN inside numeric ML tensor while keeping explicit missingness channels!
    def _fill(arr: np.ndarray, val: float = -1.0) -> np.ndarray:
        return np.where(np.isfinite(arr), arr, val).astype(np.float32)

    feats: list[tuple[str, np.ndarray]] = [
        ("cutoff_step_norm", np.full((GRID_ROWS, GRID_COLS), cutoff_step / 72.0, dtype=np.float32)),
        # Thermal evidence (direct + explicit validity/age/missingness)
        ("th_last_3_val", _fill(th_last_3, 0.0)),
        ("th_last_3_obs", np.isfinite(th_last_3).astype(np.float32)),
        ("th_mean_6_val", _fill(th_mean_6, 0.0)),
        ("th_mean_6_obs", obs_recent_mask.astype(np.float32)),
        ("th_max_6_val", _fill(th_max_6, 0.0)),
        ("th_mean_prev6_val", _fill(th_mean_prev6, 0.0)),
        ("th_mean_prev6_obs", np.isfinite(th_mean_prev6).astype(np.float32)),
        ("th_max_all_val", _fill(th_max_all, 0.0)),
        ("th_max_all_obs", np.isfinite(th_max_all).astype(np.float32)),
        ("th_last_all_val", _fill(th_last_all, 0.0)),
        ("th_last_all_obs", any_obs_ever.astype(np.float32)),
        ("obs_age_steps", obs_age_2d),
        ("age_since_hot_55", age_since_hot),
        ("blackout_mask", blackout_mask),
        ("rec_src_count", rec_count_2d),
        ("all_src_count", all_count_2d),
        ("rec_src_std", rec_std_2d),
        ("rec_src_range", rec_range_2d),
        ("conflict_flag", conflict_2d),
        ("max_quality_hint", max_q_2d),
        ("max_delay_steps", max_delay_2d),
        ("reliability_score", reliability_2d),
        ("valid_pkt_cell", valid_pkt_cell),
        ("anom_pkt_cell", anom_pkt_cell),
        # Valid-only spatial context
        ("th_rec_s3", _fill(th_rec_s3, 0.0)),
        ("th_rec_s3_obs", np.isfinite(th_rec_s3).astype(np.float32)),
        ("th_rec_s5", _fill(th_rec_s5, 0.0)),
        ("th_rec_s7", _fill(th_rec_s7, 0.0)),
        ("th_maxall_s3", _fill(th_maxall_s3, 0.0)),
        ("th_maxall_s5", _fill(th_maxall_s5, 0.0)),
        ("th_last_s3", _fill(th_last_s3, 0.0)),
        ("th_last_s5", _fill(th_last_s5, 0.0)),
        ("th_rec_max3", _fill(th_rec_max3, 0.0)),
        ("th_hot_recent_frac3", _fill(th_hot_recent_frac3, 0.0)),
        ("th_hot_all_frac3", _fill(th_hot_all_frac3, 0.0)),
        # Per-source recent readings (missingness encoded via rec_src_count/latest)
        ("src_drone_a_rec", _fill(per_source_recent[0].reshape(GRID_ROWS, GRID_COLS), 0.0)),
        ("src_drone_b_rec", _fill(per_source_recent[1].reshape(GRID_ROWS, GRID_COLS), 0.0)),
        ("src_sat_a_rec", _fill(per_source_recent[2].reshape(GRID_ROWS, GRID_COLS), 0.0)),
        ("src_ground_a_rec", _fill(per_source_recent[3].reshape(GRID_ROWS, GRID_COLS), 0.0)),
        # Weather (interpolated as-of cutoff + freshness/uncertainty)
        ("wind_to_u_ms", wx_fields["wind_to_u_ms"]),
        ("wind_to_v_ms", wx_fields["wind_to_v_ms"]),
        ("wind_speed_ms", wx_fields["wind_speed_ms"]),
        ("temp_c", wx_fields["temp_c"]),
        ("rh_pct", wx_fields["rh_pct"]),
        ("wx_freshness_steps", wx_fields["wx_freshness_steps"]),
        ("wx_uncertainty", wx_fields["wx_uncertainty"]),
        ("wx_conflict_std", wx_fields["wx_conflict_std"]),
        # Terrain & static ignition geometry
        ("elevation_m", elev),
        ("slope_deg", slope_deg),
        ("fuel_density", fuel_d),
        ("fuel_density_missing", fuel_d_miss),
        ("fuel_moisture", fuel_m),
        ("fuel_moisture_missing", fuel_m_miss),
        ("lc_forest", lc_forest),
        ("lc_grass", lc_grass),
        ("lc_shrub", lc_shrub),
        ("lc_rock", lc_rock),
        ("burnable_prob", burn_p),
        ("dist_ign_m", dist_ign_m),
        ("align_curr_wind", align_curr_wind),
        ("align_hist_wind", align_hist_wind),
    ]

    if hazard_prior_maps is not None:
        for k in sorted(hazard_prior_maps.keys()):
            feats.append((k, hazard_prior_maps[k].astype(np.float32)))

    feature_names = [n for n, _ in feats]
    tensor = np.stack([a for _, a in feats], axis=0).astype(np.float32)

    sensor_maps = {
        "reliability": reliability_2d,
        "conflict": conflict_2d,
        "conflict_std": rec_std_2d,
        "conflict_range": rec_range_2d,
        "observation_age_steps": obs_age_2d,
        "blackout_mask": blackout_mask,
        "recent_source_count": rec_count_2d,
        "all_source_count": all_count_2d,
        "max_delay_steps": max_delay_2d,
        "total_packets": total_pkt_cell,
        "valid_packets": valid_pkt_cell,
        "anomaly_packets": anom_pkt_cell,
        "th_mean_6": np.where(np.isfinite(th_mean_6), th_mean_6, np.nan).astype(np.float32),
        "th_max_all": np.where(np.isfinite(th_max_all), th_max_all, np.nan).astype(np.float32),
    }

    audit = {
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "cutoff_minute": int(cutoff_step * DT_MIN),
        "thermal_packets_avail": int(len(th_avail)),
        "thermal_packets_valid_avail": int(len(th_valid)),
        "thermal_packets_future_excluded": th_future_excluded,
        "thermal_impossible_chronology_excluded": th_impossible,
        "weather_packets_avail": int(len(wx_avail)),
        "weather_packets_future_excluded": wx_future_excluded,
        "weather_impossible_chronology_excluded": wx_impossible,
        "fraction_cells_observed_recent_6": round(float(obs_recent_mask.mean()), 4),
        "fraction_cells_blackout_recent_6": round(float(blackout_mask.mean()), 4),
        "fraction_cells_observed_ever": round(float(any_obs_ever.mean()), 4),
        "fraction_cells_conflict_recent_6": round(float(conflict_2d.mean()), 4),
        "mean_reliability": round(float(reliability_2d.mean()), 4),
        "mean_obs_age_steps": round(float(obs_age_2d.mean()), 3),
        "delayed_update_summary": delayed_summary,
        "weather_audit": wx_audit,
        "source_stats": src_stats,
    }

    return AsOfCheckpoint(
        scenario_id=scenario_id,
        cutoff_step=int(cutoff_step),
        feature_names=feature_names,
        features=tensor,
        belief_history=belief_history,
        belief_weight=belief_weight,
        wind_timeline=wind_timeline,
        wx_fields=wx_fields,
        sensor_maps=sensor_maps,
        source_stats=src_stats,
        audit=audit,
    )
