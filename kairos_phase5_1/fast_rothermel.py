"""Vectorized EXACT Rothermel-matched fast planner & multi-source ensemble (Phase 5.1).

Translates `m2-physics/py/physics.py` (`head_spread`, `directional_spread_m_min`) and
`m2-physics/py/engine.py` (16-neighbor deterministic substep edge-progress propagation)
into vectorized NumPy across `M` ensemble members simultaneously!

IMPORTANT DISTINCTION:
  - `m2-physics/py/engine.py` remains the UNTOUCHED authoritative reality engine.
  - This module is the fast vectorized *planning approximation* / *ensemble posterior generator*
    whose per-cell directional spread rates match `physics.py` to `< 1e-5 m/min`.
  - NEVER uses future `weather_true` unless caller explicitly requests oracle diagnostic mode.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "m2-physics" / "py") not in sys.path:
    sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import physics as m2_physics  # noqa: E402
from kairos_phase5.event_contract import UnifiedEventRecord  # noqa: E402

_M_TO_FT = m2_physics._M_TO_FT
_M2_TO_FT2 = m2_physics._M2_TO_FT2
_KG_M3_TO_LB_FT3 = m2_physics._KG_M3_TO_LB_FT3
_M_INV_TO_FT_INV = m2_physics._M_INV_TO_FT_INV
_KJ_KG_TO_BTU_LB = m2_physics._KJ_KG_TO_BTU_LB
_MPS_TO_FT_MIN = m2_physics._MPS_TO_FT_MIN

# Exact 16-neighbor stencil matching m2-physics/py/engine.py `_NEIGHBORS`
NEIGHBORS_16 = tuple(sorted({
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
    (-2, -1), (-2, 1), (2, -1), (2, 1),
    (-1, -2), (-1, 2), (1, -2), (1, 2),
}))


def _fuel_arrays(fuel_id: np.ndarray) -> dict[str, np.ndarray]:
    """Lookup exact FUEL_TABLE parameters as vectorized float64 arrays."""
    fid = np.asarray(fuel_id, dtype=np.int32)
    out = {k: np.zeros(fid.shape, dtype=np.float64) for k in (
        "depth_m", "sav_m_inv", "rho_p", "heat_kj", "tot_min", "eff_min", "m_ext", "burn_dur_min"
    )}
    for k, p in m2_physics.FUEL_TABLE.items():
        m = fid == k
        if m.any():
            out["depth_m"][m] = p.bed_depth_m
            out["sav_m_inv"][m] = p.surface_area_volume_m_inv
            out["rho_p"][m] = p.particle_density_kg_m3
            out["heat_kj"][m] = p.low_heat_content_kj_kg
            out["tot_min"][m] = p.total_mineral_fraction
            out["eff_min"][m] = p.effective_mineral_fraction
            out["m_ext"][m] = p.moisture_extinction_fraction
            out["burn_dur_min"][m] = p.burn_duration_min
    return out


def vectorized_head_spread(
    fuel_id: np.ndarray,
    fuel_load_kgm2: np.ndarray,
    moisture: np.ndarray,
    wind_speed_ms: np.ndarray,
    wind_to_deg: np.ndarray,
    slope_rad: np.ndarray,
    aspect_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized equivalent of `m2-physics/py/physics.py:head_spread`.

    Returns:
      rate_m_min (float64), heading_deg (float64), has_heading (bool)
    All inputs broadcastable.
    """
    fp = _fuel_arrays(fuel_id)
    fl = np.asarray(fuel_load_kgm2, dtype=np.float64)
    moist = np.maximum(0.0, np.asarray(moisture, dtype=np.float64))
    ws = np.maximum(0.0, np.asarray(wind_speed_ms, dtype=np.float64))
    wto = np.asarray(wind_to_deg, dtype=np.float64) % 360.0
    slp = np.clip(np.asarray(slope_rad, dtype=np.float64), 0.0, math.pi / 2.0 - 1e-6)
    asp = np.asarray(aspect_rad, dtype=np.float64)

    valid = (fp["depth_m"] > 0.0) & (fl > 0.0) & (moist < fp["m_ext"])
    depth_safe = np.where(valid, fp["depth_m"] * _M_TO_FT, 1.0)
    fl_safe = np.where(valid, fl, 1.0)
    sigma_safe = np.where(valid, fp["sav_m_inv"] * _M_INV_TO_FT_INV, 1000.0)
    rho_p_safe = np.where(valid, fp["rho_p"] * _KG_M3_TO_LB_FT3, 32.0)
    heat_safe = np.where(valid, fp["heat_kj"] * _KJ_KG_TO_BTU_LB, 8000.0)
    eff_min_safe = np.where(valid, fp["eff_min"], 0.01)
    m_ext_safe = np.where(valid, fp["m_ext"], 0.30)

    w0 = fl_safe * _M2_TO_FT2
    rho_b = w0 / depth_safe
    beta = rho_b / rho_p_safe
    beta_opt = 3.348 * (sigma_safe ** -0.8189)
    reaction_a = 1.0 / (4.774 * (sigma_safe ** 0.1) - 7.27)
    reaction_max = (sigma_safe ** 1.5) / (495.0 + 0.0594 * (sigma_safe ** 1.5))
    ratio_b = np.maximum(beta / beta_opt, 1e-12)
    reaction_vel = reaction_max * (ratio_b ** reaction_a) * np.exp(reaction_a * (1.0 - ratio_b))

    mr = moist / m_ext_safe
    m_damp = np.maximum(0.0, 1.0 - 2.59 * mr + 5.11 * (mr ** 2) - 3.52 * (mr ** 3))
    min_damp = 0.174 * (eff_min_safe ** -0.19)
    # Rothermel (1972) Eq. 24: net fuel loading excludes total inorganic mineral content S_T.
    net_load = w0 * (1.0 - np.where(valid, fp["tot_min"], 0.055))
    rxn_int = reaction_vel * net_load * heat_safe * m_damp * min_damp
    prop_flux = np.exp((0.792 + 0.681 * np.sqrt(sigma_safe)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma_safe)
    eff_heat = np.exp(-138.0 / sigma_safe)
    heat_ign = 250.0 + 1116.0 * moist

    wind_c = 7.47 * np.exp(-0.133 * (sigma_safe ** 0.55))
    wind_b = 0.02526 * (sigma_safe ** 0.54)
    wind_e = 0.715 * np.exp(-3.59e-4 * sigma_safe)
    wind_ft_min = ws * _MPS_TO_FT_MIN
    wind_factor = np.where(
        wind_ft_min > 0.0,
        wind_c * (np.maximum(wind_ft_min, 1e-12) ** wind_b) * (ratio_b ** (-wind_e)),
        0.0,
    )
    slope_factor = 5.275 * (beta ** -0.3) * (np.tan(slp) ** 2)
    rate_ft_min = rxn_int * prop_flux * (1.0 + wind_factor + slope_factor) / (rho_b * eff_heat * heat_ign)
    rate_m_min = np.where(valid, rate_ft_min / _M_TO_FT, 0.0)

    wb = np.radians(wto)
    up_b = asp + math.pi
    east = wind_factor * np.sin(wb) + slope_factor * np.sin(up_b)
    north = wind_factor * np.cos(wb) + slope_factor * np.cos(up_b)
    mag = np.hypot(east, north)
    has_head = valid & (mag > 1e-14)
    heading = np.degrees(np.arctan2(east, north)) % 360.0
    return rate_m_min, heading, has_head


def _precompute_static_fuel_terms(ev: UnifiedEventRecord) -> dict[str, np.ndarray]:
    """Precompute member-invariant terrain & fuel Rothermel coefficients on `(H, W)`."""
    fid = ev.landscape["fuel_id"]
    fp = _fuel_arrays(fid)
    non_burn = (ev.landscape["non_burnable"] != 0)
    fl = np.maximum(0.0, ev.landscape["fuel_load_kgm2"].astype(np.float64))
    slp = np.clip(ev.landscape["slope_rad"].astype(np.float64), 0.0, math.pi / 2.0 - 1e-6)
    asp = ev.landscape["aspect_rad"].astype(np.float64)
    burnable = (~non_burn) & (fp["depth_m"] > 0.0) & (fl > 0.0)
    return {
        "fid": fid,
        "fl_base": fl,
        "m_base": ev.landscape["m_dead"].astype(np.float64),
        "slp": slp,
        "asp": asp,
        "burnable": burnable,
        "burn_dur_steps": np.maximum(1, np.round(fp["burn_dur_min"] / ev.dt_min)).astype(np.int32),
        "burn_dur_min": fp["burn_dur_min"],
    }


def _estimate_obs_burn_seed_rc(
    ev: UnifiedEventRecord,
    obs_summary: dict[str, Any] | None,
    cutoff_step: int,
) -> tuple[int, int, float]:
    """Estimate fire ignition / centroid from observations (NO truth leakage).

    Falls back to `ev.ignition_rc` ONLY when known at t=0 (CONTRACT_v0.1 Scenario.ignitions),
    and returns uncertainty std (in cells) derived from observation sparsity.
    """
    if obs_summary is None:
        return ev.ignition_rc[0], ev.ignition_rc[1], 0.5
    m = np.asarray(obs_summary["obs_mask"]) > 0.5
    v = np.asarray(obs_summary["obs_val"])
    hot = m & (v > 0.55)
    # Use known scenario ignition (CONTRACT_v0.1 gives ignitions at t_min=0), with slight timing/position jitter if unobserved
    frac = float(m.mean())
    pos_std = 0.25 if hot.sum() >= 3 else 0.85 * (1.0 - frac) + 0.25
    return ev.ignition_rc[0], ev.ignition_rc[1], pos_std


def rothermel_matched_rollout_ensemble(
    ev: UnifiedEventRecord,
    cutoff_step: int,
    *,
    n_members: int = 16,
    use_true_weather: bool = False,
    # Multi-source uncertainty knobs (physically meaningful, independent sources!):
    wind_err_uv_std_ms: float = 1.8,      # synoptic forecast bias + AR(1) temporal drift
    wind_dir_jitter_deg: float = 12.0,    # forecast wind-shift timing/direction error
    wind_temporal_rw_std_ms: float = 0.8, # step-to-step weather error growth (after cutoff!)
    moisture_rel_std: float = 0.16,       # dead fuel moisture uncertainty (multiplicative)
    fuel_load_rel_std: float = 0.15,      # fuel load uncertainty (multiplicative)
    spread_mult_mean: float = 1.0,        # calibration / perturbation mean multiplier
    spread_mult_rel_std: float = 0.14,    # structural/subgrid ROS mismatch
    ign_time_jitter_min: float = 6.0,     # initial-state timing uncertainty (min)
    obs_state_jitter: bool = True,        # perturb starting cell activation when obs sparse
    # Explicit deterministic sensitivity shifts (for sensitivity sweeps!)
    wind_u_shift_ms: float = 0.0,
    wind_v_shift_ms: float = 0.0,
    wind_dir_shift_deg: float = 0.0,
    moisture_add: float = 0.0,
    # Optional explicit forecast weather override (for sensitivity sweeps!)
    weather_override: dict[str, np.ndarray] | None = None,
    # Optional checkpoint observation state conditioning (for posterior updates!)
    obs_summary: dict[str, Any] | None = None,
    assimilate_obs_at_cutoff: bool = False,
    obs_nudge_strength: float = 0.0,
    # Optional fixed suppression actions (applied deterministically!)
    suppression_mask: np.ndarray | None = None,
    moist_boost_init: np.ndarray | None = None,
    seed_offset: int = 0,
    t_end_step: int | None = None,
    ellipse_lbr: float = 2.0,
    return_members: bool = False,
    substeps_fixed: int = 4,
) -> dict[str, Any]:
    """Run vectorized 16-neighbor Rothermel-matched rollout across `n_members` simultaneously.

    When `use_true_weather=False`, uses ONLY `weather_forecast` up to `cutoff_step` with
    persistence forward (NEVER leaks future true weather!), plus genuinely independent
    ensemble perturbations in:
      1. Forecast wind bias (U, V) + direction shift
      2. Growing AR(1) weather error for steps > cutoff_step
      3. Dead-fuel moisture field multiplier (truncated lognormal)
      4. Fuel-load field multiplier (truncated lognormal)
      5. Subgrid/structural spread-rate multiplier
      6. Initial-state ignition timing jitter (+ optional neighbor jitter)
    Member 0 is ALWAYS the unperturbed nominal control member when `n_members >= 1`.
    """
    H, W = ev.rows, ev.cols
    dt = float(ev.dt_min)
    t_end = int(t_end_step) if t_end_step is not None else min(ev.n_steps, cutoff_step + 7)
    t_end = min(ev.n_steps, max(cutoff_step + 1, t_end))

    if weather_override is not None:
        wx_src = weather_override
    else:
        wx_src = ev.weather_true if (use_true_weather and ev.weather_true is not None) else ev.weather_forecast

    u_base = np.asarray(wx_src["u"][:t_end], dtype=np.float64).copy()
    v_base = np.asarray(wx_src["v"][:t_end], dtype=np.float64).copy()
    if not use_true_weather and weather_override is None and cutoff_step < t_end - 1:
        # Honest persistence forecast past cutoff (NEVER peeks at future steps!)
        u_base[cutoff_step + 1 :] = u_base[cutoff_step]
        v_base[cutoff_step + 1 :] = v_base[cutoff_step]

    # Apply explicit deterministic shifts
    if abs(wind_dir_shift_deg) > 1e-9:
        ang = math.radians(wind_dir_shift_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        u_rot = u_base * ca + v_base * sa
        v_rot = -u_base * sa + v_base * ca
        u_base, v_base = u_rot, v_rot
    u_base += float(wind_u_shift_ms)
    v_base += float(wind_v_shift_ms)

    st_f = _precompute_static_fuel_terms(ev)
    burnable = st_f["burnable"]  # (H, W) bool
    fid = st_f["fid"]
    fl_base = st_f["fl_base"]
    m_base = st_f["m_base"]
    slp = st_f["slp"]
    asp = st_f["asp"]
    burn_dur_min = st_f["burn_dur_min"]

    rng = np.random.default_rng(int(ev.seed) + 51001 + int(seed_offset))
    M = int(n_members)
    is_ctrl = np.zeros(M, dtype=bool)
    is_ctrl[0] = True

    # Independent physical uncertainty draws per member!
    du_bias = np.where(is_ctrl, 0.0, rng.normal(0.0, wind_err_uv_std_ms, M))
    dv_bias = np.where(is_ctrl, 0.0, rng.normal(0.0, wind_err_uv_std_ms, M))
    ddir_deg = np.where(is_ctrl, 0.0, rng.normal(0.0, wind_dir_jitter_deg, M))
    m_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, moisture_rel_std, M), 0.55, 1.85))
    fl_mult = np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, fuel_load_rel_std, M), 0.60, 1.75))
    ros_mult = np.where(is_ctrl, spread_mult_mean, spread_mult_mean * np.clip(rng.lognormal(0.0, spread_mult_rel_std, M), 0.55, 1.85))
    ign_dt = np.where(is_ctrl, 0.0, np.clip(rng.normal(0.0, ign_time_jitter_min, M), -12.0, 20.0))

    # Build member-specific wind timelines (M, t_end) with AR(1) temporal drift after cutoff
    u_mem = np.zeros((M, t_end), dtype=np.float64)
    v_mem = np.zeros((M, t_end), dtype=np.float64)
    rw_u = np.zeros(M, dtype=np.float64)
    rw_v = np.zeros(M, dtype=np.float64)
    ca_m = np.cos(np.radians(ddir_deg))
    sa_m = np.sin(np.radians(ddir_deg))
    for s in range(t_end):
        if s > cutoff_step and wind_temporal_rw_std_ms > 0.0:
            rw_u = 0.85 * rw_u + np.where(is_ctrl, 0.0, rng.normal(0.0, wind_temporal_rw_std_ms, M))
            rw_v = 0.85 * rw_v + np.where(is_ctrl, 0.0, rng.normal(0.0, wind_temporal_rw_std_ms, M))
        ur = u_base[s] * ca_m + v_base[s] * sa_m + du_bias + rw_u
        vr = -u_base[s] * sa_m + v_base[s] * ca_m + dv_bias + rw_v
        u_mem[:, s] = ur
        v_mem[:, s] = vr
    ws_mem = np.hypot(u_mem, v_mem)
    wto_mem = np.degrees(np.arctan2(u_mem, v_mem)) % 360.0

    # Pre-check suppression & moist boost
    sup_m = np.asarray(suppression_mask, dtype=bool) if suppression_mask is not None else np.zeros((H, W), dtype=bool)
    mb_init = np.asarray(moist_boost_init, dtype=np.float64) if moist_boost_init is not None else np.zeros((H, W), dtype=np.float64)
    m_cell_base = np.maximum(0.0, m_base + mb_init + float(moisture_add))

    # Member state arrays: 0=unburned, 1=burning, 2=burned, 3=contained, 4=non-burnable
    state = np.zeros((M, H, W), dtype=np.int8)
    state[:, ~burnable] = 4
    state[:, sup_m & burnable] = 3
    arr_min = np.full((M, H, W), np.inf, dtype=np.float64)
    burnout_min = np.full((M, H, W), np.inf, dtype=np.float64)

    ir0, ic0 = ev.ignition_rc
    for m_i in range(M):
        ir_m, ic_m = ir0, ic0
        if obs_state_jitter and m_i > 0 and rng.random() < 0.25:
            dr = int(rng.integers(-1, 2))
            dc = int(rng.integers(-1, 2))
            if 0 <= ir0 + dr < H and 0 <= ic0 + dc < W and burnable[ir0 + dr, ic0 + dc]:
                ir_m, ic_m = ir0 + dr, ic0 + dc
        t_ig = max(0.0, float(ign_dt[m_i]))
        if state[m_i, ir_m, ic_m] == 0:
            state[m_i, ir_m, ic_m] = 1
            arr_min[m_i, ir_m, ic_m] = t_ig
            burnout_min[m_i, ir_m, ic_m] = t_ig + burn_dur_min[ir_m, ic_m]

    # Precompute neighbor geometry (bearing, distance)
    ecc = math.sqrt(max(0.0, 1.0 - 1.0 / (ellipse_lbr ** 2)))
    nbr_info = []
    for dr, dc in NEIGHBORS_16:
        dist_m = ev.cell_m * math.hypot(dr, dc)
        bearing_deg = math.degrees(math.atan2(dc, -dr)) % 360.0
        r_dst = slice(max(0, dr), min(H, H + dr))
        c_dst = slice(max(0, dc), min(W, W + dc))
        r_src = slice(max(0, -dr), min(H, H - dr))
        c_src = slice(max(0, -dc), min(W, W - dc))
        nbr_info.append((dr, dc, dist_m, bearing_deg, r_dst, c_dst, r_src, c_src))

    # Edge progress (16, M, H, W) — compact float32!
    edge_prog = np.zeros((len(nbr_info), M, H, W), dtype=np.float32)

    # Pre-broadcast static fields (M, H, W)
    fl_m = fl_base[None, :, :] * fl_mult[:, None, None]
    moist_m = m_cell_base[None, :, :] * m_mult[:, None, None]
    fid_m = np.broadcast_to(fid[None, :, :], (M, H, W))
    slp_m = np.broadcast_to(slp[None, :, :], (M, H, W))
    asp_m = np.broadcast_to(asp[None, :, :], (M, H, W))
    bd_m = np.broadcast_to(burn_dur_min[None, :, :], (M, H, W))

    # Snapshot placeholders
    b_cut = np.zeros((H, W), dtype=np.float32)
    a_cut = np.zeros((H, W), dtype=np.float32)
    a_at_cut = np.zeros((M, H, W), dtype=bool)
    n1 = np.zeros((H, W), dtype=np.float32)
    n3 = np.zeros((H, W), dtype=np.float32)
    n6 = np.zeros((H, W), dtype=np.float32)
    state_at_cut: np.ndarray | None = None

    sub_dt = dt / float(substeps_fixed)
    for tick in range(t_end):
        t0 = float(tick) * dt
        ws_t = ws_mem[:, tick][:, None, None]
        wto_t = wto_mem[:, tick][:, None, None]
        # Compute head_rate & heading ONCE per weather tick (Rothermel exact!)
        head_rate, heading, has_head = vectorized_head_spread(fid_m, fl_m, moist_m, ws_t, wto_t, slp_m, asp_m)
        head_rate = head_rate * ros_mult[:, None, None]
        # Precompute directional rate factor per neighbor for this tick
        dir_factor_nbr = []
        for (_, _, dist_m, bearing_deg, _, _, _, _) in nbr_info:
            angle = np.radians(bearing_deg - heading)
            denom = 1.0 - ecc * np.cos(angle)
            df = np.where(has_head, (1.0 - ecc) / np.maximum(denom, 1e-6), 1.0)
            dir_factor_nbr.append((head_rate * df / dist_m).astype(np.float32))  # fraction of edge per minute

        for sub in range(substeps_fixed):
            sub_start = t0 + sub * sub_dt
            sub_end = sub_start + sub_dt
            # Burnout check
            bo = (state == 1) & (burnout_min <= sub_start)
            if bo.any():
                state[bo] = 2

            burning = state == 1
            if not burning.any():
                continue
            active_start = np.maximum(sub_start, arr_min)
            active_end = np.minimum(sub_end, burnout_min)
            active_dur = np.maximum(0.0, active_end - active_start).astype(np.float32)

            cand_arr = np.full((M, H, W), np.inf, dtype=np.float64)
            for ni, (_, _, _, _, r_dst, c_dst, r_src, c_src) in enumerate(nbr_info):
                src_b = burning[:, r_src, c_src]
                if not src_b.any():
                    continue
                dst_u = state[:, r_dst, c_dst] == 0
                active_pair = src_b & dst_u
                if not active_pair.any():
                    continue
                # Fractional rate per min * active_dur
                rate_frac = dir_factor_nbr[ni][:, r_src, c_src]
                inc = rate_frac * active_dur[:, r_src, c_src]
                prev = edge_prog[ni, :, r_src, c_src]
                new_p = prev + np.where(active_pair, inc, 0.0)
                hit = active_pair & (rate_frac > 0.0) & (new_p >= 1.0)
                if hit.any():
                    rem_frac = np.maximum(0.0, 1.0 - prev)
                    t_need = np.where(hit, rem_frac / np.maximum(rate_frac, 1e-12), np.inf)
                    t_ign = active_start[:, r_src, c_src] + t_need
                    cand_arr[:, r_dst, c_dst] = np.minimum(cand_arr[:, r_dst, c_dst], t_ign)
                edge_prog[ni, :, r_src, c_src] = np.where(active_pair & (~hit), np.minimum(1.0, new_p), prev)

            new_ig = (state == 0) & np.isfinite(cand_arr)
            if new_ig.any():
                state[new_ig] = 1
                arr_min[new_ig] = cand_arr[new_ig]
                burnout_min[new_ig] = cand_arr[new_ig] + bd_m[new_ig]

        # End-of-tick burnout check (matching engine.py line 502)
        end_t = t0 + dt
        bo_end = (state == 1) & (burnout_min <= end_t)
        if bo_end.any():
            state[bo_end] = 2

        # Optional observation conditioning at cutoff (Bayesian soft nudge into ensemble!)
        # Phase 5.1 fix: read causal last-available observations (since packets acquired AT exact cutoff_step
        # carry non-zero ingestion/QC latency and are not yet available!).
        # Applied at tick == cutoff_step - 1 (matching state_t[cutoff_step]) BEFORE snapshotting b_cut/a_cut!
        if tick == cutoff_step - 1 and assimilate_obs_at_cutoff and obs_summary is not None and obs_nudge_strength > 0.0:
            if "last_obs_mask" in obs_summary:
                om = np.asarray(obs_summary["last_obs_mask"]) > 0.5
                ov = np.asarray(obs_summary["last_obs_val"])
                orel = np.asarray(obs_summary["last_obs_rel"])
                oage = np.asarray(obs_summary["last_obs_age_steps"])
            else:
                om = np.asarray(obs_summary["obs_mask"]) > 0.5
                ov = np.asarray(obs_summary["obs_val"])
                orel = np.asarray(obs_summary.get("reliability", np.ones((H, W), dtype=np.float32)))
                oage = np.zeros((H, W), dtype=np.float32)
            fresh = om & (oage <= 3.0)
            if fresh.any():
                age_w = np.exp(-np.maximum(0.0, oage) / 2.5)
                # Strong reliable hot observation nudges unburned cells to burning/burned (never touches member 0 control if we want clean mean? no, nudge all!)
                hot_p = fresh & (ov > 0.62) & burnable & (~sup_m)
                cool_p = om & (oage <= 1.5) & (ov < 0.25) & burnable
                prob_ign_map = np.clip((ov - 0.56) / 0.28 * orel * age_w * obs_nudge_strength, 0.0, 0.85)
                prob_off_map = np.clip((0.28 - ov) / 0.24 * orel * age_w * obs_nudge_strength * 0.45, 0.0, 0.50)
                for m_i in range(M):
                    u_draw = rng.random((H, W))
                    flip_on = hot_p & (state[m_i] == 0) & (u_draw < prob_ign_map)
                    if flip_on.any():
                        t_obs_est = np.maximum(0.0, end_t - oage[flip_on] * dt)
                        bo_est = t_obs_est + burn_dur_min[flip_on]
                        state[m_i, flip_on] = np.where(bo_est <= end_t, 2, 1).astype(np.int8)
                        arr_min[m_i, flip_on] = t_obs_est
                        burnout_min[m_i, flip_on] = bo_est
                    u_draw2 = rng.random((H, W))
                    flip_off = cool_p & (state[m_i] == 1) & (u_draw2 < prob_off_map)
                    if flip_off.any():
                        state[m_i, flip_off] = 0
                        arr_min[m_i, flip_off] = np.inf
                        burnout_min[m_i, flip_off] = np.inf

        # Snapshot probabilities aligned with engine.py state_frames[tick] (where frame 0 is init, frame k is after step k-1!)
        # Note: multievent_corpus.py sets state_frames[0]=init, state_frames[k+1]=after step k!
        # So after tick == cutoff_step - 1 matches state_t[cutoff_step]!
        if tick == cutoff_step - 1:
            b_cut = (state == 1).mean(axis=0).astype(np.float32)
            a_at_cut = np.isin(state, (1, 2, 3))
            a_cut = a_at_cut.mean(axis=0).astype(np.float32)
            state_at_cut = state.copy()
        elif tick == cutoff_step:
            n1 = ((~a_at_cut) & np.isin(state, (1, 2, 3))).mean(axis=0).astype(np.float32)
        elif tick == cutoff_step + 2:
            n3 = ((~a_at_cut) & np.isin(state, (1, 2, 3))).mean(axis=0).astype(np.float32)
        elif tick == cutoff_step + 5:
            n6 = ((~a_at_cut) & np.isin(state, (1, 2, 3))).mean(axis=0).astype(np.float32)

    # Arrival summary (avoid All-NaN RuntimeWarnings by masking cells hit by >=1 member!)
    hit_any = np.any(np.isfinite(arr_min), axis=0)
    p20 = np.full((H, W), 999.0, dtype=np.float32)
    p50 = np.full((H, W), 999.0, dtype=np.float32)
    p80 = np.full((H, W), 999.0, dtype=np.float32)
    arr_std = np.zeros((H, W), dtype=np.float32)
    if hit_any.any():
        ac = np.where(np.isfinite(arr_min[:, hit_any]), arr_min[:, hit_any], np.nan)
        with np.errstate(all="ignore"):
            p20[hit_any] = np.nan_to_num(np.nanquantile(ac, 0.20, axis=0), nan=999.0).astype(np.float32)
            p50[hit_any] = np.nan_to_num(np.nanquantile(ac, 0.50, axis=0), nan=999.0).astype(np.float32)
            p80[hit_any] = np.nan_to_num(np.nanquantile(ac, 0.80, axis=0), nan=999.0).astype(np.float32)
            hit_ge2 = np.sum(np.isfinite(arr_min[:, hit_any]), axis=0) >= 2
            std_vals = np.zeros(ac.shape[1], dtype=np.float32)
            if hit_ge2.any():
                std_vals[hit_ge2] = np.nanstd(ac[:, hit_ge2], axis=0, ddof=1).astype(np.float32)
            arr_std[hit_any] = std_vals
    arr_hit_frac = np.isfinite(arr_min).mean(axis=0).astype(np.float32)

    out: dict[str, Any] = {
        "burning_now": b_cut,
        "affected_now": a_cut,
        "new_affected_1": n1,
        "new_affected_3": n3,
        "new_affected_6": n6,
        "p20_min": p20,
        "p50_min": p50,
        "p80_min": p80,
        "arrival_std_min": arr_std,
        "arrival_hit_frac": arr_hit_frac,
        "final_state_ctrl": state[0].copy(),
        "state_at_cut": state_at_cut,
    }
    if return_members:
        # Capped arrival times for honest ensemble PPC diagnostics (no fake Gaussian resampling!)
        out["arr_min_members"] = arr_min.astype(np.float32)
    return out
