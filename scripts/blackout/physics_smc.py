"""Vectorized Model-1 Hazard + SMC Fire Posterior & Forward Forecast Engine.

Integrates:
1. Learned Model 1 (Fire Transition Hazard from historical_transitions.csv) with
   exact as-of wind timelines and delayed-observation belief histories.
2. Existing KAIROS m2-physics/py/physics.py (Rothermel-inspired directional spread)
   for physics-reference cross-comparison.

All stochastic transitions use deterministic seeded RNGs.
Row/col convention matches THE BLACKOUT CSVs (x_m = col*100 East, y_m = row*100 North).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "m2-physics") not in sys.path:
    sys.path.insert(0, str(ROOT / "m2-physics"))

from py.physics import directional_spread_m_min  # noqa: E402

GRID_ROWS = 64
GRID_COLS = 64
CELL_M = 100.0
DT_MIN = 10.0

# 8-neighbor offsets: (dr, dc, distance_m, unit_east, unit_north)
# Moving from (r, c) to (r+dr, c+dc) has delta (east = dc*CELL_M, north = dr*CELL_M).
NEIGHBORS_8: list[tuple[int, int, float, float, float]] = [
    (-1, 0, 100.0, 0.0, -1.0),
    (1, 0, 100.0, 0.0, 1.0),
    (0, -1, 100.0, -1.0, 0.0),
    (0, 1, 100.0, 1.0, 0.0),
    (-1, -1, 141.421356237, -0.707106781, -0.707106781),
    (-1, 1, 141.421356237, 0.707106781, -0.707106781),
    (1, -1, 141.421356237, -0.707106781, 0.707106781),
    (1, 1, 141.421356237, 0.707106781, 0.707106781),
]


def prepare_static_terrain_arrays(terrain_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return 2D terrain arrays aligned to raw CSV (row, col) grid."""
    elev = terrain_df["elevation_m"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)
    fuel_d_raw = terrain_df["fuel_density_clean"].to_numpy(dtype=np.float32)
    fuel_d_med = float(np.nanmedian(fuel_d_raw))
    fuel_d = np.where(np.isfinite(fuel_d_raw), fuel_d_raw, fuel_d_med).reshape(GRID_ROWS, GRID_COLS)

    fuel_m_raw = terrain_df["fuel_moisture_clean"].to_numpy(dtype=np.float32)
    fuel_m_med = float(np.nanmedian(fuel_m_raw))
    fuel_m = np.where(np.isfinite(fuel_m_raw), fuel_m_raw, fuel_m_med).reshape(GRID_ROWS, GRID_COLS)
    fuel_m_miss = terrain_df["fuel_moisture_is_missing"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS)

    lc = terrain_df["land_cover"].to_numpy()
    is_rock = (lc == "rock").reshape(GRID_ROWS, GRID_COLS)
    burnable = (~is_rock).astype(np.float32)

    fuel_id_map = {"grass": 1, "shrub": 2, "forest": 3, "rock": 1}
    fuel_id = np.array([fuel_id_map.get(str(x), 2) for x in lc], dtype=np.int16).reshape(GRID_ROWS, GRID_COLS)

    # Precompute slope_deg for each of 8 incoming spread directions (src -> dst)
    # dst[r,c] receives fire from src[r-dr, c-dc] moving along (dr, dc).
    slope_deg_in = np.zeros((8, GRID_ROWS, GRID_COLS), dtype=np.float32)
    dist_in = np.zeros(8, dtype=np.float32)
    for k, (dr, dc, dist_m, _, _) in enumerate(NEIGHBORS_8):
        dist_in[k] = dist_m
        src_elev = np.empty_like(elev)
        src_elev.fill(elev.mean())
        r_dst = slice(max(0, dr), min(GRID_ROWS, GRID_ROWS + dr))
        c_dst = slice(max(0, dc), min(GRID_COLS, GRID_COLS + dc))
        r_src = slice(max(0, -dr), min(GRID_ROWS, GRID_ROWS - dr))
        c_src = slice(max(0, -dc), min(GRID_COLS, GRID_COLS - dc))
        src_elev[r_dst, c_dst] = elev[r_src, c_src]
        slope_deg_in[k] = np.degrees(np.arctan((elev - src_elev) / dist_m)).astype(np.float32)

    return {
        "elev": elev,
        "fuel_density": fuel_d,
        "fuel_moisture": fuel_m,
        "fuel_moisture_missing": fuel_m_miss,
        "burnable": burnable,
        "fuel_id": fuel_id,
        "slope_rad": terrain_df["slope_rad"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
        "aspect_rad": terrain_df["aspect_rad"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
        "slope_deg_in": slope_deg_in,
        "dist_in": dist_in,
    }


def compute_direction_hazard_probs(
    static: dict[str, np.ndarray],
    wind_u: float,
    wind_v: float,
    hazard_predict_fn: Callable[[np.ndarray], np.ndarray],
    burnable_prob: np.ndarray | None = None,
) -> np.ndarray:
    """Compute (8, 64, 64) P(dst[r,c] ignites next step | neighbor[r-dr,c-dc] burning).

    Features passed to Model 1 match historical_transitions.csv column order:
    [fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m, moisture_is_missing]
    """
    bp = static["burnable"] if burnable_prob is None else burnable_prob.astype(np.float32)
    N = GRID_ROWS * GRID_COLS
    fd_flat = static["fuel_density"].reshape(-1)
    fm_flat = static["fuel_moisture"].reshape(-1)
    fmm_flat = static["fuel_moisture_missing"].reshape(-1)

    probs = np.zeros((8, N), dtype=np.float32)
    # Clip wind_toward_target_ms to historical domain [-12, 12] gently only when outside training range?
    # Better: pass actual value and let tree/logistic handle naturally; note extremes in report!
    for k, (dr, dc, dist_m, ue, un) in enumerate(NEIGHBORS_8):
        wind_toward = float(wind_u * ue + wind_v * un)
        X = np.empty((N, 6), dtype=np.float32)
        X[:, 0] = fd_flat
        X[:, 1] = fm_flat
        X[:, 2] = static["slope_deg_in"][k].reshape(-1)
        X[:, 3] = wind_toward
        X[:, 4] = dist_m
        X[:, 5] = fmm_flat
        probs[k] = np.clip(hazard_predict_fn(X), 0.0, 1.0)

    probs = probs.reshape(8, GRID_ROWS, GRID_COLS) * bp[None, :, :]
    return probs.astype(np.float32)


def _step_escape_prob(burning_mask: np.ndarray, hazard_probs: np.ndarray) -> np.ndarray:
    """Vectorized 1 - prod_k (1 - p_k * b_k) across (N_ens, 64, 64)."""
    # burning_mask: bool (N_ens, H, W)
    log_surv = np.zeros(burning_mask.shape, dtype=np.float32)
    for k, (dr, dc, _, _, _) in enumerate(NEIGHBORS_8):
        hp = hazard_probs[k]
        r_dst = slice(max(0, dr), min(GRID_ROWS, GRID_ROWS + dr))
        c_dst = slice(max(0, dc), min(GRID_COLS, GRID_COLS + dc))
        r_src = slice(max(0, -dr), min(GRID_ROWS, GRID_ROWS - dr))
        c_src = slice(max(0, -dc), min(GRID_COLS, GRID_COLS - dc))
        src_b = burning_mask[:, r_src, c_src]
        p_k = np.clip(hp[r_dst, c_dst], 0.0, 0.99999)
        # Only subtract log(1 - p_k) where neighbor is burning
        log_surv[:, r_dst, c_dst] += np.where(src_b, np.log1p(-p_k), 0.0)
    return (1.0 - np.exp(log_surv)).astype(np.float32)


def _thermal_log_likelihood(
    state: np.ndarray,
    obs_val: np.ndarray,
    obs_wt: np.ndarray,
    mu_unb: float = 0.19,
    mu_burn: float = 0.76,
    mu_burned: float = 0.27,
    sigma: float = 0.22,
) -> np.ndarray:
    """Vectorized Gaussian log-likelihood over observed cells for each particle (N_ens,)."""
    obs_mask = np.isfinite(obs_val) & (obs_wt > 0)
    if not obs_mask.any():
        return np.zeros(state.shape[0], dtype=np.float64)
    st = state[:, obs_mask]  # (N_ens, M)
    ov = obs_val[obs_mask][None, :]
    ow = np.clip(obs_wt[obs_mask][None, :], 0.0, 1.5)
    mu = np.where(st == 1, mu_burn, np.where(st == 2, mu_burned, mu_unb))
    inv_2sig2 = 0.5 / (sigma * sigma)
    return -np.sum(ow * ((ov - mu) ** 2) * inv_2sig2, axis=1)


def run_hazard_smc_posterior(
    static: dict[str, np.ndarray],
    wind_timeline: np.ndarray,          # (cutoff_step+1, 2) [u, v]
    belief_history: np.ndarray,         # (cutoff_step+1, 64, 64)
    belief_weight: np.ndarray,          # (cutoff_step+1, 64, 64)
    hazard_predict_fn: Callable[[np.ndarray], np.ndarray],
    ignition_rc: tuple[int, int] = (31, 31),
    burnout_steps: int = 5,
    n_particles: int = 96,
    hazard_scale: float = 1.0,
    wind_perturb_std_ms: float = 1.2,
    obs_lik_temp: float = 0.35,
    seed: int = 42,
    burnable_prob: np.ndarray | None = None,
    use_obs_assimilation: bool = True,
    obs_nudge_gain: float = 0.55,
    obs_params: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Run seeded SMC-inspired hazard ensemble from step 0 -> cutoff, then forecast +3/+6.

    Two complementary mechanisms keep particles physically consistent AND data-anchored
    even during sensor blackouts and sharp wind shifts:
    1. Exact Model-1 forward propagation driven by the as-of `wind_timeline`.
    2. Delayed-observation assimilation at each `event_step`: particle log-weight
       updates + systematic resampling when ESS drops, plus soft local ignition/burn
       proposal nudging for strong thermal observations (`belief_history[s]`).
    """
    rng = np.random.default_rng(seed)
    cutoff_step = wind_timeline.shape[0] - 1
    bp = static["burnable"] if burnable_prob is None else burnable_prob.astype(np.float32)

    p = obs_params or {}
    mu_unb = float(p.get("mu_unb", 0.20))
    mu_burn = float(p.get("mu_burn", 0.76))
    mu_burned = float(p.get("mu_burned", 0.28))
    sigma = float(p.get("sigma", 0.23))

    # State: 0=unburned, 1=burning, 2=burned
    state = np.zeros((n_particles, GRID_ROWS, GRID_COLS), dtype=np.int8)
    burn_age = np.zeros((n_particles, GRID_ROWS, GRID_COLS), dtype=np.int8)
    state[:, ignition_rc[0], ignition_rc[1]] = 1

    log_w = np.zeros(n_particles, dtype=np.float64)
    # Cache hazard matrices by rounded wind vector (speeds up CPU massively!)
    hz_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_hz(u: float, v: float) -> np.ndarray:
        key = (int(round(u * 4.0)), int(round(v * 4.0)))
        if key not in hz_cache:
            hz = compute_direction_hazard_probs(static, key[0] / 4.0, key[1] / 4.0, hazard_predict_fn, bp)
            hz_cache[key] = np.clip(hz * hazard_scale, 0.0, 0.995)
        return hz_cache[key]

    # Store pure physics (no obs assimilation) summary alongside assimilated posterior?
    # Caller can run with use_obs_assimilation=False for pure-physics ablation.
    burn_hist_p = np.zeros((cutoff_step + 1, GRID_ROWS, GRID_COLS), dtype=np.float32)
    aff_hist_p = np.zeros((cutoff_step + 1, GRID_ROWS, GRID_COLS), dtype=np.float32)

    # Slight per-particle burnout jitter around burnout_steps for realistic edge softness
    p_burnout = np.clip(
        burnout_steps + rng.integers(-1, 2, size=(n_particles, 1, 1)),
        2,
        12,
    ).astype(np.int8)

    for s in range(cutoff_step + 1):
        if s > 0:
            u_s, v_s = float(wind_timeline[s - 1, 0]), float(wind_timeline[s - 1, 1])
            hz_s = _get_hz(u_s, v_s)
            burning = state == 1
            unburned = state == 0
            p_ign = _step_escape_prob(burning, hz_s)
            rand_u = rng.random((n_particles, GRID_ROWS, GRID_COLS), dtype=np.float32)
            new_ign = unburned & (rand_u < p_ign) & (bp[None] > 0.25)

            # Burnout advance
            burn_age = np.where(burning, burn_age + 1, burn_age).astype(np.int8)
            extinguished = burning & (burn_age >= p_burnout)
            state[extinguished] = 2
            state[new_ign] = 1
            burn_age[new_ign] = 0

        # Delayed-observation assimilation at true event_step `s`
        if use_obs_assimilation:
            obs_s = belief_history[s]
            ow_s = belief_weight[s]
            obs_ok = np.isfinite(obs_s) & (ow_s > 0)
            if obs_ok.any():
                # Soft global particle reweighting (tempered so single noisy packet never collapses ESS)
                ll = _thermal_log_likelihood(state, obs_s, ow_s, mu_unb, mu_burn, mu_burned, sigma)
                log_w += obs_lik_temp * (ll - ll.max())
                w = np.exp(log_w - log_w.max())
                w /= w.sum()
                ess = 1.0 / np.sum(w * w)
                if ess < 0.45 * n_particles:
                    # Systematic resampling
                    positions = (rng.random() + np.arange(n_particles)) / n_particles
                    cdf = np.cumsum(w)
                    idx = np.searchsorted(cdf, positions)
                    idx = np.clip(idx, 0, n_particles - 1)
                    state = state[idx].copy()
                    burn_age = burn_age[idx].copy()
                    log_w.fill(0.0)

                # Local cell-wise observation proposal (for high-confidence thermal spikes in valid burnable cells)
                # Only nudge cells with strong thermal evidence (>0.62) and reasonable weight, preserving stochasticity
                if obs_nudge_gain > 0.0:
                    strong_hot = obs_ok & (obs_s >= 0.65) & (bp > 0.25)
                    if strong_hot.any():
                        # Probability of promoting unburned -> burning proportional to confidence * excess heat
                        conf = np.clip(ow_s[strong_hot], 0.0, 1.0)
                        excess = np.clip((obs_s[strong_hot] - 0.55) / 0.35, 0.0, 1.0)
                        p_nudge = np.clip(obs_nudge_gain * conf * excess, 0.0, 0.85).astype(np.float32)
                        st_sub = state[:, strong_hot]
                        ru = rng.random(st_sub.shape, dtype=np.float32)
                        ignite_nudge = (st_sub == 0) & (ru < p_nudge[None, :])
                        relight = (st_sub == 2) & (ru < (0.35 * p_nudge[None, :]))
                        st_sub = np.where(ignite_nudge | relight, 1, st_sub)
                        ba_sub = burn_age[:, strong_hot]
                        ba_sub = np.where(ignite_nudge | relight, 0, ba_sub)
                        state[:, strong_hot] = st_sub
                        burn_age[:, strong_hot] = ba_sub

        w_norm = np.exp(log_w - log_w.max())
        w_norm /= w_norm.sum()
        burn_hist_p[s] = np.tensordot(w_norm, (state == 1).astype(np.float32), axes=([0], [0]))
        aff_hist_p[s] = np.tensordot(w_norm, (state >= 1).astype(np.float32), axes=([0], [0]))

    w_norm = np.exp(log_w - log_w.max())
    w_norm /= w_norm.sum()
    p_burning_now = burn_hist_p[-1]
    p_affected_now = aff_hist_p[-1]

    # Resample equally-weighted posterior ensemble before forward 30/60m rollouts
    positions = (rng.random() + np.arange(n_particles)) / n_particles
    cdf = np.cumsum(w_norm)
    idx_f = np.clip(np.searchsorted(cdf, positions), 0, n_particles - 1)
    f_state = state[idx_f].copy()
    f_age = burn_age[idx_f].copy()
    aff_at_cutoff = f_state >= 1

    # Forward persistence wind (+ per-group Gaussian perturbation to capture wind-shift uncertainty)
    last_u, last_v = float(wind_timeline[-1, 0]), float(wind_timeline[-1, 1])
    n_groups = 6  # Group particles into 6 wind realizations for fast cached hazard matrices
    group_size = n_particles // n_groups
    group_hz = []
    for g in range(n_groups):
        if g == 0 or wind_perturb_std_ms <= 0:
            ug, vg = last_u, last_v
        else:
            ug = last_u + float(rng.normal(0.0, wind_perturb_std_ms))
            vg = last_v + float(rng.normal(0.0, wind_perturb_std_ms))
        group_hz.append(_get_hz(ug, vg))

    p_new_3 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    p_new_6 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    p_burn_3 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    p_burn_6 = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

    for step_ahead in range(1, 7):
        for g in range(n_groups):
            lo = g * group_size
            hi = n_particles if g == n_groups - 1 else (g + 1) * group_size
            sub_st = f_state[lo:hi]
            sub_ag = f_age[lo:hi]
            sub_bo = p_burnout[lo:hi]
            burning = sub_st == 1
            unburned = sub_st == 0
            p_ign = _step_escape_prob(burning, group_hz[g])
            ru = rng.random(sub_st.shape, dtype=np.float32)
            new_ign = unburned & (ru < p_ign) & (bp[None] > 0.25)
            sub_ag[:] = np.where(burning, sub_ag + 1, sub_ag)
            sub_st[burning & (sub_ag >= sub_bo)] = 2
            sub_st[new_ign] = 1
            sub_ag[new_ign] = 0

        if step_ahead == 3:
            p_new_3 = ((~aff_at_cutoff) & (f_state >= 1)).mean(axis=0).astype(np.float32)
            p_burn_3 = (f_state == 1).mean(axis=0).astype(np.float32)
        elif step_ahead == 6:
            p_new_6 = ((~aff_at_cutoff) & (f_state >= 1)).mean(axis=0).astype(np.float32)
            p_burn_6 = (f_state == 1).mean(axis=0).astype(np.float32)

    # Also compute mean incoming hazard intensity from currently burning posterior mass (feature!)
    hz_last = _get_hz(last_u, last_v)
    nbr_hazard_flux = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    nbr_burn_max = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    for k, (dr, dc, _, _, _) in enumerate(NEIGHBORS_8):
        r_dst = slice(max(0, dr), min(GRID_ROWS, GRID_ROWS + dr))
        c_dst = slice(max(0, dc), min(GRID_COLS, GRID_COLS + dc))
        r_src = slice(max(0, -dr), min(GRID_ROWS, GRID_ROWS - dr))
        c_src = slice(max(0, -dc), min(GRID_COLS, GRID_COLS - dc))
        src_p = p_burning_now[r_src, c_src]
        nbr_hazard_flux[r_dst, c_dst] += src_p * hz_last[k, r_dst, c_dst]
        nbr_burn_max[r_dst, c_dst] = np.maximum(nbr_burn_max[r_dst, c_dst], src_p)

    # Ensemble Bernoulli std as epistemic+aleatoric spread proxy
    unc_burning = np.sqrt(np.clip(p_burning_now * (1.0 - p_burning_now), 0.0, 0.25)).astype(np.float32)
    unc_affected = np.sqrt(np.clip(p_affected_now * (1.0 - p_affected_now), 0.0, 0.25)).astype(np.float32)

    return {
        "smc_p_burning": p_burning_now,
        "smc_p_affected": p_affected_now,
        "smc_p_new_3": p_new_3,
        "smc_p_new_6": p_new_6,
        "smc_p_burn_3": p_burn_3,
        "smc_p_burn_6": p_burn_6,
        "smc_nbr_hazard_flux": nbr_hazard_flux,
        "smc_nbr_burn_max": nbr_burn_max,
        "smc_unc_burning": unc_burning,
        "smc_unc_affected": unc_affected,
        "smc_burn_hist_sum": burn_hist_p.sum(axis=0).astype(np.float32),
        "smc_aff_hist_max": aff_hist_p.max(axis=0).astype(np.float32),
    }


def rothermel_m2_reference_spread(
    static: dict[str, np.ndarray],
    wind_u: float,
    wind_v: float,
    p_burning_now: np.ndarray,
    p_affected_now: np.ndarray,
    ellipse_lbr: float = 2.0,
) -> dict[str, np.ndarray]:
    """Deterministic benchmark calling existing KAIROS m2-physics/py/physics.py directly.

    Produces relative 30m/60m arrival propensity maps without fitting parameters to CAL01.
    """
    ws = float(np.hypot(wind_u, wind_v))
    wto_deg = float(np.degrees(np.arctan2(wind_u, wind_v)) % 360.0)
    # Approximate fuel_load_kgm2 from normalized fuel_density [0.05, 1.0] -> [0.1, 1.2]
    # Note: tagged [ASSUMPTION] for cross-module physics reference check only.
    ros_max = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    for r in range(0, GRID_ROWS, 2):
        for c in range(0, GRID_COLS, 2):
            if static["burnable"][r, c] < 0.5:
                continue
            fid = int(static["fuel_id"][r, c])
            fload = float(np.clip(static["fuel_density"][r, c] * 1.0, 0.05, 1.5))
            moist = float(np.clip(static["fuel_moisture"][r, c], 0.05, 0.29))
            slp = float(np.clip(static["slope_rad"][r, c], 0.0, 1.2))
            asp = float(static["aspect_rad"][r, c])
            val = directional_spread_m_min(fid, fload, moist, ws, wto_deg, slp, asp, wto_deg, ellipse_lbr)
            ros_max[r : r + 2, c : c + 2] = float(val)

    # Convert m/min * 10 min / 100 m -> approximate cells per step
    cells_per_step = np.clip(ros_max * DT_MIN / CELL_M, 0.0, 1.5)
    # Simple 3-step & 6-step deterministic front dilution using wind-aligned neighbors
    aff = np.clip(p_affected_now, 0.0, 1.0).copy()
    burn = np.clip(p_burning_now, 0.0, 1.0).copy()
    p3 = np.zeros_like(aff)
    p6 = np.zeros_like(aff)
    for s in range(1, 7):
        inc = np.zeros_like(aff)
        for dr, dc, dist_m, ue, un in NEIGHBORS_8:
            align = max(0.15, (ue * wind_u + un * wind_v) / max(ws, 1e-6))
            rate = np.clip(cells_per_step * (100.0 / dist_m) * align, 0.0, 0.95)
            r_dst = slice(max(0, dr), min(GRID_ROWS, GRID_ROWS + dr))
            c_dst = slice(max(0, dc), min(GRID_COLS, GRID_COLS + dc))
            r_src = slice(max(0, -dr), min(GRID_ROWS, GRID_ROWS - dr))
            c_src = slice(max(0, -dc), min(GRID_COLS, GRID_COLS - dc))
            inc[r_dst, c_dst] = np.maximum(inc[r_dst, c_dst], burn[r_src, c_src] * rate[r_dst, c_dst])
        new_b = (1.0 - aff) * inc * static["burnable"]
        aff = np.clip(aff + new_b, 0.0, 1.0)
        burn = np.clip(0.75 * burn + new_b, 0.0, 1.0)
        if s == 3:
            p3 = np.clip(aff - p_affected_now, 0.0, 1.0)
        elif s == 6:
            p6 = np.clip(aff - p_affected_now, 0.0, 1.0)
    return {"m2_rothermel_p3": p3, "m2_rothermel_p6": p6, "m2_rothermel_ros_m_min": ros_max}
