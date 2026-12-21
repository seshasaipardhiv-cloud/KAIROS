"""G5: Track B Particle-Filter Recovery Ablation (Python/NumPy controlled mirror).

Mirrors `m2-physics/simulation/track_b_config.json` (16x16 grid, 6 ticks,
10 m cells, 10 min dt, 8 settings x 12 fixed seeds = 96 matched evaluations
per arm; 480 total across 5 arms) so we can quantitatively test principled PF repairs WITHOUT claiming
the local Windows host re-ran Rust (no cargo/rustc installed on Windows).

Arms evaluated with IDENTICAL truth trajectories, initial seeds, and settings:
  1. no_assimilation          (prior ensemble, all observations masked)
  2. PF_baseline_M16          (M=16, sigma=0.15, thr=0.50, NO rejuvenation, p>=0.5 arrival)
  3. PF_tempered_rejuv_M16    (M=16, sigma=0.35, thr=0.35, Gaussian wind rejuvenation)
  4. PF_tempered_rejuv_M64    (M=64, sigma=0.35, thr=0.40, Gaussian wind rejuvenation, EXACT p>=0.5)
  5. PF_softarr_rejuv_M64     (M=64, sigma=0.35, thr=0.40, rejuvenation + p>=0.30 arrival sensitivity)
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

# Exact seeds and factorial design from m2-physics/simulation/track_b_config.json
TRACK_B_SEEDS = [
    31001, 31002, 31003, 31004, 31005, 31006,
    31007, 31008, 31009, 31010, 31011, 31012,
]
TRACK_B_SETTINGS = [
    (0, 2, 0.0, 0.0),
    (1, 2, 0.0, 0.5),
    (2, 2, 10.0, 0.0),
    (3, 2, 10.0, 0.5),
    (4, 4, 0.0, 0.0),
    (5, 4, 0.0, 0.5),
    (6, 4, 10.0, 0.0),
    (7, 4, 10.0, 0.5),
]

ROWS, COLS = 16, 16
CELL_M = 10.0
DT_MIN = 10.0
N_TICKS = 6
BURN_DUR_MIN = 30.0
BASE_WS = 2.0
TRUTH_WS_SIGMA = 0.4
PRIOR_WS_SIGMA = 0.6
TRUTH_WD_SIGMA = 15.0
PRIOR_WD_SIGMA = 20.0
HORIZON_PENALTY_MIN = (N_TICKS + 1) * DT_MIN  # 70.0 min

_NBRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
_NBR_DIST = np.array([CELL_M * math.hypot(dr, dc) for dr, dc in _NBRS], dtype=np.float32)
_NBR_BRG = np.array([math.degrees(math.atan2(dc, -dr)) % 360.0 for dr, dc in _NBRS], dtype=np.float32)


def _step_vectorized(
    state: np.ndarray,
    arr_min: np.ndarray,
    burnout: np.ndarray,
    edge_prog: np.ndarray,
    ws: np.ndarray,
    wd_deg: np.ndarray,
    tick: int,
) -> None:
    """Fast vectorized elliptical fire step (M, 16, 16) in place."""
    M, H, W = state.shape
    t0 = tick * DT_MIN
    base_rate = 0.42 + 0.32 * np.maximum(0.0, ws)  # m/min synthetic grass surrogate
    ecc = 0.65
    sub_n = 2
    sub_dt = DT_MIN / sub_n
    dir_rates = np.empty((8, M), dtype=np.float32)
    for ni in range(8):
        ang = np.radians(_NBR_BRG[ni] - wd_deg)
        df = (1.0 - ecc) / np.maximum(1.0 - ecc * np.cos(ang), 1e-4)
        dir_rates[ni] = (base_rate * df / _NBR_DIST[ni]).astype(np.float32)

    for sub in range(sub_n):
        ss = t0 + sub * sub_dt
        state[(state == 1) & (burnout <= ss)] = 2
        burning = state == 1
        if not burning.any():
            continue
        cand = np.full((M, H, W), np.inf, dtype=np.float32)
        for ni, (dr, dc) in enumerate(_NBRS):
            rd = slice(max(0, dr), min(H, H + dr))
            cd = slice(max(0, dc), min(W, W + dc))
            rs = slice(max(0, -dr), min(H, H - dr))
            cs = slice(max(0, -dc), min(W, W - dc))
            sb = burning[:, rs, cs]
            act = sb & (state[:, rd, cd] == 0)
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
            arr_min[nig] = cand[nig]
            burnout[nig] = cand[nig] + BURN_DUR_MIN


def _block_active_fraction(active_bool: np.ndarray, block: int) -> np.ndarray:
    """Block-average exact active fraction: (..., H, W) -> (..., H//block, W//block)."""
    *lead, H, W = active_bool.shape
    bh, bw = H // block, W // block
    return active_bool.reshape(*lead, bh, block, bw, block).mean(axis=(-3, -1)).astype(np.float32)


def _compute_ece10(probs: np.ndarray, truth: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = float(probs.size)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == 9 else probs < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(probs[m].mean()) - float(truth[m].mean()))
    return float(ece)


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    M = len(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / M)
    pts = u0 + np.arange(M) / M
    return np.searchsorted(cdf, pts, side="right").clip(0, M - 1)


def _simulate_truth(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    st = np.zeros((1, ROWS, COLS), dtype=np.int8)
    arr = np.full((1, ROWS, COLS), np.inf, dtype=np.float32)
    bo = np.full((1, ROWS, COLS), np.inf, dtype=np.float32)
    ep = np.zeros((8, 1, ROWS, COLS), dtype=np.float32)
    st[0, ROWS // 2, COLS // 2] = 1
    arr[0, ROWS // 2, COLS // 2] = 0.0
    bo[0, ROWS // 2, COLS // 2] = BURN_DUR_MIN
    burn_hist = np.zeros((N_TICKS, ROWS, COLS), dtype=bool)
    for k in range(N_TICKS):
        ws = np.array([max(0.1, BASE_WS + rng.normal(0.0, TRUTH_WS_SIGMA))], dtype=np.float32)
        wd = np.array([(180.0 + rng.normal(0.0, TRUTH_WD_SIGMA)) % 360.0], dtype=np.float32)
        _step_vectorized(st, arr, bo, ep, ws, wd, k)
        burn_hist[k] = st[0] == 1
    return burn_hist, arr[0]


def run_arm(
    arm_name: str,
    *,
    assimilate: bool,
    n_members: int,
    obs_sigma: float,
    resample_thr: float,
    rejuv_ws_std: float,
    rejuv_wd_std: float,
    arrival_prob_thr: float,
) -> dict[str, Any]:
    """Run all 8 Track B settings x 12 seeds = 96 matched runs for one PF arm."""
    t0 = time.perf_counter()
    setting_rows = []
    all_iou, all_brier, all_ece, all_mae, all_miss = [], [], [], [], []
    all_ess_min, all_ess_mean, all_low_ess, all_resamp, all_div = [], [], [], [], []

    for sid, block, latency_min, gap_p in TRACK_B_SEEDS_SETTINGS_ITER():
        lag_steps = int(round(latency_min / DT_MIN))
        s_iou, s_brier, s_ece, s_mae, s_miss = [], [], [], [], []
        s_ess_min, s_ess_mean, s_low_ess, s_resamp, s_div = [], [], [], [], []

        for sd in TRACK_B_SEEDS:
            truth_hist, truth_arr = _simulate_truth(sd)
            rng_p = np.random.default_rng(sd + 100000)
            rng_g = np.random.default_rng(sd + 200000 + sid * 100)

            M = n_members
            st = np.zeros((M, ROWS, COLS), dtype=np.int8)
            arr = np.full((M, ROWS, COLS), np.inf, dtype=np.float32)
            bo = np.full((M, ROWS, COLS), np.inf, dtype=np.float32)
            ep = np.zeros((8, M, ROWS, COLS), dtype=np.float32)
            st[:, ROWS // 2, COLS // 2] = 1
            arr[:, ROWS // 2, COLS // 2] = 0.0
            bo[:, ROWS // 2, COLS // 2] = BURN_DUR_MIN

            lineage = np.arange(M, dtype=np.int32)
            ws_bias = rng_p.normal(0.0, PRIOR_WS_SIGMA * 0.5, M).astype(np.float32)
            wd_bias = rng_p.normal(0.0, PRIOR_WD_SIGMA * 0.5, M).astype(np.float32)
            log_w = np.zeros(M, dtype=np.float64)

            acq_masks: list[np.ndarray] = []
            pred_arr = np.full((ROWS, COLS), np.inf, dtype=np.float32)
            frame_ious, frame_probs, frame_truth = [], [], []
            ess_hist = []
            n_resamp = 0
            div_hist = []

            for k in range(N_TICKS):
                ws_k = np.maximum(0.1, BASE_WS + ws_bias + rng_p.normal(0.0, PRIOR_WS_SIGMA * 0.85, M)).astype(np.float32)
                wd_k = (180.0 + wd_bias + rng_p.normal(0.0, PRIOR_WD_SIGMA * 0.85, M)) % 360.0
                _step_vectorized(st, arr, bo, ep, ws_k, wd_k.astype(np.float32), k)
                acq_masks.append((st == 1).copy())

                deliv_idx = k - lag_steps
                if deliv_idx < 0:
                    continue
                cloud_dropped = bool(rng_g.random() < gap_p)
                if assimilate and not cloud_dropped:
                    obs_blk = _block_active_fraction(truth_hist[deliv_idx], block)
                    pred_blk = _block_active_fraction(acq_masks[deliv_idx], block)
                    resid = (pred_blk - obs_blk[None, :, :]) / obs_sigma
                    log_w += -0.5 * np.sum(resid * resid, axis=(1, 2))
                    log_w -= np.max(log_w)

                w = np.exp(log_w - np.max(log_w))
                w /= np.sum(w)
                ess = 1.0 / float(np.sum(w * w))
                ess_frac = ess / M
                ess_hist.append(ess_frac)

                probs = np.tensordot(w.astype(np.float32), (st == 1).astype(np.float32), axes=(0, 0))
                t_mask = truth_hist[k]
                p_mask = probs >= 0.5
                union = np.sum(p_mask | t_mask)
                inter = np.sum(p_mask & t_mask)
                frame_ious.append(1.0 if union == 0 else float(inter) / float(union))
                frame_probs.append(probs)
                frame_truth.append(t_mask.astype(np.float32))

                unassigned = ~np.isfinite(pred_arr)
                hit_now = unassigned & (probs >= arrival_prob_thr)
                pred_arr[hit_now] = (k + 1) * DT_MIN

                if assimilate and ess_frac < resample_thr:
                    idx = _systematic_resample(w, rng_p)
                    st = st[idx].copy()
                    arr = arr[idx].copy()
                    bo = bo[idx].copy()
                    ep = ep[:, idx].copy()
                    ws_bias = ws_bias[idx].copy()
                    wd_bias = wd_bias[idx].copy()
                    acq_masks = [am[idx].copy() for am in acq_masks]
                    lineage = lineage[idx].copy()
                    if rejuv_ws_std > 0.0:
                        ws_bias = np.clip(ws_bias + rng_p.normal(0.0, rejuv_ws_std, M).astype(np.float32), -1.5, 2.0)
                    if rejuv_wd_std > 0.0:
                        wd_bias = np.clip(wd_bias + rng_p.normal(0.0, rejuv_wd_std, M).astype(np.float32), -45.0, 45.0)
                    log_w[:] = 0.0
                    n_resamp += 1
                div_hist.append(len(np.unique(lineage)) / float(M))

            fp_all = np.concatenate([x.ravel() for x in frame_probs])
            ft_all = np.concatenate([x.ravel() for x in frame_truth])
            reached = np.isfinite(truth_arr)
            if reached.any():
                est = np.where(np.isfinite(pred_arr[reached]), pred_arr[reached], HORIZON_PENALTY_MIN)
                mae = float(np.mean(np.abs(est - truth_arr[reached])))
                missed = float(np.mean(~np.isfinite(pred_arr[reached])))
            else:
                mae, missed = 0.0, 0.0

            s_iou.append(float(np.mean(frame_ious)))
            s_brier.append(float(np.mean((fp_all - ft_all) ** 2)))
            s_ece.append(_compute_ece10(fp_all, ft_all))
            s_mae.append(mae)
            s_miss.append(missed)
            s_ess_min.append(min(ess_hist) if ess_hist else 1.0)
            s_ess_mean.append(float(np.mean(ess_hist)) if ess_hist else 1.0)
            s_low_ess.append(int((min(ess_hist) if ess_hist else 1.0) < 0.1))
            s_resamp.append(n_resamp)
            s_div.append(float(np.mean(div_hist)) if div_hist else 1.0)

        row = {
            "setting_id": sid, "block": block, "latency_min": latency_min, "gap_p": gap_p,
            "active_iou": round(float(np.mean(s_iou)), 4),
            "brier": round(float(np.mean(s_brier)), 4),
            "ece10": round(float(np.mean(s_ece)), 4),
            "arrival_mae_min": round(float(np.mean(s_mae)), 4),
            "arrival_missed_frac": round(float(np.mean(s_miss)), 4),
            "ess_min_frac": round(float(np.mean(s_ess_min)), 4),
            "ess_mean_frac": round(float(np.mean(s_ess_mean)), 4),
            "low_ess_runs": int(np.sum(s_low_ess)),
            "resamplings_mean": round(float(np.mean(s_resamp)), 2),
            "diversity_unique_frac": round(float(np.mean(s_div)), 4),
        }
        setting_rows.append(row)
        all_iou.extend(s_iou); all_brier.extend(s_brier); all_ece.extend(s_ece)
        all_mae.extend(s_mae); all_miss.extend(s_miss)
        all_ess_min.extend(s_ess_min); all_ess_mean.extend(s_ess_mean)
        all_low_ess.extend(s_low_ess); all_resamp.extend(s_resamp); all_div.extend(s_div)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "arm": arm_name,
        "n_members": n_members,
        "obs_sigma": obs_sigma,
        "resample_thr": resample_thr,
        "rejuv_ws_std": rejuv_ws_std,
        "rejuv_wd_std": rejuv_wd_std,
        "arrival_prob_thr": arrival_prob_thr,
        "total_runs": len(all_iou),
        "active_iou_mean": round(float(np.mean(all_iou)), 4),
        "brier_mean": round(float(np.mean(all_brier)), 4),
        "ece10_mean": round(float(np.mean(all_ece)), 4),
        "arrival_mae_min_mean": round(float(np.mean(all_mae)), 4),
        "arrival_missed_frac_mean": round(float(np.mean(all_miss)), 4),
        "ess_min_frac_mean": round(float(np.mean(all_ess_min)), 4),
        "ess_mean_frac_mean": round(float(np.mean(all_ess_mean)), 4),
        "low_ess_runs_lt_0_1": int(np.sum(all_low_ess)),
        "resamplings_total": int(np.sum(all_resamp)),
        "diversity_unique_frac_mean": round(float(np.mean(all_div)), 4),
        "wall_ms_per_run": round(elapsed_ms / len(all_iou), 2),
        "elapsed_sec": round(elapsed_ms / 1000.0, 2),
        "by_setting": setting_rows,
    }


def TRACK_B_SEEDS_SETTINGS_ITER():
    return TRACK_B_SETTINGS


def run_all_pf_recovery_arms() -> list[dict[str, Any]]:
    arms = [
        ("no_assimilation", dict(assimilate=False, n_members=16, obs_sigma=0.15, resample_thr=0.50, rejuv_ws_std=0.0, rejuv_wd_std=0.0, arrival_prob_thr=0.50)),
        ("PF_baseline_M16", dict(assimilate=True, n_members=16, obs_sigma=0.15, resample_thr=0.50, rejuv_ws_std=0.0, rejuv_wd_std=0.0, arrival_prob_thr=0.50)),
        ("PF_tempered_rejuv_M16", dict(assimilate=True, n_members=16, obs_sigma=0.35, resample_thr=0.35, rejuv_ws_std=0.20, rejuv_wd_std=7.5, arrival_prob_thr=0.50)),
        ("PF_tempered_rejuv_M64", dict(assimilate=True, n_members=64, obs_sigma=0.35, resample_thr=0.40, rejuv_ws_std=0.20, rejuv_wd_std=7.5, arrival_prob_thr=0.50)),
        ("PF_softarr_rejuv_M64", dict(assimilate=True, n_members=64, obs_sigma=0.35, resample_thr=0.40, rejuv_ws_std=0.20, rejuv_wd_std=7.5, arrival_prob_thr=0.30)),
    ]
    return [run_arm(name, **cfg) for name, cfg in arms]
