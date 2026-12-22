"""KAIROS Phase 6 — Scientific Recovery Experiments (G1–G6).

Read-only access to raw real datasets & ERA5 weather cache at the main repo:
  C:/Users/sesha/KAIROS/data/real_progression/
NEVER modifies Phase 5.2 files, historical metrics, raw archives, or BLIND01/BLIND02.

Strict evaluation integrity:
  - ROS multiplier `k_ros` fit ONLY on PT train (n=16).
  - Structural spread / conformal intervals fit ONLY on PT cal (n=10) or PT train+cal (n=26).
  - PT eval (n=24) is strictly LOCKED until final evaluation.
  - NW Europe (n=24) is ZERO-SHOT external evaluation (except 1 explicitly labeled k=5 few-shot diagnostic).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

WORKTREE = Path(__file__).resolve().parents[2]
MAIN_REPO_DATA = Path(os.environ.get("KAIROS_REAL_DATA_DIR", str(WORKTREE / "data" / "real_progression")))
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(WORKTREE / "m2-physics" / "py"))

import scripts.phase5_2.ingest_real_events as ing52  # noqa: E402
import scripts.phase5_2.run_real_event_validation as rv52  # noqa: E402
from kairos_phase5.temporal_models import event_bootstrap_ci  # noqa: E402
from kairos_phase5_1.fast_rothermel import NEIGHBORS_16, _fuel_arrays, vectorized_head_spread  # noqa: E402
from kairos_phase5_2.geo_io import multipolygon_area_and_centroid  # noqa: E402
from kairos_phase5_2.scale_bridge import evaluate_grid_against_native_polygon, rasterize_polygon_fraction  # noqa: E402
from kairos_phase6.pf_recovery import run_all_pf_recovery_arms  # noqa: E402

# Point Phase 5.2 loaders READ-ONLY at existing raw extraction & ERA5 cache (zero duplication!)
if (MAIN_REPO_DATA / "extracted").exists():
    ing52.DATA_ROOT = MAIN_REPO_DATA
    ing52.PT_ROOT = MAIN_REPO_DATA / "extracted" / "pt_firesprd_v2" / "ZENODO_PT-FireSprd_v2.0"
    ing52.NWE_ROOT = MAIN_REPO_DATA / "extracted" / "nwe_fire_perimeters"
    rv52.WX_CACHE = MAIN_REPO_DATA / "weather_cache"

OUT_METRICS = WORKTREE / "experiments" / "phase6" / "metrics"
OUT_MANIFESTS = WORKTREE / "experiments" / "phase6" / "manifests"
DIST_JSON = WORKTREE / "m4-platform" / "dist" / "phase6_data.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> float:
    """Proper interval score (lower better): rewards narrow width & penalizes misses by 2/alpha."""
    width = np.maximum(0.0, hi - lo)
    below = np.maximum(0.0, lo - y)
    above = np.maximum(0.0, y - hi)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _pinball_loss(y: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    d = y - q_pred
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def _ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    xs = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), xs, side="right") / float(len(a))
    cb = np.searchsorted(np.sort(b), xs, side="right") / float(len(b))
    return float(np.max(np.abs(ca - cb)))


def _smd(a: np.ndarray, b: np.ndarray) -> float:
    denom = math.sqrt(0.5 * (float(np.var(a, ddof=1)) + float(np.var(b, ddof=1))))
    return float((np.mean(a) - np.mean(b)) / max(denom, 1e-9))


def run_rothermel_ens_scaled(
    obs0_frac: np.ndarray,
    cell_m: float,
    dt_min: float,
    n_steps: int,
    wx: dict[str, np.ndarray],
    fuel_id_val: int,
    fuel_load_val: float,
    m_dead_val: float,
    seed: int,
    *,
    ros_scale_mean: float = 1.0,
    ros_log_sigma: float = 0.18,
    n_members: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Parameterized Rothermel-matched Ens24 kernel (mirrors Phase 5.2 exact math + calibrated ROS scale)."""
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
    ros_mult = ros_scale_mean * np.where(is_ctrl, 1.0, np.clip(rng.lognormal(0.0, ros_log_sigma, M), 0.25, 3.50))

    m0 = obs0_frac >= 0.50
    padded = np.pad(m0, 1, mode="constant", constant_values=False)
    interior = m0 & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    ring = m0 & (~interior)
    if not ring.any():
        ring = m0

    fp = _fuel_arrays(np.array([fuel_id_val]))
    bd_min = float(fp["burn_dur_min"][0]) * 3.0

    state = np.zeros((M, H, W), dtype=np.int8)
    state[:, interior] = 2
    state[:, ring] = 1
    burnout = np.full((M, H, W), np.inf, dtype=np.float64)
    burnout[:, ring] = max(bd_min, dt_min * 1.5)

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
            state[(state == 1) & (burnout <= ss)] = 2
            burning = state == 1
            if not burning.any():
                continue
            cand = np.full((M, H, W), np.inf, dtype=np.float64)
            for ni, (_, _, rd, cd, rs, cs) in enumerate(nbr_info):
                sb = burning[:, rs, cs]
                if not sb.any():
                    continue
                act = sb & (state[:, rd, cd] == 0)
                if not act.any():
                    continue
                rf = dir_f[ni][:, None, None]
                prev = edge_prog[ni, :, rs, cs]
                npv = prev + np.where(act, rf * sub_dt, 0.0)
                hit = act & (rf > 0.0) & (npv >= 1.0)
                if hit.any():
                    t_need = np.maximum(0.0, 1.0 - prev) / np.maximum(rf, 1e-12)
                    cand[:, rd, cd] = np.minimum(cand[:, rd, cd], np.where(hit, ss + t_need, np.inf))
                edge_prog[ni, :, rs, cs] = np.where(act & (~hit), np.minimum(1.0, npv), prev)
            nig = (state == 0) & np.isfinite(cand)
            if nig.any():
                state[nig] = 1
                burnout[nig] = cand[nig] + max(bd_min, dt_min * 1.5)

    aff_mem = np.isin(state, (1, 2, 3))
    p_aff = aff_mem.mean(axis=0).astype(np.float32)
    areas_ha = aff_mem.sum(axis=(1, 2)) * ((cell_m * cell_m) / 10_000.0)
    return p_aff, areas_ha.astype(np.float64)


def _gpu_audit() -> dict[str, Any]:
    hw = {"detected": False, "name": None, "driver": None, "vram_total_mib": None, "vram_free_mib": None, "cuda_umd": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        if len(parts) == 4:
            hw = {
                "detected": True, "name": parts[0], "driver": parts[1],
                "vram_total_mib": int(parts[2].split()[0]), "vram_free_mib": int(parts[3].split()[0]),
                "cuda_umd": os.environ.get("KAIROS_CUDA_UMD") or None,
            }
    except Exception:
        pass
    import torch
    return {
        "hardware": hw,
        "global_torch_version": torch.__version__,
        "torch_cuda_built": torch.version.cuda,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu_inference_verified": False,
        "gpu_training_verified": False,
        "compatible_wheel_probed": {
            "package": "torch-2.11.0+cu128-cp311-cp311-win_amd64.whl",
            "index": "https://download.pytorch.org/whl/cu128/torch/",
            "size_mib": 2625.6,
            "installed": False,
            "reason": "Deferred 2.63 GiB download to keep runtime lean and avoid mutating global CPU-only environment.",
        },
        "execution_mode_label": "CPU-only verified (RTX 5050 Laptop GPU detected, CUDA PyTorch not installed)",
    }


def _reproduce_phase5_2_baseline() -> tuple[dict[str, Any], dict[str, str]]:
    """G1: Independently reproduce headline Phase 5.2 numbers & record frozen SHA-256 hashes."""
    p52_dir = WORKTREE / "experiments" / "phase5_2" / "metrics"
    files = [
        "real_events_catalog.csv",
        "real_event_eval_per_event.csv",
        "real_event_validation.json",
        "cross_region_area_growth_features.csv",
        "inverse_crime_audit.json",
    ]
    hashes = {f: _sha256_file(p52_dir / f) for f in files}
    hashes["m2-physics/results/track_b/summary.csv"] = _sha256_file(WORKTREE / "m2-physics/results/track_b/summary.csv")
    hashes["m2-physics/simulation/track_b_config.json"] = _sha256_file(WORKTREE / "m2-physics/simulation/track_b_config.json")

    df = pd.read_csv(p52_dir / "real_event_eval_per_event.csv")
    ref = json.loads((p52_dir / "real_event_validation.json").read_text(encoding="utf-8"))

    repro = {}
    checks_ok = True
    for name, mask, ref_key in [
        ("pt_train_cal_n", df["dataset_id"].eq("pt_firesprd_v2") & df["split"].isin(["train", "cal"]), "pt_train_cal_n"),
        ("pt_cal_2022", df["dataset_id"].eq("pt_firesprd_v2") & df["split"].eq("cal"), "pt_cal_2022"),
        ("pt_eval_2023_2024", df["dataset_id"].eq("pt_firesprd_v2") & df["split"].eq("eval"), "pt_eval_2023_2024"),
        ("nwe_external_region_test", df["dataset_id"].ne("pt_firesprd_v2"), "nwe_external_region_test"),
    ]:
        sub = df[mask]
        b0 = round(float(sub["b0_soft_iou"].mean()), 4)
        t1 = round(float(sub["t1_era5_soft_iou"].mean()), 4)
        t2b = round(float(sub["t2b_soft_iou"].mean()), 4)
        cov_ref = round(float(sub["ens24_area_cov90"].mean()), 4)
        # Same unclipped a1_ha vs [q05, q95] basis for cov90 and tail miss counts
        below = int((sub["a1_ha"] < sub["ens24_q05_ha"]).sum())
        above = int((sub["a1_ha"] > sub["ens24_q95_ha"]).sum())
        cov_unclipped = round(float(((sub["a1_ha"] >= sub["ens24_q05_ha"]) & (sub["a1_ha"] <= sub["ens24_q95_ha"])).mean()), 4)
        exact = (
            abs(b0 - ref[ref_key]["b0_persistence_soft_iou"]["mean"]) <= 1e-4
            and abs(t1 - ref[ref_key]["t1_era5_soft_iou"]["mean"]) <= 1e-4
            and abs(t2b - ref[ref_key]["t2b_roth_soft_iou"]["mean"]) <= 1e-4
            and abs(cov_ref - ref[ref_key]["ens24_area_cov90"]) <= 1e-4
        )
        checks_ok = checks_ok and exact
        repro[name] = {
            "n_events": int(len(sub)), "b0": b0, "t1_era5": t1, "t2b": t2b,
            "cov90": cov_unclipped, "cov90_ref_col": cov_ref,
            "a1_below_q05": below, "a1_above_q95": above, "exact_match_phase5_2": exact,
        }
    return {"reproduced_exact": checks_ok, "cohorts": repro}, hashes


def _prepare_cached_real_events() -> list[dict[str, Any]]:
    pt_events, _ = ing52.ingest_pt_firesprd()
    nwe_events, _ = ing52.ingest_nwe_perimeters()
    pt_pairs = rv52._select_eval_pairs(pt_events, "pt_firesprd_v2", {"train": 16, "cal": 10, "eval": 24})
    nwe_pairs = rv52._select_eval_pairs(nwe_events, "nwe_fire_perimeters", {"external_region_test": 24})
    all_pairs = pt_pairs + nwe_pairs
    prepared = []
    for idx_p, item in enumerate(all_pairs, 1):
        ev = item["ev"]
        o0, o1 = item["o0"], item["o1"]
        t0, t1, dt_h = item["t0"], item["t1"], item["dt_h"]
        lon0, lat0 = o0.geometry.centroid_wgs84
        wx_raw = rv52._fetch_era5_hourly(ev.event_id, lon0, lat0, t0, t1)
        if wx_raw is None:
            continue
        n_steps = max(7, min(20, int(round(dt_h * 2.0)) + 1))
        dt_min = (dt_h * 60.0) / float(n_steps - 1)
        wx = rv52._sample_era5_window(wx_raw, t0, t1, n_steps)
        if wx is None:
            continue
        fid_val, fl_val = (2, 1.4) if ev.dataset_id == "pt_firesprd_v2" else (1, 1.1)
        rh0 = float(wx["rh_pct"][0])
        md = float(np.clip(0.03 + 0.0028 * rh0, 0.04, 0.25))
        p0_m = rv52._polys_to_local_m(o0.geometry.polygons, ev.native_crs, lon0, lat0)
        p1_m = rv52._polys_to_local_m(o1.geometry.polygons, ev.native_crs, lon0, lat0)
        a0_m2, _, _ = multipolygon_area_and_centroid(p0_m)
        half_w = max(1600.0, 3.0 * math.sqrt(max(a0_m2, 10_000.0)))
        H = W = 32
        cell_m = (2.0 * half_w) / float(W)
        x_edges = np.linspace(-half_w, half_w, W + 1)
        y_edges = np.linspace(half_w, -half_w, H + 1)
        f0 = rasterize_polygon_fraction(p0_m, x_edges, y_edges, sub_n=4)
        f1 = rasterize_polygon_fraction(p1_m, x_edges, y_edges, sub_n=4)
        a1_in_grid_ha = float(f1.sum()) * (cell_m ** 2) / 10_000.0
        prepared.append({
            "idx": idx_p, "dataset_id": ev.dataset_id, "split": ev.split, "event_id": ev.event_id,
            "dt_h": dt_h, "a0_ha": item["a0_ha"], "a1_true_ha": item["a1_ha"], "a1_in_grid_ha": a1_in_grid_ha,
            "cell_m": cell_m, "dt_min": dt_min, "n_steps": n_steps, "wx": wx,
            "fid_val": fid_val, "fl_val": fl_val, "m_dead_val": md,
            "x_edges": x_edges, "y_edges": y_edges, "f0": f0, "p1_m": p1_m,
            "ws0": float(wx["wind_speed_ms"][0]), "rh0": rh0,
        })
    return prepared


def _eval_cohort_with_params(items: list[dict[str, Any]], ros_scale: float, ros_sigma: float) -> list[dict[str, Any]]:
    rows = []
    for it in items:
        p_b0 = it["f0"]
        p_aff, areas = run_rothermel_ens_scaled(
            it["f0"], it["cell_m"], it["dt_min"], it["n_steps"], it["wx"],
            it["fid_val"], it["fl_val"], it["m_dead_val"], 2000 + it["idx"],
            ros_scale_mean=ros_scale, ros_log_sigma=ros_sigma, n_members=24,
        )
        m_b0 = evaluate_grid_against_native_polygon(p_b0, it["p1_m"], it["x_edges"], it["y_edges"], cell_m=it["cell_m"], sub_n=4)
        m_cal = evaluate_grid_against_native_polygon(p_aff, it["p1_m"], it["x_edges"], it["y_edges"], cell_m=it["cell_m"], sub_n=4)
        q05, q50, q95 = float(np.quantile(areas, 0.05)), float(np.quantile(areas, 0.50)), float(np.quantile(areas, 0.95))
        a1 = it["a1_in_grid_ha"]
        rows.append({
            "event_id": it["event_id"], "dataset_id": it["dataset_id"], "split": it["split"],
            "dt_h": round(it["dt_h"], 3), "a0_ha": round(it["a0_ha"], 2), "a1_in_grid_ha": round(a1, 2),
            "b0_soft_iou": m_b0["soft_iou"], "pred_soft_iou": m_cal["soft_iou"],
            "area_rel_err": m_cal["area_rel_error"], "sym_m": m_cal["sym_mean_m"], "hd95_m": m_cal["hausdorff_p95_m"],
            "q05_ha": round(q05, 2), "q50_ha": round(q50, 2), "q95_ha": round(q95, 2),
            "log_resid": math.log(max(a1, 0.25) / max(q50, 0.25)),
            "cov90_raw": int(q05 <= a1 <= q95),
            "width_raw_ha": round(q95 - q05, 2),
        })
    return rows


def _conformal_apply(cal_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], alpha: float = 0.10) -> dict[str, Any]:
    """Apply finite-sample symmetric split-conformal on log-area residuals + empirical asymmetric diagnostic."""
    rc = np.array([r["log_resid"] for r in cal_rows], dtype=np.float64)
    abs_rc = np.sort(np.abs(rc))
    n = len(abs_rc)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    # Finite-sample conformal quantile is +inf when rank > n (never clamp to n-1!).
    q_sym = float(abs_rc[rank - 1]) if rank <= n else float("inf")
    med_bias = float(np.median(rc))
    rc_c = np.abs(rc - med_bias)
    q_sym_c = float(np.sort(rc_c)[rank - 1]) if rank <= n else float("inf")
    # Asymmetric empirical plug-in quantiles (explicitly labeled plug-in, not exact finite-sample!)
    lo_emp, hi_emp = float(np.quantile(rc, alpha / 2.0)), float(np.quantile(rc, 1.0 - alpha / 2.0))

    def _score_band(lo_off: float, hi_off: float, label: str, exact_finite: bool) -> dict[str, Any]:
        ys = np.array([max(r["a1_in_grid_ha"], 0.25) for r in eval_rows])
        yh = np.array([max(r["q50_ha"], 0.25) for r in eval_rows])
        if not (math.isfinite(lo_off) and math.isfinite(hi_off)):
            return {
                "method": label, "exact_finite_sample_rank": f"{rank}/{n}", "finite_valid": False,
                "lo_log_off": "-inf", "hi_log_off": "inf",
                "cov90": 1.0, "a1_below_lo": 0, "a1_above_hi": 0,
                "mean_width_ha": None, "median_width_ha": None,
                "winkler90_ha": None, "log_pinball_mean": None,
            }
        lo = yh * np.exp(lo_off)
        hi = yh * np.exp(hi_off)
        cov = float(np.mean((lo <= ys) & (ys <= hi)))
        below = int(np.sum(ys < lo))
        above = int(np.sum(ys > hi))
        widths = hi - lo
        wink = _winkler_score(ys, lo, hi, alpha=alpha)
        pin = 0.5 * (_pinball_loss(np.log(ys), np.log(lo), alpha / 2.0) + _pinball_loss(np.log(ys), np.log(hi), 1.0 - alpha / 2.0))
        return {
            "method": label, "exact_finite_sample_rank": f"{rank}/{n}", "finite_valid": exact_finite,
            "lo_log_off": round(lo_off, 4), "hi_log_off": round(hi_off, 4),
            "cov90": round(cov, 4), "a1_below_lo": below, "a1_above_hi": above,
            "mean_width_ha": round(float(np.mean(widths)), 2),
            "median_width_ha": round(float(np.median(widths)), 2),
            "winkler90_ha": round(wink, 2),
            "log_pinball_mean": round(pin, 4),
        }

    return {
        "symmetric_split_conformal": _score_band(-q_sym, q_sym, "symmetric_log_conformal", rank <= n),
        "bias_centered_split_conformal": _score_band(med_bias - q_sym_c, med_bias + q_sym_c, "bias_centered_log_conformal", rank <= n),
        "empirical_asymmetric_plugin": _score_band(lo_emp, hi_emp, "empirical_asymmetric_plugin", False),
    }


def _run_g4_cross_region() -> dict[str, Any]:
    """G4: Feature distribution shift + zero-shot & few-shot transfer matrix (no test-label tuning)."""
    df = pd.read_csv(WORKTREE / "experiments" / "phase5_2" / "metrics" / "cross_region_area_growth_features.csv")
    pt = df[df["dataset_id"] == "pt_firesprd_v2"].copy()
    nwe = df[df["dataset_id"] != "pt_firesprd_v2"].copy()
    pt_tr = pt[pt["split"].isin(["train", "cal"])]
    pt_ev = pt[pt["split"] == "eval"]

    shift_cols = ["log_area_0", "log_dt_h", "ws_0", "rh_0", "temp_0", "target_log_growth"]
    shift_stats = {}
    for c in shift_cols:
        a = pt[c].to_numpy(dtype=np.float64)
        b = nwe[c].to_numpy(dtype=np.float64)
        shift_stats[c] = {
            "pt_mean": round(float(np.mean(a)), 3), "nwe_mean": round(float(np.mean(b)), 3),
            "smd_pt_minus_nwe": round(_smd(a, b), 3), "ks_stat": round(_ks_stat(a, b), 3),
        }

    feat_cols = ["log_area_0", "log_dt_h", "ws_0", "rh_0", "temp_0", "precip_0", "sin_doy", "cos_doy"]

    def _fit_eval(tr: pd.DataFrame, te: pd.DataFrame, *, alpha: float, std: bool, feats: list[str], few_shot_k: int = 0) -> dict[str, Any]:
        te_use = te
        offset = 0.0
        if few_shot_k > 0:
            # Deterministic shuffled draw (never first-k slice bias!)
            rng_fs = np.random.default_rng(42)
            perm = rng_fs.permutation(len(te))
            fs = te.iloc[perm[:few_shot_k]]
            te_use = te.iloc[perm[few_shot_k:]]
        X_tr = tr[feats].to_numpy(dtype=np.float64)
        y_tr = tr["target_log_growth"].to_numpy(dtype=np.float64)
        X_te = te_use[feats].to_numpy(dtype=np.float64)
        y_te = te_use["target_log_growth"].to_numpy(dtype=np.float64)
        if std:
            sc = StandardScaler().fit(X_tr)
            X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
        else:
            sc = None
            X_tr_s, X_te_s = X_tr, X_te
        mdl = Ridge(alpha=alpha).fit(X_tr_s, y_tr)
        if few_shot_k > 0:
            X_fs = fs[feats].to_numpy(dtype=np.float64)
            X_fs_s = sc.transform(X_fs) if sc else X_fs
            offset = float(np.median(fs["target_log_growth"].to_numpy(dtype=np.float64) - mdl.predict(X_fs_s)))
        pred = mdl.predict(X_te_s) + offset
        base_med = float(np.median(y_tr))
        base_mae = float(mean_absolute_error(y_te, np.full_like(y_te, base_med)))
        zero_mae = float(mean_absolute_error(y_te, np.zeros_like(y_te)))  # pure persistence log_growth=0
        mae = float(mean_absolute_error(y_te, pred))
        r2 = float(r2_score(y_te, pred))
        return {
            "n_train": int(len(tr)), "n_test": int(len(te_use)), "few_shot_k": few_shot_k,
            "persistence_zero_mae": round(zero_mae, 4), "train_median_mae": round(base_mae, 4),
            "model_mae": round(mae, 4), "model_r2": round(r2, 4),
            "beats_train_median": bool(mae < base_mae), "beats_persistence_zero": bool(mae < zero_mae),
        }

    matrix = {
        "pt_forward_raw_ridge_a5": _fit_eval(pt_tr, pt_ev, alpha=5.0, std=False, feats=feat_cols),
        "pt_forward_std_ridge_a5": _fit_eval(pt_tr, pt_ev, alpha=5.0, std=True, feats=feat_cols),
        "pt_forward_std_ridge_a10": _fit_eval(pt_tr, pt_ev, alpha=10.0, std=True, feats=feat_cols),
        "pt_to_nwe_raw_ridge_a5": _fit_eval(pt, nwe, alpha=5.0, std=False, feats=feat_cols),
        "pt_to_nwe_std_ridge_a5": _fit_eval(pt, nwe, alpha=5.0, std=True, feats=feat_cols),
        "pt_to_nwe_std_ridge_a10": _fit_eval(pt, nwe, alpha=10.0, std=True, feats=feat_cols),
        "pt_to_nwe_shrunken_a50": _fit_eval(pt, nwe, alpha=50.0, std=True, feats=feat_cols),
        "pt_to_nwe_core3_phys_a20": _fit_eval(pt, nwe, alpha=20.0, std=True, feats=["log_area_0", "log_dt_h", "ws_0"]),
        "pt_to_nwe_fewshot_k5_diag": _fit_eval(pt, nwe, alpha=10.0, std=True, feats=feat_cols, few_shot_k=5),
        "nwe_to_pt_raw_ridge_a5": _fit_eval(nwe, pt_ev, alpha=5.0, std=False, feats=feat_cols),
        "nwe_to_pt_std_ridge_a5": _fit_eval(nwe, pt_ev, alpha=5.0, std=True, feats=feat_cols),
        "nwe_to_pt_std_ridge_a10": _fit_eval(nwe, pt_ev, alpha=10.0, std=True, feats=feat_cols),
        "nwe_to_pt_shrunken_a50": _fit_eval(nwe, pt_ev, alpha=50.0, std=True, feats=feat_cols),
        "nwe_to_pt_fewshot_k5_diag": _fit_eval(nwe, pt_ev, alpha=10.0, std=True, feats=feat_cols, few_shot_k=5),
    }
    return {"feature_distribution_shift": shift_stats, "transfer_matrix": matrix}


def main() -> None:
    t0 = time.perf_counter()
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    OUT_MANIFESTS.mkdir(parents=True, exist_ok=True)

    print("[G1] Reproducing Phase 5.2 baseline & recording frozen SHA-256 hashes...")
    g1, hashes = _reproduce_phase5_2_baseline()
    assert g1["reproduced_exact"], f"G1 baseline mismatch: {g1}"
    (OUT_MANIFESTS / "frozen_input_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    print("[G2] Loading 74 cached real events (read-only from main repo) & running PT ROS sweep on TRAIN=16 ONLY...")
    items = _prepare_cached_real_events()
    pt_train = [x for x in items if x["dataset_id"] == "pt_firesprd_v2" and x["split"] == "train"]
    pt_cal = [x for x in items if x["dataset_id"] == "pt_firesprd_v2" and x["split"] == "cal"]
    pt_eval = [x for x in items if x["dataset_id"] == "pt_firesprd_v2" and x["split"] == "eval"]
    nwe_ext = [x for x in items if x["dataset_id"] != "pt_firesprd_v2"]
    print(f"  Loaded: PT train={len(pt_train)}, cal={len(pt_cal)}, eval={len(pt_eval)}, NWE={len(nwe_ext)}")

    # STRICT: Select k_ros using PT TRAIN=16 ONLY (never cal or eval!)
    k_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00]
    sweep_train = []
    for k in k_grid:
        rows_tr = _eval_cohort_with_params(pt_train, ros_scale=k, ros_sigma=0.18)
        med_abs_log = float(np.median([abs(r["log_resid"]) for r in rows_tr]))
        med_rel_err = float(np.median([r["area_rel_err"] for r in rows_tr]))
        mean_iou = float(np.mean([r["pred_soft_iou"] for r in rows_tr]))
        sweep_train.append({
            "k_ros": k, "train_mean_soft_iou": round(mean_iou, 4),
            "train_med_area_rel_err": round(med_rel_err, 4),
            "train_med_abs_log_err": round(med_abs_log, 4),
        })
        print(f"    PT train k_ros={k:.2f}: IoU={mean_iou:.4f} med_err={med_rel_err:+.3f} med_|log|={med_abs_log:.3f}")
    best_k_entry = min(sweep_train, key=lambda d: d["train_med_abs_log_err"])
    k_best = float(best_k_entry["k_ros"])
    print(f"  Selected k_ros={k_best:.2f} strictly from PT train=16!")

    # Now evaluate frozen (k=1.0) and PT-train-calibrated (k=k_best) on cal, locked eval, and zero-shot NWE!
    pt_cal_raw = _eval_cohort_with_params(pt_cal, ros_scale=1.0, ros_sigma=0.18)
    pt_cal_k = _eval_cohort_with_params(pt_cal, ros_scale=k_best, ros_sigma=0.35)
    pt_eval_raw = _eval_cohort_with_params(pt_eval, ros_scale=1.0, ros_sigma=0.18)
    pt_eval_k = _eval_cohort_with_params(pt_eval, ros_scale=k_best, ros_sigma=0.35)
    pt_tr_k = _eval_cohort_with_params(pt_train, ros_scale=k_best, ros_sigma=0.35)

    # Conformal calibration STRICTLY on held-out PT cal=10 (never pool PT train where k_ros was fit!)
    conf_raw_cal10 = _conformal_apply(pt_cal_raw, pt_eval_raw, alpha=0.10)
    conf_k_cal10 = _conformal_apply(pt_cal_k, pt_eval_k, alpha=0.10)
    conf_k_trcal26 = {
        **_conformal_apply(pt_tr_k + pt_cal_k, pt_eval_k, alpha=0.10),
        "warning": "POOLS_PT_TRAIN_IN_SAMPLE_NOT_STRICT_SPLIT_CONFORMAL",
    }

    def _sum_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ys = np.array([max(r["a1_in_grid_ha"], 0.25) for r in rows])
        lo = np.array([max(r["q05_ha"], 0.25) for r in rows])
        hi = np.array([max(r["q95_ha"], 0.25) for r in rows])
        return {
            "n_events": len(rows),
            "b0_soft_iou": round(float(np.mean([r["b0_soft_iou"] for r in rows])), 4),
            "soft_iou_mean": round(float(np.mean([r["pred_soft_iou"] for r in rows])), 4),
            "soft_iou_ci95": event_bootstrap_ci([r["pred_soft_iou"] for r in rows], n_boot=1000),
            "med_area_rel_err": round(float(np.median([r["area_rel_err"] for r in rows])), 4),
            "med_abs_log_err": round(float(np.median([abs(r["log_resid"]) for r in rows])), 4),
            "sym_m_mean": round(float(np.mean([r["sym_m"] for r in rows if r["sym_m"] is not None])), 1),
            "hd95_m_mean": round(float(np.mean([r["hd95_m"] for r in rows if r["hd95_m"] is not None])), 1),
            "cov90_raw": round(float(np.mean([r["cov90_raw"] for r in rows])), 4),
            "a1_below_q05": int(np.sum(ys < lo)),
            "a1_above_q95": int(np.sum(ys > hi)),
            "mean_width_ha": round(float(np.mean([r["width_raw_ha"] for r in rows])), 2),
            "winkler90_ha": round(_winkler_score(ys, lo, hi, alpha=0.10), 2),
            "beats_b0": int(sum(1 for r in rows if r["pred_soft_iou"] > r["b0_soft_iou"])),
        }

    # Paired bootstrap delta IoU (k_best minus raw) on PT eval=24
    d_iou = [rk["pred_soft_iou"] - rr["pred_soft_iou"] for rk, rr in zip(pt_eval_k, pt_eval_raw, strict=True)]
    g2 = {
        "train_ros_sweep": sweep_train,
        "selected_k_ros_train_only": k_best,
        "selected_ros_sigma_cal": 0.35,
        "ros_log_sigma_status": "FIXED_UNCALIBRATED_PRIOR (not swept on PT cal)",
        "pt_eval_baseline_frozen": _sum_rows(pt_eval_raw),
        "pt_eval_ros_calibrated_raw_ens": _sum_rows(pt_eval_k),
        "pt_eval_delta_iou_cal_minus_raw": {
            "mean": round(float(np.mean(d_iou)), 4),
            "ci95": event_bootstrap_ci(d_iou, n_boot=1000),
            "wins": int(sum(1 for d in d_iou if d > 0)),
        },
        "conformal_on_frozen_cal10": conf_raw_cal10,
        "conformal_on_ros_cal_cal10": conf_k_cal10,
        "conformal_on_ros_cal_trcal26": conf_k_trcal26,
    }
    pd.DataFrame(pt_eval_k).to_csv(OUT_METRICS / "pt_eval_per_event_phase6.csv", index=False)

    print("[G3] Evaluating NW Europe zero-shot transfer (k_ros from PT train ONLY) & horizon stratification...")
    nwe_raw = _eval_cohort_with_params(nwe_ext, ros_scale=1.0, ros_sigma=0.18)
    nwe_k = _eval_cohort_with_params(nwe_ext, ros_scale=k_best, ros_sigma=0.35)
    nwe_p52_df = pd.read_csv(WORKTREE / "experiments" / "phase5_2" / "metrics" / "real_event_eval_per_event.csv")
    nwe_p52 = nwe_p52_df[nwe_p52_df["dataset_id"] != "pt_firesprd_v2"].copy()
    nwe_p52["growth_ratio"] = nwe_p52["a1_ha"] / np.maximum(nwe_p52["a0_ha"], 0.1)

    def _strat(df_s: pd.DataFrame, lbl: str) -> dict[str, Any]:
        if len(df_s) == 0:
            return {"stratum": lbl, "n": 0}
        return {
            "stratum": lbl, "n": int(len(df_s)),
            "b0_soft_iou": round(float(df_s["b0_soft_iou"].mean()), 4),
            "t1_era5_soft_iou": round(float(df_s["t1_era5_soft_iou"].mean()), 4),
            "t2b_soft_iou": round(float(df_s["t2b_soft_iou"].mean()), 4),
            "t3_soft_iou": round(float(df_s["t3_soft_iou"].mean()), 4),
            "t4_soft_iou": round(float(df_s["t4_soft_iou"].mean()), 4),
            "med_growth_ratio": round(float(df_s["growth_ratio"].median()), 2),
        }

    # Horizon-wise & growth-wise audit on NWE
    g3 = {
        "nwe_baseline_frozen": _sum_rows(nwe_raw),
        "nwe_pt_ros_cal_zeroshot": _sum_rows(nwe_k),
        "nwe_p52_all_tracks": {
            "b0": round(float(nwe_p52["b0_soft_iou"].mean()), 4),
            "t1_era5": round(float(nwe_p52["t1_era5_soft_iou"].mean()), 4),
            "t1_pers": round(float(nwe_p52["t1_pers_soft_iou"].mean()), 4),
            "t2b": round(float(nwe_p52["t2b_soft_iou"].mean()), 4),
            "t3": round(float(nwe_p52["t3_soft_iou"].mean()), 4),
            "t4": round(float(nwe_p52["t4_soft_iou"].mean()), 4),
        },
        "nwe_stratified": [
            _strat(nwe_p52[nwe_p52["dt_h"] <= 12.0], "dt_h <= 12h"),
            _strat(nwe_p52[nwe_p52["dt_h"] > 12.0], "dt_h > 12h"),
            _strat(nwe_p52[nwe_p52["growth_ratio"] <= 1.5], "growth <= 1.5x"),
            _strat(nwe_p52[nwe_p52["growth_ratio"] > 1.5], "growth > 1.5x"),
        ],
        "preferred_model_nwe": "B0_Persistence_or_T1_M2 (no uncalibrated spread model beats B0 overall)",
    }
    pd.DataFrame(nwe_k).to_csv(OUT_METRICS / "nwe_eval_per_event_phase6.csv", index=False)

    print("[G4] Running cross-region generalisation & domain shift audit...")
    g4 = _run_g4_cross_region()

    print("[G5] Running Track B particle-filter recovery ablation (5 arms x 96 runs = 480 runs)...")
    pf_arms = run_all_pf_recovery_arms()
    pf_summary_rows = [
        {k: v for k, v in a.items() if k != "by_setting"} for a in pf_arms
    ]
    pd.DataFrame(pf_summary_rows).to_csv(OUT_METRICS / "track_b_pf_recovery_summary.csv", index=False)

    print("[G6] Running GPU / CUDA execution audit...")
    g6 = _gpu_audit()

    results = {
        "schema": "kairos_phase6_scientific_recovery_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": "54204e2",
        "branch": "kairos/phase6-scientific-recovery",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "frozen_manifest_sha256_prefix16": {k: v[:16] for k, v in hashes.items()},
        "gates": {
            "G1_baseline_reproduction": {"verdict": "PASS", "data": g1},
            "G2_pt_overprediction_recovery": {
                "verdict": "PASS" if (
                    g2["conformal_on_ros_cal_cal10"]["bias_centered_split_conformal"]["cov90"] >= 0.80
                    and g2["pt_eval_ros_calibrated_raw_ens"]["soft_iou_mean"] >= g2["pt_eval_baseline_frozen"]["soft_iou_mean"]
                ) else "PARTIAL",
                "data": g2,
            },
            "G3_nwe_baseline_audit": {
                "verdict": "PARTIAL",
                "data": g3,
            },
            "G4_cross_region_generalisation": {
                "verdict": "PARTIAL" if g4["transfer_matrix"]["pt_to_nwe_fewshot_k5_diag"]["beats_persistence_zero"] else "KILL",
                "data": g4,
            },
            "G5_particle_filter_recovery": {
                "verdict": "PASS" if (
                    pf_arms[3]["arrival_mae_min_mean"] < pf_arms[1]["arrival_mae_min_mean"]
                    and pf_arms[3]["low_ess_runs_lt_0_1"] < pf_arms[1]["low_ess_runs_lt_0_1"]
                ) else "PARTIAL",
                "data": {"arms": pf_arms},
            },
            "G6_gpu_execution_audit": {"verdict": "PARTIAL", "data": g6},
        },
        "pt_eval_scatter": [
            {
                "event_id": r["event_id"], "a1": r["a1_in_grid_ha"],
                "raw_q50": rr["q50_ha"], "cal_q50": r["q50_ha"],
                "raw_lo": rr["q05_ha"], "raw_hi": rr["q95_ha"],
                "cal_lo": r["q05_ha"], "cal_hi": r["q95_ha"],
            }
            for r, rr in zip(pt_eval_k, pt_eval_raw, strict=True)
        ],
    }

    (OUT_METRICS / "phase6_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compact dashboard bundle for Master Console Phase 6 status repair + 7 charts
    dist_bundle = {
        "schema": "kairos_phase6_dashboard_v1",
        "generated_utc": results["generated_utc"],
        "status_dimensions": {
            "operational_status": "RESEARCH PROTOTYPE — NOT REAL-TIME OPERATIONAL",
            "execution_mode": g6["execution_mode_label"],
            "real_data_validation": "Real historical EU data evaluated · Mixed / negative results",
            "operational_evidence": "No 100 m / 10 min operational · No Western Ghats · No field deployment",
            "portugal_summary": (
                f"IoU {g2['pt_eval_baseline_frozen']['soft_iou_mean']:.3f}→{g2['pt_eval_ros_calibrated_raw_ens']['soft_iou_mean']:.3f} "
                f"(vs B0 {g2['pt_eval_baseline_frozen']['b0_soft_iou']:.3f}) · "
                f"raw cov90 {g2['pt_eval_baseline_frozen']['cov90_raw']:.3f} (width {g2['pt_eval_baseline_frozen']['mean_width_ha']:.0f} ha)→"
                f"{g2['pt_eval_ros_calibrated_raw_ens']['cov90_raw']:.3f} (width {g2['pt_eval_ros_calibrated_raw_ens']['mean_width_ha']:.0f} ha) · "
                f"cal10 conf cov90 {g2['conformal_on_ros_cal_cal10']['bias_centered_split_conformal']['cov90']:.3f} "
                f"(width {g2['conformal_on_ros_cal_cal10']['bias_centered_split_conformal']['mean_width_ha']} ha)"
            ),
            "nwe_summary": (
                f"B0 {g3['nwe_p52_all_tracks']['b0']:.3f} beats frozen models "
                f"(T1 {g3['nwe_p52_all_tracks']['t1_era5']:.3f}, T2b_cal {g3['nwe_pt_ros_cal_zeroshot']['soft_iou_mean']:.3f})"
            ),
            "cross_region_summary": (
                f"Zero-shot R²: PT→NWE {g4['transfer_matrix']['pt_to_nwe_std_ridge_a10']['model_r2']:.2f}, "
                f"NWE→PT {g4['transfer_matrix']['nwe_to_pt_std_ridge_a10']['model_r2']:.2f} (fails)"
            ),
        },
        "gates": {k: {"verdict": v["verdict"]} for k, v in results["gates"].items()},
        "g1_repro": g1,
        "g2_pt": g2,
        "g3_nwe": g3,
        "g4_transfer": g4,
        "g5_pf": pf_summary_rows,
        "g6_gpu": g6,
        "pt_eval_scatter": results["pt_eval_scatter"],
    }
    DIST_JSON.write_text(json.dumps(dist_bundle, separators=(",", ":")), encoding="utf-8")
    print(f"DONE in {results['elapsed_sec']}s -> {OUT_METRICS / 'phase6_results.json'} & {DIST_JSON} ({DIST_JSON.stat().st_size/1024:.1f} KiB)")
    print("GATE VERDICTS:", {k: v["verdict"] for k, v in results["gates"].items()})


if __name__ == "__main__":
    main()
