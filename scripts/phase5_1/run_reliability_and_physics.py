"""Phase 5.1 — Posterior Reliability, Conformal Repair, Fair 4-Track Physics-vs-Learning,
Multi-Event Diagnostics & Fixed Weather/Observation Sensitivity.

Strictly preserves:
  - m2-physics/py/engine.py as the UNTOUCHED authoritative reality engine.
  - Existing Phase 5 checkpoints (SHA-256 verified and reused directly).
  - Locked 42-event corpus splits (train=20, val=10, eval=8, stress=4).
  - Separation of eval (in-distribution) vs stress (OOD shifted).
  - Forecast weather ONLY (NEVER true future weather!) for ALL non-oracle tracks.
  - Explicit `SIMULATED EVIDENCE ONLY` provenance tag.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))

import engine as m2_engine  # noqa: E402
import physics as m2_physics  # noqa: E402
from kairos_phase5.multievent_corpus import (  # noqa: E402
    CHECKPOINTS,
    GRID_C,
    GRID_R,
    REGIMES,
    _to_npy,
    build_causal_sequence_tensor,
    build_phase5_corpus,
    fast_physics_prior_rollout,
)
from kairos_phase5.temporal_models import (  # noqa: E402
    ConvLSTM4Head,
    TARGETS,
    TempAttnCNN4Head,
    TempCalibrator4,
    compute_ece,
    enforce_consistency_4,
    event_bootstrap_ci,
    full_metrics,
    per_event_and_aggregate_metrics,
    predict_torch_temporal,
)
from kairos_phase5_1.fast_rothermel import (  # noqa: E402
    rothermel_matched_rollout_ensemble,
    vectorized_head_spread,
)
from rigor.conformal_posterior import conformal_arrival_intervals, conformal_binary_posterior_sets  # noqa: E402
from rigor.ppc import evaluate_ppc  # noqa: E402

P5_MODEL_DIR = ROOT / "experiments" / "phase5" / "models"
OUT_DIR = ROOT / "experiments" / "phase5_1"
METRIC_DIR = OUT_DIR / "metrics"
CACHE_DIR = OUT_DIR / "cache"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_and_load_phase5_models() -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 of existing Phase 5 checkpoints & load PyTorch models on CPU."""
    manifest = json.loads((P5_MODEL_DIR / "artifact_manifest.json").read_text(encoding="utf-8"))
    verified: dict[str, Any] = {}
    for fname, info in manifest.items():
        p = P5_MODEL_DIR / fname
        actual = sha256_file(p)
        ok = actual == info["sha256"]
        verified[fname] = {"bytes": p.stat().st_size, "sha256_match": ok, "sha256": actual}
        if not ok:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch for {fname}: expected {info['sha256']}, got {actual}")

    def _load_conv(fname: str) -> tuple[ConvLSTM4Head, dict[str, Any], dict[str, Any]]:
        ck = torch.load(P5_MODEL_DIR / fname, map_location="cpu", weights_only=False)
        m = ConvLSTM4Head(in_ch=20, enc_ch=24, hid_ch=32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m, ck["meta"], ck

    def _load_attn(fname: str) -> tuple[TempAttnCNN4Head, dict[str, Any], dict[str, Any]]:
        ck = torch.load(P5_MODEL_DIR / fname, map_location="cpu", weights_only=False)
        m = TempAttnCNN4Head(in_ch=20, d_model=24, n_heads=4)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m, ck["meta"], ck

    conv_s, conv_meta, _ = _load_conv("convlstm_4head.pt")
    attn_s, attn_meta, _ = _load_attn("temp_attn_cnn_4head.pt")
    ens = []
    for sd in (42, 102, 202):
        em, emeta, _ = _load_conv(f"best_dl_ensemble_seed{sd}.pt")
        ens.append((em, emeta))
    return {"convlstm": (conv_s, conv_meta), "temp_attn": (attn_s, attn_meta), "conv_ens3": ens}, verified


def verify_rothermel_parity() -> dict[str, Any]:
    """Compare vectorized_head_spread against authoritative m2-physics/py/physics.py."""
    rng = np.random.default_rng(5101)
    n = 200
    fids = rng.choice([1, 2, 3], size=n)
    fl = rng.uniform(0.2, 3.0, size=n)
    moist = rng.uniform(0.02, 0.32, size=n)
    ws = rng.uniform(0.0, 18.0, size=n)
    wto = rng.uniform(0.0, 360.0, size=n)
    slp = rng.uniform(0.0, 0.85, size=n)
    asp = rng.uniform(0.0, 2 * math.pi, size=n)

    vr, vh, vhas = vectorized_head_spread(fids, fl, moist, ws, wto, slp, asp)
    max_rate_err = 0.0
    max_hdg_err = 0.0
    for i in range(n):
        rr, hh = m2_physics.head_spread(int(fids[i]), float(fl[i]), float(moist[i]), float(ws[i]), float(wto[i]), float(slp[i]), float(asp[i]))
        max_rate_err = max(max_rate_err, abs(rr - float(vr[i])))
        if hh is not None and bool(vhas[i]):
            dh = abs(((hh - float(vh[i]) + 180.0) % 360.0) - 180.0)
            max_hdg_err = max(max_hdg_err, dh)
    return {"n_samples": n, "max_rate_abs_err_m_min": round(max_rate_err, 12), "max_heading_abs_err_deg": round(max_hdg_err, 10), "exact_match": max_rate_err < 1e-8 and max_hdg_err < 1e-6}


def extract_targets_4(ev, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (4-head targets [b, a, n3, n6], n1 single-step target)."""
    nb = ev.landscape["non_burnable"]
    bp = (nb == 0).astype(np.float32)
    s0 = ev.truth_state_t[c]
    s1 = ev.truth_state_t[c + 1]
    s3 = ev.truth_state_t[c + 3]
    s6 = ev.truth_state_t[c + 6]
    b0 = (s0 == 1).astype(np.float32) * bp
    a0 = np.isin(s0, (1, 2, 3)).astype(np.float32) * bp
    n1 = ((a0 == 0) & np.isin(s1, (1, 2, 3))).astype(np.float32) * bp
    n3 = ((a0 == 0) & np.isin(s3, (1, 2, 3))).astype(np.float32) * bp
    n6 = ((a0 == 0) & np.isin(s6, (1, 2, 3))).astype(np.float32) * bp
    return np.stack([b0, a0, n3, n6], axis=0).astype(np.float32), n1


def run_authoritative_m2_forecast(ev, cutoff_step: int) -> dict[str, Any]:
    """Run ACTUAL untouched m2-physics/py/engine.py using ONLY forecast weather (persisted past cutoff!)."""
    H, W = ev.rows, ev.cols
    t_end = min(ev.n_steps, cutoff_step + 7)
    ws_p = ev.weather_forecast["wind_speed_ms"][:t_end].copy()
    wto_p = ev.weather_forecast["wind_to_deg"][:t_end].copy()
    if cutoff_step < t_end - 1:
        ws_p[cutoff_step + 1 :] = ws_p[cutoff_step]
        wto_p[cutoff_step + 1 :] = wto_p[cutoff_step]
    ls_npy = {
        "elevation_m": _to_npy(ev.landscape["elevation_m"], "<f4"),
        "slope_rad": _to_npy(ev.landscape["slope_rad"], "<f4"),
        "aspect_rad": _to_npy(ev.landscape["aspect_rad"], "<f4"),
        "fuel_id": _to_npy(ev.landscape["fuel_id"], "<i2"),
        "fuel_load_kgm2": _to_npy(ev.landscape["fuel_load_kgm2"], "<f4"),
        "canopy_cover": _to_npy(ev.landscape.get("canopy_cover", np.full((H, W), 0.3, np.float32)), "<f4"),
        "m_dead": _to_npy(ev.landscape["m_dead"], "<f4"),
        "road_mask": _to_npy(ev.landscape.get("road_mask", np.zeros((H, W), np.uint8)), "|u1"),
        "water_mask": _to_npy(ev.landscape["non_burnable"].astype(np.uint8), "|u1"),
        "valid_mask": _to_npy(np.ones((H, W), dtype=np.uint8), "|u1"),
        "asset_value": _to_npy(ev.landscape["asset_value"], "<f4"),
        "trust": _to_npy(np.ones((H, W), dtype=np.float32), "<f4"),
    }
    wx_npy = {
        "t_min": _to_npy(np.arange(t_end, dtype=np.float64) * ev.dt_min, "<f8"),
        "wind_speed_ms": _to_npy(ws_p, "<f4"),
        "wind_to_deg": _to_npy(wto_p, "<f4"),
        "temp_c": _to_npy(ev.weather_forecast["temp_c"][:t_end], "<f4"),
        "rh_pct": _to_npy(ev.weather_forecast["rh_pct"][:t_end], "<f4"),
        "precip_mm": _to_npy(np.zeros(t_end, dtype=np.float32), "<f4"),
    }
    sc = {
        "id": f"{ev.event_id}_fcst_c{cutoff_step}",
        "seed": int(ev.seed),
        "config": {"grid": {"rows": H, "cols": W, "cell_m": ev.cell_m, "dt_min": ev.dt_min}, "fire": {"ellipse_lbr": 2.0}},
        "ignitions": [{"row": ev.ignition_rc[0], "col": ev.ignition_rc[1], "t_min": 0.0}],
        "units": [],
    }
    st = m2_engine.init(ls_npy, wx_npy, sc)
    frames = [np.asarray(st.state, dtype=np.int8).reshape(H, W).copy()]
    for k in range(t_end - 1):
        st, _ = m2_engine.step(st, [], k)
        frames.append(np.asarray(st.state, dtype=np.int8).reshape(H, W).copy())
    nb = ev.landscape["non_burnable"]
    bp = (nb == 0).astype(np.float32)
    s0 = frames[cutoff_step]
    s1 = frames[cutoff_step + 1]
    s3 = frames[cutoff_step + 3]
    s6 = frames[cutoff_step + 6]
    b0 = (s0 == 1).astype(np.float32) * bp
    a0 = np.isin(s0, (1, 2, 3)).astype(np.float32) * bp
    n1 = ((a0 == 0) & np.isin(s1, (1, 2, 3))).astype(np.float32) * bp
    n3 = ((a0 == 0) & np.isin(s3, (1, 2, 3))).astype(np.float32) * bp
    n6 = ((a0 == 0) & np.isin(s6, (1, 2, 3))).astype(np.float32) * bp
    arr = np.asarray(st.arrival_min, dtype=np.float32).reshape(H, W).copy()
    return {
        "probs4": np.stack([b0, a0, n3, n6], axis=0),
        "new1": n1,
        "arrival_min": arr,
    }


def reliability_curve(yt: np.ndarray, yp: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    y = np.asarray(yt, dtype=np.float64).ravel()
    p = np.clip(np.asarray(yp, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if m.any():
            bins.append({
                "bin": f"[{edges[i]:.1f},{edges[i+1]:.1f})",
                "count": int(m.sum()),
                "mean_pred": round(float(p[m].mean()), 4),
                "emp_freq": round(float(y[m].mean()), 4),
            })
        else:
            bins.append({"bin": f"[{edges[i]:.1f},{edges[i+1]:.1f})", "count": 0, "mean_pred": None, "emp_freq": None})
    return bins


def generalized_event_conformal(
    cal_pred: list[np.ndarray],
    cal_sig: list[np.ndarray],
    cal_true: list[np.ndarray],
    cal_ids: list[str],
    te_pred: list[np.ndarray],
    te_sig: list[np.ndarray],
    te_true: list[np.ndarray],
    te_ids: list[str],
    *,
    alpha: float = 0.10,
    score_mode: str = "max_norm",   # max_norm | q95_norm | q95_abs | max_abs
    sigma_floor: float = 5.0,
) -> dict[str, Any]:
    """Auditable event-level split-conformal intervals with explicit scope & guarantee statement."""
    assert not (set(cal_ids) & set(te_ids)), "Calibration and test events must be strictly disjoint"
    n_cal = len(cal_ids)
    rank = int(math.ceil((n_cal + 1) * (1.0 - float(alpha))))
    cal_scores = []
    for mu, sig, yt in zip(cal_pred, cal_sig, cal_true):
        m = np.isfinite(mu) & np.isfinite(sig) & np.isfinite(yt)
        err = np.abs(yt[m] - mu[m])
        sd = np.maximum(sig[m], sigma_floor)
        if score_mode == "max_norm":
            s = float(np.max(err / sd))
        elif score_mode == "q95_norm":
            s = float(np.quantile(err / sd, 0.95))
        elif score_mode == "q95_abs":
            s = float(np.quantile(err, 0.95))
        elif score_mode == "max_abs":
            s = float(np.max(err))
        else:
            raise ValueError(score_mode)
        cal_scores.append(s)
    cal_scores_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    is_inf = rank > n_cal
    q_hat = float("inf") if is_inf else float(cal_scores_sorted[max(0, rank - 1)])

    ev_all_ok = []
    ev_q95_ok = []
    cell_covs = []
    widths = []
    failures = []
    for eid, mu, sig, yt in zip(te_ids, te_pred, te_sig, te_true):
        m = np.isfinite(mu) & np.isfinite(sig) & np.isfinite(yt)
        if not m.any():
            continue
        err = np.abs(yt[m] - mu[m])
        sd = np.maximum(sig[m], sigma_floor)
        if is_inf:
            half = np.full_like(err, np.inf)
        elif score_mode.endswith("_norm"):
            half = q_hat * sd
        else:
            half = np.full_like(err, q_hat)
        cov = err <= half
        cf = float(np.mean(cov))
        all_ok = bool(np.all(cov))
        q95_ok = bool(cf >= 0.95)
        ev_all_ok.append(all_ok)
        ev_q95_ok.append(q95_ok)
        cell_covs.append(cf)
        widths.append(float(np.mean(2.0 * half)) if math.isfinite(q_hat) else float("inf"))
        if (score_mode.startswith("max_") and not all_ok) or (score_mode.startswith("q95_") and not q95_ok):
            failures.append(eid)

    return {
        "score_mode": score_mode,
        "alpha": alpha,
        "nominal_event_rate": round(1.0 - alpha, 4),
        "n_cal_events": n_cal,
        "n_test_events": len(cell_covs),
        "quantile_rank": rank,
        "q_hat": None if is_inf else round(q_hat, 5),
        "sigma_floor_min": sigma_floor if score_mode.endswith("_norm") else None,
        "guarantee_scope": (
            "100% simultaneous cell coverage in >=90% of exchangeable events"
            if score_mode.startswith("max_")
            else ">=95% within-event cell coverage in >=90% of exchangeable events (NOT 100% simultaneous)"
        ),
        "event_simultaneous_100pct_cov": round(float(np.mean(ev_all_ok)), 4) if ev_all_ok else None,
        "event_ge95pct_cell_cov": round(float(np.mean(ev_q95_ok)), 4) if ev_q95_ok else None,
        "mean_per_cell_cov": round(float(np.mean(cell_covs)), 4) if cell_covs else None,
        "min_per_cell_cov": round(float(np.min(cell_covs)), 4) if cell_covs else None,
        "mean_width_min": round(float(np.mean(widths)), 3) if widths and math.isfinite(float(np.mean(widths))) else None,
        "median_width_min": round(float(np.median(widths)), 3) if widths and math.isfinite(float(np.median(widths))) else None,
        "max_width_min": round(float(np.max(widths)), 3) if widths and math.isfinite(float(np.max(widths))) else None,
        "failure_events": failures,
        "cal_scores_sorted": [round(float(x), 4) for x in cal_scores_sorted.tolist()],
    }


def event_level_binary_conformal_fnr(
    cal_p_by_ev: dict[str, np.ndarray],
    cal_y_by_ev: dict[str, np.ndarray],
    te_p_by_ev: dict[str, np.ndarray],
    te_y_by_ev: dict[str, np.ndarray],
    *,
    alpha: float = 0.10,
    target_event_fnr: float = 0.15,
) -> dict[str, Any]:
    """Event-level split-conformal binary flagging: each EVENT is one exchangeable unit!

    Score per calibration event e = smallest threshold tau such that event FNR(tau) <= target_event_fnr.
    (Equivalently, s_e = 1 - quantile_{target_event_fnr}(p_{e, y=1}).)
    Guarantees P(FNR_test_event <= target_event_fnr) >= 1 - alpha under event exchangeability!
    """
    cal_ids = sorted(cal_p_by_ev.keys())
    te_ids = sorted(te_p_by_ev.keys())
    assert not (set(cal_ids) & set(te_ids))
    cal_scores = []
    for eid in cal_ids:
        yp = cal_y_by_ev[eid].ravel()
        pp = cal_p_by_ev[eid].ravel()
        pos_p = pp[yp == 1]
        if pos_p.size == 0:
            cal_scores.append(0.0)
        else:
            tau_e = float(np.quantile(pos_p, target_event_fnr))
            cal_scores.append(1.0 - tau_e)
    n_cal = len(cal_ids)
    rank = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    s_sorted = np.sort(np.asarray(cal_scores, dtype=np.float64))
    q_hat = 1.0 if rank > n_cal else float(s_sorted[max(0, rank - 1)])
    thr = float(np.clip(1.0 - q_hat, 0.0, 1.0))

    ev_fnrs = []
    ev_flags = []
    for eid in te_ids:
        yp = te_y_by_ev[eid].ravel()
        pp = te_p_by_ev[eid].ravel()
        fl = pp >= thr
        ev_flags.append(float(np.mean(fl)))
        pos_m = yp == 1
        if pos_m.any():
            ev_fnrs.append(float(np.mean(~fl[pos_m])))
    ev_ok = [f <= target_event_fnr + 1e-12 for f in ev_fnrs]
    return {
        "method": "event_level_fnr_conformal",
        "alpha": alpha,
        "target_event_fnr": target_event_fnr,
        "n_cal_events": n_cal,
        "quantile_rank": rank,
        "threshold": round(thr, 5),
        "n_test_events_with_pos": len(ev_fnrs),
        "event_fnr_satisfied_rate": round(float(np.mean(ev_ok)), 4) if ev_ok else None,
        "mean_event_fnr": round(float(np.mean(ev_fnrs)), 5) if ev_fnrs else None,
        "worst_event_fnr": round(float(np.max(ev_fnrs)), 5) if ev_fnrs else None,
        "mean_flagged_area_fraction": round(float(np.mean(ev_flags)), 5) if ev_flags else None,
        "note": "Each wildfire event is ONE exchangeable unit (resolves Phase 5 correlated-pixel under-coverage).",
    }


def make_perturbed_weather(ev, *, speed_mult: float = 1.0, dir_shift_deg: float = 0.0, u_bias: float = 0.0, v_bias: float = 0.0) -> dict[str, np.ndarray]:
    u = ev.weather_forecast["u"].astype(np.float64).copy()
    v = ev.weather_forecast["v"].astype(np.float64).copy()
    if abs(dir_shift_deg) > 1e-9:
        ang = math.radians(dir_shift_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        u, v = u * ca + v * sa, -u * sa + v * ca
    u = u * speed_mult + u_bias
    v = v * speed_mult + v_bias
    ws = np.hypot(u, v).astype(np.float32)
    wto = (np.degrees(np.arctan2(u, v)) % 360.0).astype(np.float32)
    return {
        "wind_speed_ms": ws,
        "wind_to_deg": wto,
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
        "rh_pct": ev.weather_forecast["rh_pct"].copy(),
        "temp_c": ev.weather_forecast["temp_c"].copy(),
    }


def main() -> None:
    t0_all = time.perf_counter()
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[0/6] Verifying Rothermel vector parity & Phase 5 checkpoint SHA-256...")
    parity = verify_rothermel_parity()
    print(f"    Rothermel parity: {parity}")
    if not parity["exact_match"]:
        raise RuntimeError(f"Vectorized Rothermel parity failed: {parity}")
    models, ck_verified = verify_and_load_phase5_models()
    print(f"    Verified {len(ck_verified)} Phase 5 checkpoints (all SHA-256 OK).")

    events = build_phase5_corpus()
    by_id = {e.event_id: e for e in events}
    tr_ids = [e.event_id for e in events if e.split == "train"]
    va_ids = [e.event_id for e in events if e.split == "val"]
    ev_ids = [e.event_id for e in events if e.split == "eval"]
    st_ids = [e.event_id for e in events if e.split == "stress"]
    eval_stress_ids = ev_ids + st_ids

    # Targets
    y_by_ev: dict[str, np.ndarray] = {}
    y_n1_by_ev: dict[str, np.ndarray] = {}
    for ev in events:
        ys, n1s = [], []
        for c in CHECKPOINTS:
            y4, n1 = extract_targets_4(ev, c)
            ys.append(y4)
            n1s.append(n1)
        y_by_ev[ev.event_id] = np.stack(ys, axis=0)
        y_n1_by_ev[ev.event_id] = np.stack(n1s, axis=0)

    # Train prevalence baseline (constant positive rate per head from train ONLY!)
    prev_rates = np.stack([y_by_ev[i] for i in tr_ids], axis=0).mean(axis=(0, 1, 3, 4))
    prev_preds = {}
    for eid in eval_stress_ids:
        bp = (by_id[eid].landscape["non_burnable"] == 0).astype(np.float32)
        p = np.zeros((len(CHECKPOINTS), 4, GRID_R, GRID_C), dtype=np.float32)
        for ti in range(4):
            p[:, ti] = prev_rates[ti] * bp
        prev_preds[eid] = p

    # ---------------- [1/6] BUILD ALL 4 TRACKS ON val + eval + stress ---------------- #
    print("[1/6] Running Track 1 (authoritative M2 engine, forecast wx), Track 2a (legacy), Track 2b/2c (Rothermel M=24), & Track 3 seqs...")
    t_track: dict[str, dict[str, float]] = {}

    def _probe_mem_mb(fn) -> float:
        tracemalloc.start()
        fn()
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return round(peak_b / (1024 * 1024), 2)

    legacy_priors: dict[str, list[dict[str, Any]]] = {}
    rothermel_raw: dict[str, list[dict[str, Any]]] = {}
    rothermel_assim: dict[str, list[dict[str, Any]]] = {}
    m2_fcst_runs: dict[str, list[dict[str, Any]]] = {}
    seqs_legacy: dict[str, np.ndarray] = {}
    seqs_roth: dict[str, np.ndarray] = {}
    obs_sums: dict[str, list[dict[str, Any]]] = {}

    run_ids = va_ids + ev_ids + st_ids

    # Track 2a (Legacy heuristic + sequence cache for Track 3's EXACT training input distribution)
    ts = time.perf_counter()
    for eid in run_ids:
        ev = by_id[eid]
        prs, sqs, sums = [], [], []
        for c in CHECKPOINTS:
            pr = fast_physics_prior_rollout(ev, c, use_true_weather=False, n_members=16, wx_perturb_std=1.5)
            sq, summ, _ = build_causal_sequence_tensor(ev, c, physics_prior=pr)
            prs.append(pr)
            sqs.append(sq)
            sums.append(summ)
        legacy_priors[eid] = prs
        seqs_legacy[eid] = np.stack(sqs, axis=0)
        obs_sums[eid] = sums
    el = time.perf_counter() - ts
    pk = _probe_mem_mb(lambda: fast_physics_prior_rollout(by_id[ev_ids[0]], CHECKPOINTS[-1], use_true_weather=False, n_members=16))
    t_track["track2a_legacy_fast_planner"] = {"total_sec": round(el, 3), "ms_per_event": round(1000.0 * el / len(run_ids), 2), "peak_tracemalloc_mb": pk}
    print(f"    Track 2a legacy: {t_track['track2a_legacy_fast_planner']}")

    # Track 2b (Vectorized Rothermel-matched M=24 multi-source ensemble, forecast wx ONLY!)
    ts = time.perf_counter()
    for idx_e, eid in enumerate(run_ids, 1):
        ev = by_id[eid]
        prs, sqs = [], []
        for ci, c in enumerate(CHECKPOINTS):
            pr = rothermel_matched_rollout_ensemble(ev, c, n_members=24, use_true_weather=False, return_members=(ci == len(CHECKPOINTS) - 1), substeps_fixed=2)
            sq, _, _ = build_causal_sequence_tensor(ev, c, physics_prior=pr)
            prs.append(pr)
            sqs.append(sq)
        rothermel_raw[eid] = prs
        seqs_roth[eid] = np.stack(sqs, axis=0)
        if idx_e % 6 == 0 or idx_e == len(run_ids):
            print(f"      Track 2b progress: {idx_e}/{len(run_ids)} ({time.perf_counter()-ts:.1f}s)")
    el = time.perf_counter() - ts
    pk = _probe_mem_mb(lambda: rothermel_matched_rollout_ensemble(by_id[ev_ids[0]], CHECKPOINTS[-1], n_members=24, use_true_weather=False, substeps_fixed=2))
    t_track["track2b_rothermel_ens24"] = {"total_sec": round(el, 3), "ms_per_event": round(1000.0 * el / len(run_ids), 2), "peak_tracemalloc_mb": pk}
    print(f"    Track 2b Rothermel M=24: {t_track['track2b_rothermel_ens24']}")

    # Track 2c (Rothermel-matched M=24 + causal obs assimilation at cutoff!)
    ts = time.perf_counter()
    for idx_e, eid in enumerate(run_ids, 1):
        ev = by_id[eid]
        prs = []
        for ci, c in enumerate(CHECKPOINTS):
            pr = rothermel_matched_rollout_ensemble(
                ev, c, n_members=24, use_true_weather=False,
                obs_summary=obs_sums[eid][ci], assimilate_obs_at_cutoff=True, obs_nudge_strength=0.65,
                return_members=(ci == len(CHECKPOINTS) - 1), substeps_fixed=2,
            )
            prs.append(pr)
        rothermel_assim[eid] = prs
        if idx_e % 6 == 0 or idx_e == len(run_ids):
            print(f"      Track 2c progress: {idx_e}/{len(run_ids)} ({time.perf_counter()-ts:.1f}s)")
    el = time.perf_counter() - ts
    pk = _probe_mem_mb(lambda: rothermel_matched_rollout_ensemble(by_id[ev_ids[0]], CHECKPOINTS[-1], n_members=24, use_true_weather=False, obs_summary=obs_sums[ev_ids[0]][-1], assimilate_obs_at_cutoff=True, obs_nudge_strength=0.65, substeps_fixed=2))
    t_track["track2c_rothermel_obs_assim"] = {"total_sec": round(el, 3), "ms_per_event": round(1000.0 * el / len(run_ids), 2), "peak_tracemalloc_mb": pk}
    print(f"    Track 2c Rothermel+ObsAssim M=24: {t_track['track2c_rothermel_obs_assim']}")

    # Track 1 (Authoritative untouched m2-physics/py/engine.py on forecast weather!)
    ts = time.perf_counter()
    for idx_e, eid in enumerate(run_ids, 1):
        ev = by_id[eid]
        m2_fcst_runs[eid] = [run_authoritative_m2_forecast(ev, c) for c in CHECKPOINTS]
        if idx_e % 6 == 0 or idx_e == len(run_ids):
            print(f"      Track 1 progress: {idx_e}/{len(run_ids)} ({time.perf_counter()-ts:.1f}s)")
    el = time.perf_counter() - ts
    pk = _probe_mem_mb(lambda: run_authoritative_m2_forecast(by_id[ev_ids[0]], CHECKPOINTS[-1]))
    t_track["track1_authoritative_m2_fcst"] = {"total_sec": round(el, 3), "ms_per_event": round(1000.0 * el / len(run_ids), 2), "peak_tracemalloc_mb": pk}
    print(f"    Track 1 Authoritative M2 (forecast wx): {t_track['track1_authoritative_m2_fcst']}")

    # Track 3 (Reused SHA-256-verified Phase 5 ConvLSTM 3-seed ensemble + fresh val-only calibration!)
    def _ens3_raw(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ps = np.stack([predict_torch_temporal(m, mt, X) for m, mt in models["conv_ens3"]], axis=0)
        return ps.mean(axis=0), ps.std(axis=0)

    def _conv_single(X: np.ndarray) -> np.ndarray:
        m, mt = models["convlstm"]
        return predict_torch_temporal(m, mt, X)

    def _attn_single(X: np.ndarray) -> np.ndarray:
        m, mt = models["temp_attn"]
        return predict_torch_temporal(m, mt, X)

    ts = time.perf_counter()
    va_ens_raw = np.concatenate([_ens3_raw(seqs_legacy[i])[0] for i in va_ids], axis=0)
    va_y = np.concatenate([y_by_ev[i] for i in va_ids], axis=0)
    cal_ens3 = TempCalibrator4().fit(va_y, va_ens_raw)
    cal_conv = TempCalibrator4().fit(va_y, np.concatenate([_conv_single(seqs_legacy[i]) for i in va_ids], axis=0))
    cal_attn = TempCalibrator4().fit(va_y, np.concatenate([_attn_single(seqs_legacy[i]) for i in va_ids], axis=0))
    t3_ens_mean: dict[str, np.ndarray] = {}
    t3_ens_std: dict[str, np.ndarray] = {}
    t3_conv: dict[str, np.ndarray] = {}
    t3_attn: dict[str, np.ndarray] = {}
    t3_ens_roth_diag: dict[str, np.ndarray] = {}
    for eid in run_ids:
        nb = by_id[eid].landscape["non_burnable"]
        pm, ps = _ens3_raw(seqs_legacy[eid])
        t3_ens_mean[eid] = enforce_consistency_4(cal_ens3.transform(pm), nb)
        t3_ens_std[eid] = ps
        t3_conv[eid] = enforce_consistency_4(cal_conv.transform(_conv_single(seqs_legacy[eid])), nb)
        t3_attn[eid] = enforce_consistency_4(cal_attn.transform(_attn_single(seqs_legacy[eid])), nb)
        pm_r, _ = _ens3_raw(seqs_roth[eid])
        t3_ens_roth_diag[eid] = enforce_consistency_4(cal_ens3.transform(pm_r), nb)
    el = time.perf_counter() - ts
    pk = _probe_mem_mb(lambda: _ens3_raw(seqs_legacy[ev_ids[0]]))
    t_track["track3_convlstm_ens3_cpu"] = {"total_sec": round(el, 3), "ms_per_event": round(1000.0 * el / len(run_ids), 2), "peak_tracemalloc_mb": pk}
    print(f"    Track 3 ConvLSTM-ens3 (reused ckpts): {t_track['track3_convlstm_ens3_cpu']}")

    def _stack_priors(pr_dict: dict[str, list[dict[str, Any]]], eid: str) -> np.ndarray:
        nb = by_id[eid].landscape["non_burnable"]
        arr = np.stack([np.stack([p["burning_now"], p["affected_now"], p["new_affected_3"], p["new_affected_6"]], axis=0) for p in pr_dict[eid]], axis=0)
        return enforce_consistency_4(arr, nb)

    t1_preds = {eid: enforce_consistency_4(np.stack([r["probs4"] for r in m2_fcst_runs[eid]], axis=0), by_id[eid].landscape["non_burnable"]) for eid in run_ids}
    t2a_preds = {eid: _stack_priors(legacy_priors, eid) for eid in run_ids}
    t2b_preds = {eid: _stack_priors(rothermel_raw, eid) for eid in run_ids}
    t2c_preds = {eid: _stack_priors(rothermel_assim, eid) for eid in run_ids}

    # ---------------- [2/6] SELECT HYBRID WEIGHTS STRICTLY ON VAL=10 ---------------- #
    print("[2/6] Selecting Track 4 hybrid weights strictly on val=10 (per-head & global Brier)...")
    best_g_alpha, best_g_brier = 0.5, 1e9
    alpha_grid = [round(a, 2) for a in np.linspace(0.0, 1.0, 11)]
    val_grid_curve = []
    for alpha in alpha_grid:
        hd = {eid: enforce_consistency_4(alpha * t3_ens_mean[eid] + (1.0 - alpha) * t2c_preds[eid], by_id[eid].landscape["non_burnable"]) for eid in va_ids}
        res = per_event_and_aggregate_metrics(va_ids, y_by_ev, hd)
        mb = float(np.mean([res["aggregate"][t]["brier"] for t in TARGETS]))
        val_grid_curve.append({"alpha_dl": alpha, "val_mean_brier": round(mb, 5)})
        if mb < best_g_brier:
            best_g_brier, best_g_alpha = mb, alpha

    # Per-head hybrid weights strictly fit on val=10 (allows physics on heads where it wins, DL where it wins!)
    per_head_alphas: dict[str, float] = {}
    for ti, tn in enumerate(TARGETS):
        ba, bb = 0.5, 1e9
        yv = np.concatenate([y_by_ev[eid][:, ti].ravel() for eid in va_ids])
        p_dl = np.concatenate([t3_ens_mean[eid][:, ti].ravel() for eid in va_ids])
        p_ph = np.concatenate([t2c_preds[eid][:, ti].ravel() for eid in va_ids])
        for alpha in alpha_grid:
            b = float(np.mean((alpha * p_dl + (1.0 - alpha) * p_ph - yv) ** 2))
            if b < bb:
                bb, ba = b, alpha
        per_head_alphas[tn] = ba

    t4_global = {eid: enforce_consistency_4(best_g_alpha * t3_ens_mean[eid] + (1.0 - best_g_alpha) * t2c_preds[eid], by_id[eid].landscape["non_burnable"]) for eid in run_ids}
    t4_perhead = {}
    for eid in run_ids:
        arr = np.empty_like(t3_ens_mean[eid])
        for ti, tn in enumerate(TARGETS):
            a = per_head_alphas[tn]
            arr[:, ti] = a * t3_ens_mean[eid][:, ti] + (1.0 - a) * t2c_preds[eid][:, ti]
        t4_perhead[eid] = enforce_consistency_4(arr, by_id[eid].landscape["non_burnable"])

    # Also check Track 4b: blend Track 1 (authoritative M2) + Track 3 strictly on val
    best_t1_alpha, best_t1_brier = 0.5, 1e9
    for alpha in alpha_grid:
        hd = {eid: enforce_consistency_4(alpha * t3_ens_mean[eid] + (1.0 - alpha) * t1_preds[eid], by_id[eid].landscape["non_burnable"]) for eid in va_ids}
        res = per_event_and_aggregate_metrics(va_ids, y_by_ev, hd)
        mb = float(np.mean([res["aggregate"][t]["brier"] for t in TARGETS]))
        if mb < best_t1_brier:
            best_t1_brier, best_t1_alpha = mb, alpha
    t4_m2_hyb = {eid: enforce_consistency_4(best_t1_alpha * t3_ens_mean[eid] + (1.0 - best_t1_alpha) * t1_preds[eid], by_id[eid].landscape["non_burnable"]) for eid in run_ids}
    print(f"    Global hybrid alpha_dl (Track3+Track2c)={best_g_alpha} (val_Brier={best_g_brier:.5f})")
    print(f"    Per-head hybrid alpha_dl={per_head_alphas}")
    print(f"    Track3+Track1 (authoritative M2) alpha_dl={best_t1_alpha} (val_Brier={best_t1_brier:.5f})")

    # ---------------- [3/6] FULL 4-TRACK EVALUATION + BREAKDOWNS ---------------- #
    print("[3/6] Evaluating all tracks on eval=8 and stress=4 separately (event bootstrap CIs, CRN deltas, breakdowns)...")
    tracks = {
        "prevalence_baseline": prev_preds,
        "track1_authoritative_m2_fcst": t1_preds,
        "track2a_legacy_fast_planner": t2a_preds,
        "track2b_rothermel_ens24": t2b_preds,
        "track2c_rothermel_obs_assim": t2c_preds,
        "track3_convlstm_single": t3_conv,
        "track3_temp_attn_single": t3_attn,
        "track3_convlstm_ens3": t3_ens_mean,
        "track3_ens3_rothermel_ood_diag": t3_ens_roth_diag,
        "track4_hybrid_global": t4_global,
        "track4_hybrid_perhead": t4_perhead,
        "track4b_hybrid_m2_dl": t4_m2_hyb,
    }
    eval_metrics = {}
    stress_metrics = {}
    for name, pred_d in tracks.items():
        em = per_event_and_aggregate_metrics(ev_ids, y_by_ev, pred_d)
        sm = per_event_and_aggregate_metrics(st_ids, y_by_ev, pred_d)
        # Recompute higher-n event bootstrap CIs (n_boot=1000) for mean Brier across heads
        ev_mean_b = [float(np.mean((pred_d[e] - y_by_ev[e]) ** 2)) for e in ev_ids]
        st_mean_b = [float(np.mean((pred_d[e] - y_by_ev[e]) ** 2)) for e in st_ids]
        em["macro_all_4head_brier"] = round(float(np.mean(ev_mean_b)), 5)
        em["macro_all_4head_brier_ci95"] = event_bootstrap_ci(ev_mean_b, n_boot=1000)
        sm["macro_all_4head_brier"] = round(float(np.mean(st_mean_b)), 5)
        sm["macro_all_4head_brier_ci95"] = event_bootstrap_ci(st_mean_b, n_boot=1000)
        eval_metrics[name] = em
        stress_metrics[name] = sm
        print(f"    {name:32s} | eval_B={em['macro_all_4head_brier']:.5f} CI={em['macro_all_4head_brier_ci95']} | stress_B={sm['macro_all_4head_brier']:.5f}")

    # Paired CRN deltas on eval=8 (positive = first better/lower Brier than second!)
    paired_deltas = {}
    for a_name, b_name in [
        ("track3_convlstm_ens3", "track1_authoritative_m2_fcst"),
        ("track3_convlstm_ens3", "track2a_legacy_fast_planner"),
        ("track3_convlstm_ens3", "track2b_rothermel_ens24"),
        ("track3_convlstm_ens3", "track2c_rothermel_obs_assim"),
        ("track2b_rothermel_ens24", "track2a_legacy_fast_planner"),
        ("track4_hybrid_perhead", "track3_convlstm_ens3"),
        ("track4_hybrid_global", "track2c_rothermel_obs_assim"),
    ]:
        diffs = [float(np.mean((tracks[b_name][e] - y_by_ev[e]) ** 2) - np.mean((tracks[a_name][e] - y_by_ev[e]) ** 2)) for e in ev_ids]
        paired_deltas[f"{a_name}_beats_{b_name}"] = {
            "mean_brier_reduction": round(float(np.mean(diffs)), 5),
            "ci95": event_bootstrap_ci(diffs, n_boot=1000),
            "events_won": int(sum(1 for d in diffs if d > 0)),
            "events_total": len(diffs),
        }

    # One-step (+10m) vs multi-step (+30m, +60m) physics error comparison (Track 1 vs Track 2b)
    horizon_brier = {}
    for hname, fn_get in [
        ("plus_10m_new1", lambda d, eid, is_m2: np.stack([r["new1"] for r in d[eid]], axis=0) if is_m2 else np.stack([r["new_affected_1"] for r in d[eid]], axis=0)),
        ("plus_30m_new3", lambda d, eid, is_m2: t1_preds[eid][:, 2] if is_m2 else np.stack([r["new_affected_3"] for r in d[eid]], axis=0)),
        ("plus_60m_new6", lambda d, eid, is_m2: t1_preds[eid][:, 3] if is_m2 else np.stack([r["new_affected_6"] for r in d[eid]], axis=0)),
    ]:
        b_t1, b_t2b, b_t2c = [], [], []
        for eid in ev_ids:
            yt = y_n1_by_ev[eid] if "new1" in hname else (y_by_ev[eid][:, 2] if "new3" in hname else y_by_ev[eid][:, 3])
            b_t1.append(float(np.mean((fn_get(m2_fcst_runs, eid, True) - yt) ** 2)))
            b_t2b.append(float(np.mean((fn_get(rothermel_raw, eid, False) - yt) ** 2)))
            b_t2c.append(float(np.mean((fn_get(rothermel_assim, eid, False) - yt) ** 2)))
        horizon_brier[hname] = {
            "track1_m2_fcst_brier": round(float(np.mean(b_t1)), 5),
            "track2b_rothermel_ens24_brier": round(float(np.mean(b_t2b)), 5),
            "track2c_rothermel_assim_brier": round(float(np.mean(b_t2c)), 5),
        }

    # Distance-from-ignition, Regime, and Wind-shift-magnitude breakdowns (eval=8 + stress=4 noted)
    yy, xx = np.mgrid[0:GRID_R, 0:GRID_C]
    dist_breakdown: dict[str, dict[str, float]] = {}
    for band, lo_m, hi_m in [("0_500m", 0.0, 500.0), ("500_1000m", 500.0, 1000.0), ("gt_1000m", 1000.0, 9999.0)]:
        row = {}
        for tname in ("track1_authoritative_m2_fcst", "track2a_legacy_fast_planner", "track2b_rothermel_ens24", "track2c_rothermel_obs_assim", "track3_convlstm_ens3", "track4_hybrid_perhead"):
            errs = []
            for eid in ev_ids:
                ir, ic = by_id[eid].ignition_rc
                dm = np.hypot(yy - ir, xx - ic) * by_id[eid].cell_m
                bm = (dm >= lo_m) & (dm < hi_m)
                if bm.any():
                    errs.append(float(np.mean((tracks[tname][eid][:, :, bm] - y_by_ev[eid][:, :, bm]) ** 2)))
            row[tname] = round(float(np.mean(errs)), 5) if errs else None
        dist_breakdown[band] = row

    regime_breakdown: dict[str, dict[str, float]] = {}
    for reg in REGIMES:
        rids = [e for e in ev_ids if by_id[e].regime == reg]
        regime_breakdown[reg] = {
            tn: round(float(np.mean([np.mean((tracks[tn][e] - y_by_ev[e]) ** 2) for e in rids])), 5)
            for tn in ("track1_authoritative_m2_fcst", "track2a_legacy_fast_planner", "track2b_rothermel_ens24", "track2c_rothermel_obs_assim", "track3_convlstm_ens3", "track4_hybrid_perhead")
        }

    # Wind-shift magnitude breakdown on eval+stress
    shift_breakdown: dict[str, dict[str, float]] = {}
    for slabel, cond in [("shift_lt_90deg", lambda e: by_id[e].meta["shift_mag_deg"] < 90.0), ("shift_ge_90deg", lambda e: by_id[e].meta["shift_mag_deg"] >= 90.0)]:
        sids = [e for e in eval_stress_ids if cond(e)]
        shift_breakdown[slabel] = {
            "n_events": len(sids),
            **{tn: round(float(np.mean([np.mean((tracks[tn][e] - y_by_ev[e]) ** 2) for e in sids])), 5)
               for tn in ("track1_authoritative_m2_fcst", "track2b_rothermel_ens24", "track3_convlstm_ens3", "track4_hybrid_perhead")},
        }

    # Arrival-time MAE & signed bias comparison (Track 1, Track 2a legacy, Track 2b Rothermel)
    arr_error_compare = {}
    for label, fn_arr in [
        ("track1_m2_fcst", lambda e: m2_fcst_runs[e][-1]["arrival_min"]),
        ("track2a_legacy_p50", lambda e: legacy_priors[e][-1]["p50_min"]),
        ("track2b_rothermel_p50", lambda e: rothermel_raw[e][-1]["p50_min"]),
        ("track2c_rothermel_assim_p50", lambda e: rothermel_assim[e][-1]["p50_min"]),
    ]:
        ev_maes, ev_biases, st_maes, st_biases = [], [], [], []
        for eid in eval_stress_ids:
            yt = by_id[eid].truth_arrival_min
            yp = fn_arr(eid)
            m = np.isfinite(yt) & (yt < 320.0) & np.isfinite(yp) & (yp < 500.0)
            if m.sum() == 0:
                continue
            mae = float(np.mean(np.abs(yp[m] - yt[m])))
            bias = float(np.mean(yp[m] - yt[m]))
            if eid in ev_ids:
                ev_maes.append(mae)
                ev_biases.append(bias)
            else:
                st_maes.append(mae)
                st_biases.append(bias)
        arr_error_compare[label] = {
            "eval_mae_min": round(float(np.mean(ev_maes)), 2),
            "eval_bias_min": round(float(np.mean(ev_biases)), 2),
            "stress_mae_min": round(float(np.mean(st_maes)), 2) if st_maes else None,
            "stress_bias_min": round(float(np.mean(st_biases)), 2) if st_biases else None,
        }
    print(f"    Arrival MAE/Bias: {arr_error_compare}")

    # Calibration reliability curves (10 bins) for key tracks on eval=8 (new_affected_6 + burning_now)
    rel_curves = {}
    for tn in ("track2b_rothermel_ens24", "track2c_rothermel_obs_assim", "track3_convlstm_ens3", "track4_hybrid_perhead"):
        rel_curves[tn] = {
            head: reliability_curve(
                np.concatenate([y_by_ev[e][:, hi].ravel() for e in ev_ids]),
                np.concatenate([tracks[tn][e][:, hi].ravel() for e in ev_ids]),
            )
            for hi, head in enumerate(("burning_now", "affected_now", "new_affected_3", "new_affected_6"))
        }

    # ---------------- [4/6] POSTERIOR RELIABILITY, PPC ABLATION & CONFORMAL REPAIR ---------------- #
    print("[4/6] Running Stage 4 PPC variance-source ablation (REAL ensemble members!) & conformal repair...")
    c_last = CHECKPOINTS[-1]

    def _run_ppc_ablation(mode: str, ids: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        obs_l, ens_l, per_ev_rows = [], [], []
        for eid in ids:
            ev = by_id[eid]
            yt = ev.truth_arrival_min
            if mode == "legacy_gaussian_synth":
                pr = legacy_priors[eid][-1]
                m = np.isfinite(yt) & (yt < 320.0) & (pr["p50_min"] < 500.0)
                if m.sum() < 5:
                    continue
                yv = yt[m][::2]
                mu = np.clip(pr["p50_min"][m][::2], 0, 320)
                sd = np.maximum(pr["arrival_std_min"][m][::2], 4.0)
                rng_p = np.random.default_rng(ev.seed + 321)
                ev_ens = rng_p.normal(mu[None, :], sd[None, :], size=(16, len(yv)))
            else:
                kw = {
                    "weather_only": dict(wind_err_uv_std_ms=1.8, wind_dir_jitter_deg=12.0, wind_temporal_rw_std_ms=0.8, moisture_rel_std=0.0, fuel_load_rel_std=0.0, spread_mult_rel_std=0.0, ign_time_jitter_min=0.0, obs_state_jitter=False),
                    "fuel_moisture_ros_only": dict(wind_err_uv_std_ms=0.0, wind_dir_jitter_deg=0.0, wind_temporal_rw_std_ms=0.0, moisture_rel_std=0.16, fuel_load_rel_std=0.15, spread_mult_rel_std=0.14, ign_time_jitter_min=0.0, obs_state_jitter=False),
                    "init_state_only": dict(wind_err_uv_std_ms=0.0, wind_dir_jitter_deg=0.0, wind_temporal_rw_std_ms=0.0, moisture_rel_std=0.0, fuel_load_rel_std=0.0, spread_mult_rel_std=0.0, ign_time_jitter_min=10.0, obs_state_jitter=True),
                    "all_sources_m24": dict(wind_err_uv_std_ms=1.8, wind_dir_jitter_deg=12.0, wind_temporal_rw_std_ms=0.8, moisture_rel_std=0.16, fuel_load_rel_std=0.15, spread_mult_rel_std=0.14, ign_time_jitter_min=6.0, obs_state_jitter=True),
                    "all_sources_calibrated_m24": dict(wind_err_uv_std_ms=2.4, wind_dir_jitter_deg=18.0, wind_temporal_rw_std_ms=1.1, moisture_rel_std=0.22, fuel_load_rel_std=0.20, spread_mult_rel_std=0.20, ign_time_jitter_min=8.0, obs_state_jitter=True),
                }[mode]
                pr = rothermel_matched_rollout_ensemble(ev, c_last, n_members=24, use_true_weather=False, return_members=True, substeps_fixed=2, **kw)
                mem = pr["arr_min_members"]  # (M, H, W)
                # Only evaluate on cells that BOTH reality hit within horizon AND >=50% members hit (avoid mixing non-ignition censoring into continuous arrival PPC!)
                m = np.isfinite(yt) & (yt < 320.0) & (np.mean(np.isfinite(mem), axis=0) >= 0.50)
                if m.sum() < 5:
                    continue
                yv = yt[m]
                # Replace rare unhit member inf with horizon censor cap (320 min) honestly
                ev_ens = np.where(np.isfinite(mem[:, m]), np.clip(mem[:, m], 0.0, 320.0), 320.0)
            obs_l.append(yv)
            ens_l.append(ev_ens)
            ev_p = evaluate_ppc([yv], [ev_ens], alpha=0.10, n_boot=100, seed=ev.seed % 1000)
            em_mean = ev_ens.mean(axis=0)
            per_ev_rows.append({
                "event_id": eid,
                "split": ev.split,
                "regime": ev.regime,
                "n_cells": int(yv.size),
                "emp_cov90": ev_p["empirical_coverage"],
                "mean_width_min": ev_p["mean_interval_width"],
                "spread_skill_ratio": ev_p["spread_skill_ratio"],
                "mae_min": round(float(np.mean(np.abs(em_mean - yv))), 2),
                "bias_min": round(float(np.mean(em_mean - yv)), 2),
                "obs_missing_prob": ev.meta["obs_missing_prob"],
                "max_delay_steps": ev.meta["max_delay_steps"],
                "outlier_flag": bool(ev_p["empirical_coverage"] < 0.70),
            })
        agg = evaluate_ppc(obs_l, ens_l, alpha=0.10, n_boot=500)
        return agg, per_ev_rows

    ppc_ablation = {}
    ppc_per_event_all = {}
    for md in ("legacy_gaussian_synth", "weather_only", "fuel_moisture_ros_only", "init_state_only", "all_sources_m24", "all_sources_calibrated_m24"):
        agg_ev, rows_ev = _run_ppc_ablation(md, ev_ids)
        ppc_ablation[md] = agg_ev
        print(f"    PPC [{md:28s}] eval: cov90={agg_ev['empirical_coverage']:.4f} width={agg_ev['mean_interval_width']:.1f}m s/s={agg_ev['spread_skill_ratio']:.4f} ks_p={agg_ev['event_blocked_ks_pval_median']:.4f}")
        if md in ("all_sources_m24", "all_sources_calibrated_m24"):
            agg_st, rows_st = _run_ppc_ablation(md, st_ids)
            ppc_ablation[f"{md}__stress"] = agg_st
            ppc_per_event_all[md] = rows_ev + rows_st
            print(f"    PPC [{md+'__stress':28s}] str : cov90={agg_st['empirical_coverage']:.4f} width={agg_st['mean_interval_width']:.1f}m s/s={agg_st['spread_skill_ratio']:.4f}")

    # Conformal repair suite: calibrate ONLY on val=10, test separately on eval=8 vs stress=4!
    def _prep_arr_lists(pr_source: dict[str, list[dict[str, Any]]], ids: list[str], sigma_floor: float = 5.0):
        ps, ss, ts_l = [], [], []
        for eid in ids:
            ev = by_id[eid]
            pr = pr_source[eid][-1]
            yt = ev.truth_arrival_min
            m = np.isfinite(yt) & (yt < 320.0) & (pr["p50_min"] < 500.0)
            if m.sum() < 5:
                m = np.isfinite(yt) & (yt < 320.0)
            ps.append(np.where(m, np.clip(pr["p50_min"], 0.0, 320.0), np.nan))
            ss.append(np.where(m, np.maximum(pr["arrival_std_min"], sigma_floor), np.nan))
            ts_l.append(np.where(m, yt, np.nan))
        return ps, ss, ts_l

    leg_va = _prep_arr_lists(legacy_priors, va_ids)
    leg_ev = _prep_arr_lists(legacy_priors, ev_ids)
    leg_st = _prep_arr_lists(legacy_priors, st_ids)

    roth_va = _prep_arr_lists(rothermel_raw, va_ids, sigma_floor=5.0)
    roth_ev = _prep_arr_lists(rothermel_raw, ev_ids, sigma_floor=5.0)
    roth_st = _prep_arr_lists(rothermel_raw, st_ids, sigma_floor=5.0)

    conformal_suite = {
        "A_legacy_max_norm__eval": generalized_event_conformal(*leg_va, va_ids, *leg_ev, ev_ids, score_mode="max_norm"),
        "A_legacy_max_norm__stress": generalized_event_conformal(*leg_va, va_ids, *leg_st, st_ids, score_mode="max_norm"),
        "B_rothermel_max_norm__eval": generalized_event_conformal(*roth_va, va_ids, *roth_ev, ev_ids, score_mode="max_norm"),
        "B_rothermel_max_norm__stress": generalized_event_conformal(*roth_va, va_ids, *roth_st, st_ids, score_mode="max_norm"),
        "C_rothermel_q95_norm__eval": generalized_event_conformal(*roth_va, va_ids, *roth_ev, ev_ids, score_mode="q95_norm"),
        "C_rothermel_q95_norm__stress": generalized_event_conformal(*roth_va, va_ids, *roth_st, st_ids, score_mode="q95_norm"),
        "D_rothermel_q95_abs__eval": generalized_event_conformal(*roth_va, va_ids, *roth_ev, ev_ids, score_mode="q95_abs"),
        "D_rothermel_q95_abs__stress": generalized_event_conformal(*roth_va, va_ids, *roth_st, st_ids, score_mode="q95_abs"),
        "E_rothermel_max_abs__eval": generalized_event_conformal(*roth_va, va_ids, *roth_ev, ev_ids, score_mode="max_abs"),
        "E_rothermel_max_abs__stress": generalized_event_conformal(*roth_va, va_ids, *roth_st, st_ids, score_mode="max_abs"),
    }
    for k, v in conformal_suite.items():
        print(f"    Conformal {k:30s}: sim100={v['event_simultaneous_100pct_cov']} ge95={v['event_ge95pct_cell_cov']} cell={v['mean_per_cell_cov']} width={v['mean_width_min']}m fail={v['failure_events']}")

    # Binary conformal comparison: legacy pooled-pixel vs proper event-level FNR conformal (new_affected_6 at t=22!)
    bin_conf_legacy_ev = conformal_binary_posterior_sets(
        np.concatenate([t4_global[i][-1, 3].ravel() for i in va_ids]),
        np.concatenate([y_by_ev[i][-1, 3].ravel() for i in va_ids]),
        np.concatenate([np.full(GRID_R * GRID_C, i) for i in va_ids]),
        np.concatenate([t4_global[i][-1, 3].ravel() for i in ev_ids]),
        np.concatenate([y_by_ev[i][-1, 3].ravel() for i in ev_ids]),
        np.concatenate([np.full(GRID_R * GRID_C, i) for i in ev_ids]),
        alpha=0.10,
    )
    bin_conf_evfnr_ev = event_level_binary_conformal_fnr(
        {i: t4_global[i][-1, 3] for i in va_ids},
        {i: y_by_ev[i][-1, 3] for i in va_ids},
        {i: t4_global[i][-1, 3] for i in ev_ids},
        {i: y_by_ev[i][-1, 3] for i in ev_ids},
        alpha=0.10, target_event_fnr=0.15,
    )
    bin_conf_evfnr_st = event_level_binary_conformal_fnr(
        {i: t4_global[i][-1, 3] for i in va_ids},
        {i: y_by_ev[i][-1, 3] for i in va_ids},
        {i: t4_global[i][-1, 3] for i in st_ids},
        {i: y_by_ev[i][-1, 3] for i in st_ids},
        alpha=0.10, target_event_fnr=0.15,
    )

    # 4-way uncertainty decomposition across ALL eval=8 + stress=4 events!
    unc_4way = {}
    for eid in eval_stress_ids:
        ev = by_id[eid]
        c_idx = 2
        c = CHECKPOINTS[c_idx]
        pm = t4_global[eid][c_idx, 3]
        aleat = np.sqrt(np.clip(pm * (1.0 - pm), 0.0, 0.25))
        epist = t3_ens_std[eid][c_idx, 3]
        obs_vs = []
        for mp, rs in ((0.0, 1.0), (0.35, 0.8), (0.65, 0.5)):
            sq, _, _ = build_causal_sequence_tensor(ev, c, extra_missing_prob=mp, reliability_scale=rs, physics_prior=legacy_priors[eid][c_idx], seed=int(mp * 100))
            obs_vs.append(cal_ens3.transform(_ens3_raw(sq[None])[0])[0, 3])
        obs_u = np.std(np.stack(obs_vs, axis=0), axis=0)
        wx_vs = []
        for du in (-2.5, 0.0, 2.5):
            pw = rothermel_matched_rollout_ensemble(ev, c, n_members=4, wind_u_shift_ms=du, wind_err_uv_std_ms=0.0, wind_dir_jitter_deg=0.0, wind_temporal_rw_std_ms=0.0, moisture_rel_std=0.0, fuel_load_rel_std=0.0, spread_mult_rel_std=0.0, ign_time_jitter_min=0.0, obs_state_jitter=False, substeps_fixed=2)
            wx_vs.append(pw["new_affected_6"])
        scen_u = np.std(np.stack(wx_vs, axis=0), axis=0)
        unc_4way[eid] = {
            "split": ev.split,
            "regime": ev.regime,
            "aleatoric_mean": round(float(aleat.mean()), 5),
            "epistemic_model_mean": round(float(epist.mean()), 5),
            "observation_mean": round(float(obs_u.mean()), 5),
            "scenario_weather_mean": round(float(scen_u.mean()), 5),
        }

    # ---------------- [5/6] FIXED SENSITIVITY SWEEPS (BOTH WEATHER INPUT & PHYSICS!) ---------------- #
    print("[5/6] Running FIXED sensitivity sweeps (wind speed, wind dir, spread, moisture, delay, missing, init, comms)...")

    def _eval_sens_track2b(label: str, **kw) -> float:
        ts_s = time.perf_counter()
        bs = []
        for eid in ev_ids:
            ev = by_id[eid]
            ps = []
            for c in CHECKPOINTS:
                pr = rothermel_matched_rollout_ensemble(ev, c, n_members=6, use_true_weather=False, substeps_fixed=2, **kw)
                ps.append(np.stack([pr["burning_now"], pr["affected_now"], pr["new_affected_3"], pr["new_affected_6"]], axis=0))
            bs.append(float(np.mean((enforce_consistency_4(np.stack(ps, axis=0), ev.landscape["non_burnable"]) - y_by_ev[eid]) ** 2)))
        val = round(float(np.mean(bs)), 5)
        print(f"      sens T2b {label:12s}: B={val:.5f} ({time.perf_counter()-ts_s:.1f}s)")
        return val

    def _eval_sens_track3_fixed_wx(w_dir: float = 0.0, w_spd: float = 1.0, w_ubias: float = 0.0, delay: float = 0.0, miss: float = 0.0) -> float:
        """Perturb BOTH ev.weather_forecast in sequence tensor AND physics prior channels (fixes Phase 5 sens_wx bug!)."""
        ts_s = time.perf_counter()
        bs = []
        for eid in ev_ids:
            ev = by_id[eid]
            orig_wx = ev.weather_forecast
            pert_wx = make_perturbed_weather(ev, speed_mult=w_spd, dir_shift_deg=w_dir, u_bias=w_ubias)
            try:
                ev.weather_forecast = pert_wx
                sqs = []
                for c in CHECKPOINTS:
                    pr = fast_physics_prior_rollout(ev, c, use_true_weather=False, n_members=4, wx_perturb_std=0.0)
                    sq, _, _ = build_causal_sequence_tensor(ev, c, extra_missing_prob=miss, extra_delay_min=delay, physics_prior=pr, seed=int(miss * 100))
                    sqs.append(sq)
            finally:
                ev.weather_forecast = orig_wx
            pm = enforce_consistency_4(cal_ens3.transform(_ens3_raw(np.stack(sqs, axis=0))[0]), ev.landscape["non_burnable"])
            bs.append(float(np.mean((pm - y_by_ev[eid]) ** 2)))
        val = round(float(np.mean(bs)), 5)
        print(f"      sens T3 (dir={w_dir},u={w_ubias},dl={delay},mp={miss}): B={val:.5f} ({time.perf_counter()-ts_s:.1f}s)")
        return val

    sens_fixed = {
        "track3_wind_speed_bias_FIXED": {
            "u_bias_0ms": _eval_sens_track3_fixed_wx(w_ubias=0.0),
            "u_bias_2ms": _eval_sens_track3_fixed_wx(w_ubias=2.0),
            "u_bias_4ms": _eval_sens_track3_fixed_wx(w_ubias=4.0),
            "u_bias_6ms": _eval_sens_track3_fixed_wx(w_ubias=6.0),
        },
        "track3_wind_direction_FIXED": {
            "dir_0deg": _eval_sens_track3_fixed_wx(w_dir=0.0),
            "dir_45deg": _eval_sens_track3_fixed_wx(w_dir=45.0),
            "dir_90deg": _eval_sens_track3_fixed_wx(w_dir=90.0),
            "dir_180deg": _eval_sens_track3_fixed_wx(w_dir=180.0),
        },
        "track3_obs_missingness": {
            "miss_0pct": _eval_sens_track3_fixed_wx(miss=0.0),
            "miss_30pct": _eval_sens_track3_fixed_wx(miss=0.30),
            "miss_60pct": _eval_sens_track3_fixed_wx(miss=0.60),
            "miss_80pct": _eval_sens_track3_fixed_wx(miss=0.80),
        },
        "track3_obs_delay_and_comms_latency": {
            "delay_0min": _eval_sens_track3_fixed_wx(delay=0.0),
            "delay_20min": _eval_sens_track3_fixed_wx(delay=20.0),
            "delay_40min": _eval_sens_track3_fixed_wx(delay=40.0),
            "delay_60min": _eval_sens_track3_fixed_wx(delay=60.0),
        },
        "track2b_spread_rate_pert": {
            "spread_0.7x": _eval_sens_track2b("s07", spread_mult_mean=0.70),
            "spread_1.0x": _eval_sens_track2b("s10", spread_mult_mean=1.00),
            "spread_1.3x": _eval_sens_track2b("s13", spread_mult_mean=1.30),
        },
        "track2b_wind_direction": {
            "dir_0deg": _eval_sens_track2b("d0", wind_dir_shift_deg=0.0),
            "dir_45deg": _eval_sens_track2b("d45", wind_dir_shift_deg=45.0),
            "dir_90deg": _eval_sens_track2b("d90", wind_dir_shift_deg=90.0),
            "dir_180deg": _eval_sens_track2b("d180", wind_dir_shift_deg=180.0),
        },
        "track2b_wind_speed_bias": {
            "u_bias_0ms": _eval_sens_track2b("u0", wind_u_shift_ms=0.0),
            "u_bias_2ms": _eval_sens_track2b("u2", wind_u_shift_ms=2.0),
            "u_bias_4ms": _eval_sens_track2b("u4", wind_u_shift_ms=4.0),
            "u_bias_6ms": _eval_sens_track2b("u6", wind_u_shift_ms=6.0),
        },
        "track2b_fuel_moisture": {
            "moist_minus_0.04": _eval_sens_track2b("mm4", moisture_add=-0.04),
            "moist_0.00": _eval_sens_track2b("m0", moisture_add=0.0),
            "moist_plus_0.05": _eval_sens_track2b("mp5", moisture_add=0.05),
            "moist_plus_0.10": _eval_sens_track2b("mp10", moisture_add=0.10),
        },
        "track2b_initial_state_uncertainty": {
            "ign_jitter_0m": _eval_sens_track2b("ig0", ign_time_jitter_min=0.0, obs_state_jitter=False),
            "ign_jitter_15m": _eval_sens_track2b("ig15", ign_time_jitter_min=15.0, obs_state_jitter=True),
            "ign_jitter_30m": _eval_sens_track2b("ig30", ign_time_jitter_min=30.0, obs_state_jitter=True),
        },
    }
    print("    Fixed Track3 wind bias:", sens_fixed["track3_wind_speed_bias_FIXED"])
    print("    Fixed Track3 wind dir :", sens_fixed["track3_wind_direction_FIXED"])
    print("    Track2b moisture      :", sens_fixed["track2b_fuel_moisture"])

    # ---------------- [6/6] SAVE ARTIFACTS, COMPACT CSV LEDGERS & CACHE ---------------- #
    print("[6/6] Saving Phase 5.1 reliability & physics metrics, CSV ledgers & posterior cache...")
    # Compact cache of predictions on val/eval/stress for downstream VOI & plotting (tiny ~1-2 MB npz? Wait — skip .npz binary in Git, save tiny JSON summaries!)
    per_ev_plh = []
    for eid in eval_stress_ids:
        ev = by_id[eid]
        row = {"event_id": eid, "split": ev.split, "regime": ev.regime, "shift_mag_deg": ev.meta["shift_mag_deg"]}
        for tn in ("track1_authoritative_m2_fcst", "track2a_legacy_fast_planner", "track2b_rothermel_ens24", "track2c_rothermel_obs_assim", "track3_convlstm_ens3", "track4_hybrid_global", "track4_hybrid_perhead"):
            row[f"brier_{tn}"] = round(float(np.mean((tracks[tn][eid] - y_by_ev[eid]) ** 2)), 5)
        cands = [(k, row[f"brier_{k}"]) for k in ("track1_authoritative_m2_fcst", "track2b_rothermel_ens24", "track2c_rothermel_obs_assim", "track3_convlstm_ens3", "track4_hybrid_perhead")]
        row["winner"] = min(cands, key=lambda kv: kv[1])[0]
        per_ev_plh.append(row)
    pd.DataFrame(per_ev_plh).to_csv(METRIC_DIR / "physics_learning_4track_per_event.csv", index=False)
    pd.DataFrame(ppc_per_event_all["all_sources_m24"]).to_csv(METRIC_DIR / "ppc_per_event_m24.csv", index=False)
    pd.DataFrame(ppc_per_event_all["all_sources_calibrated_m24"]).to_csv(METRIC_DIR / "ppc_per_event_calibrated_m24.csv", index=False)

    # Save val-vs-eval summary table (clean compact JSON!)
    def _compact_track_summary(d: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            out[k] = {
                "macro_all_4head_brier": v["macro_all_4head_brier"],
                "macro_all_4head_brier_ci95": v["macro_all_4head_brier_ci95"],
                "heads": {t: v["aggregate"][t] for t in TARGETS},
            }
        return out

    result = {
        "schema": "kairos_phase5_1_reliability_and_physics_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "simulated",
        "evidence_label": "SIMULATED EVIDENCE ONLY",
        "device": f"cpu (torch {torch.__version__})",
        "rothermel_vector_parity": parity,
        "phase5_checkpoints_verified": ck_verified,
        "train_prevalence_rates": {TARGETS[i]: round(float(prev_rates[i]), 5) for i in range(4)},
        "runtime_and_memory": t_track,
        "hybrid_selection_val_only": {
            "global_alpha_dl_vs_track2c": best_g_alpha,
            "global_val_brier": round(best_g_brier, 5),
            "val_grid_curve": val_grid_curve,
            "per_head_alpha_dl_vs_track2c": per_head_alphas,
            "track3_vs_track1_m2_alpha_dl": best_t1_alpha,
            "track3_vs_track1_val_brier": round(best_t1_brier, 5),
        },
        "eval_tracks_n8": _compact_track_summary(eval_metrics),
        "stress_tracks_n4": _compact_track_summary(stress_metrics),
        "paired_crn_deltas_eval_n8": paired_deltas,
        "horizon_brier_eval_n8": horizon_brier,
        "distance_from_ignition_brier_eval_n8": dist_breakdown,
        "regime_brier_eval_n8": regime_breakdown,
        "wind_shift_brier_eval_stress": shift_breakdown,
        "arrival_error_compare": arr_error_compare,
        "calibration_reliability_curves_eval_n8": rel_curves,
        "ppc_variance_source_ablation": ppc_ablation,
        "ppc_per_event_all_sources_m24": ppc_per_event_all["all_sources_m24"],
        "ppc_per_event_calibrated_m24": ppc_per_event_all["all_sources_calibrated_m24"],
        "conformal_repair_suite": conformal_suite,
        "binary_conformal_new6": {
            "legacy_pooled_pixel_eval": bin_conf_legacy_ev,
            "event_level_fnr_eval": bin_conf_evfnr_ev,
            "event_level_fnr_stress": bin_conf_evfnr_st,
        },
        "uncertainty_decomposition_4way_all12": unc_4way,
        "sensitivity_fixed": sens_fixed,
        "per_event_4track_ledger": per_ev_plh,
        "total_elapsed_sec": round(time.perf_counter() - t0_all, 2),
    }
    out_json = METRIC_DIR / "reliability_and_physics.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0_all:.1f}s -> {out_json} ({out_json.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
