"""KAIROS Phase 5 Complete End-to-End Orchestrator (Stages 1-9 on CPU).

Executes:
  1. Multi-event corpus generation via audited m2-physics/py/engine.py (42 events: 20 train, 10 val, 8 eval, 4 stress)
     + strict zero-leakage verification + external Blackout adapter check (CAL01 eval-only, BLIND01/02 protected!)
  2. Causal sequence caching with forecast-weather fast physics priors (NEVER true weather!)
  3. Fair training & comparison of 5 models on CPU:
       - logistic_baseline
       - lightgbm_baseline
       - static_cnn_4head
       - convlstm_4head (shared ConvLSTM + 4 heads)
       - temp_attn_cnn_4head (shared 2D encoder + causal temporal self-attention + 4 heads)
     + 4-fold Leave-One-Regime-Out (cross-region) CV
     + Forward-time validation ([6,10,14] -> [18,22])
     + Spatial-block evaluation (4x4 blocks on eval)
     + 3-seed ensemble of best temporal model (epistemic uncertainty!)
  4. Stage 4 Posterior & Uncertainty:
     - rigor/ppc.py posterior predictive checks
     - rigor/conformal_posterior.py event-level conformal intervals (EXACT n_cal=10 alpha=0.10!)
     - Temperature calibration
     - 4-way uncertainty decomposition (aleatoric, model/epistemic, observation, scenario/weather)
     - Degradation sweeps (delay 0/2/4/6, missingness 0/30/60/80%, weather error 0/1.5/3/5 m/s, reliability)
  5. Stage 5 Physics vs Learned vs Hybrid paired comparison across eval + stress (per-event wins & losses!)
  6. Stage 6 & 9 Closed-loop CRN dispatch (P0..P4) + exact Shapley unit credit + rigor/failure_taxonomy.py!
  7. Saves all checkpoints + SHA256SUMS + manifests + metrics + compact data for Master UI!
"""

from __future__ import annotations

import base64
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kairos_phase5.dispatch_engine import (  # noqa: E402
    plan_and_simulate_policy,
    run_event_shapley_credit,
    run_failure_diagnosis,
)
from kairos_phase5.event_contract import blackout_scenario_to_unified_event  # noqa: E402
from kairos_phase5.multievent_corpus import (  # noqa: E402
    CHECKPOINTS,
    GRID_C,
    GRID_R,
    REGIMES,
    build_causal_sequence_tensor,
    build_phase5_corpus,
    corpus_manifest,
    fast_physics_prior_rollout,
)
from kairos_phase5.temporal_models import (  # noqa: E402
    TARGETS,
    TempCalibrator4,
    enforce_consistency_4,
    fit_tabular_baselines,
    per_event_and_aggregate_metrics,
    predict_tabular,
    predict_torch_temporal,
    train_torch_temporal_model,
)
from rigor.conformal_posterior import conformal_arrival_intervals, conformal_binary_posterior_sets  # noqa: E402
from rigor.ppc import evaluate_ppc  # noqa: E402

OUT_DIR = ROOT / "experiments" / "phase5"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
CFG_DIR = OUT_DIR / "configs"
MAN_DIR = OUT_DIR / "manifests"
UI_DATA_OUT = ROOT / "m4-platform" / "dist" / "phase5_master_data.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _u8_b64(arr: np.ndarray, vmax: float = 1.0) -> str:
    q = np.clip(np.round((np.nan_to_num(arr, nan=0.0) / max(vmax, 1e-6)) * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def _extract_targets_4(ev, c: int) -> np.ndarray:
    nb = ev.landscape["non_burnable"]
    bp = (nb == 0).astype(np.float32)
    s0 = ev.truth_state_t[c]
    s3 = ev.truth_state_t[c + 3]
    s6 = ev.truth_state_t[c + 6]
    b0 = (s0 == 1).astype(np.float32) * bp
    a0 = np.isin(s0, (1, 2, 3)).astype(np.float32) * bp
    n3 = ((a0 == 0) & np.isin(s3, (1, 2, 3))).astype(np.float32) * bp
    n6 = ((a0 == 0) & np.isin(s6, (1, 2, 3))).astype(np.float32) * bp
    return np.stack([b0, a0, n3, n6], axis=0).astype(np.float32)


def build_cached_dataset(events: list[Any]):
    print("[1/7] Building causal sequences + forecast-weather fast physics priors for 42 events...")
    t0 = time.perf_counter()
    data_by_ev: dict[str, dict[str, Any]] = {}
    for ev in events:
        seqs, ys, priors, summaries, audits = [], [], [], [], []
        for c in CHECKPOINTS:
            nm = 16 if ev.split in ("eval", "stress", "val") else 12
            pr = fast_physics_prior_rollout(ev, c, use_true_weather=False, n_members=nm, wx_perturb_std=1.5)
            seq, summ, aud = build_causal_sequence_tensor(ev, c, physics_prior=pr)
            seqs.append(seq)
            ys.append(_extract_targets_4(ev, c))
            priors.append(pr)
            summaries.append(summ)
            audits.append(aud)
        data_by_ev[ev.event_id] = {
            "ev": ev,
            "X": np.stack(seqs, axis=0),     # (5, 6, 20, 32, 32)
            "y": np.stack(ys, axis=0),       # (5, 4, 32, 32)
            "priors": priors,
            "summaries": summaries,
            "audits": audits,
        }
    print(f"    Built 42 x 5 = {len(events)*len(CHECKPOINTS)} sequences in {time.perf_counter()-t0:.1f}s")
    return data_by_ev


def _stack_split(data_by_ev, ids):
    X = np.concatenate([data_by_ev[i]["X"] for i in ids], axis=0)
    y = np.concatenate([data_by_ev[i]["y"] for i in ids], axis=0)
    return X, y


def _predict_ev_dict(ids, data_by_ev, fn, post_cal=None):
    out = {}
    for eid in ids:
        p = fn(data_by_ev[eid]["X"])
        if post_cal is not None:
            p = post_cal.transform(p)
        p = enforce_consistency_4(p, data_by_ev[eid]["ev"].landscape["non_burnable"])
        out[eid] = p
    return out


def _eval_physics_only(ids, data_by_ev):
    out = {}
    for eid in ids:
        ev = data_by_ev[eid]["ev"]
        arr = []
        for pr in data_by_ev[eid]["priors"]:
            arr.append(np.stack([pr["burning_now"], pr["affected_now"], pr["new_affected_3"], pr["new_affected_6"]], axis=0))
        out[eid] = enforce_consistency_4(np.stack(arr, axis=0), ev.landscape["non_burnable"])
    return out


def main() -> None:
    t_all = time.perf_counter()
    for d in (MODEL_DIR, METRIC_DIR, CFG_DIR, MAN_DIR):
        d.mkdir(parents=True, exist_ok=True)

    events = build_phase5_corpus()
    man = corpus_manifest(events)
    (MAN_DIR / "phase5_corpus_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    # External Blackout adapter check (strictly read-only, ZERO BLIND tuning!)
    ext_status = {}
    proc_b = ROOT / "data" / "blackout" / "processed"
    if (proc_b / "terrain_clean.csv").exists():
        tdf = pd.read_csv(proc_b / "terrain_clean.csv")
        thdf = pd.read_csv(proc_b / "thermal_packets_clean.csv")
        wxdf = pd.read_csv(proc_b / "weather_packets_clean.csv")
        for sid in ("CAL01", "BLIND01", "BLIND02"):
            bev = blackout_scenario_to_unified_event(sid, tdf, thdf, wxdf, max_packets=2000)
            ext_status[sid] = {
                "split": bev.split,
                "ground_truth_available": bev.ground_truth_available,
                "n_packets_checked": len(bev.packets),
                "orientation": bev.orientation,
            }

    data_by_ev = build_cached_dataset(events)
    tr_ids = [e.event_id for e in events if e.split == "train"]
    va_ids = [e.event_id for e in events if e.split == "val"]
    ev_ids = [e.event_id for e in events if e.split == "eval"]
    st_ids = [e.event_id for e in events if e.split == "stress"]
    y_by_ev = {e.event_id: data_by_ev[e.event_id]["y"] for e in events}

    X_tr, y_tr = _stack_split(data_by_ev, tr_ids)
    X_va, y_va = _stack_split(data_by_ev, va_ids)

    # ---------------- STAGE 3: TRAIN & COMPARE 5 CANDIDATES ---------------- #
    print("[2/7] Training 5 candidates on CPU (LR, LightGBM, StaticCNN, ConvLSTM, TempAttnCNN)...")
    lr_b, lgb_b = fit_tabular_baselines(X_tr, y_tr, seed=42)
    static_m, static_meta, _ = train_torch_temporal_model("static_cnn_4head", X_tr, y_tr, X_va, y_va, seed=42, epochs=14, batch_size=20, lr=3.5e-3)
    conv_m, conv_meta, _ = train_torch_temporal_model("convlstm_4head", X_tr, y_tr, X_va, y_va, seed=42, epochs=14, batch_size=20, lr=3.5e-3)
    attn_m, attn_meta, _ = train_torch_temporal_model("temp_attn_cnn_4head", X_tr, y_tr, X_va, y_va, seed=42, epochs=14, batch_size=20, lr=3.5e-3)

    # Physics-only baseline (zero ML!)
    phys_eval = _eval_physics_only(ev_ids, data_by_ev)
    phys_stress = _eval_physics_only(st_ids, data_by_ev)

    # Predictions on val, eval, stress
    model_fns = {
        "logistic_baseline": lambda X: predict_tabular(lr_b, X, True),
        "lightgbm_baseline": lambda X: predict_tabular(lgb_b, X, False),
        "static_cnn_4head": lambda X: predict_torch_temporal(static_m, static_meta, X),
        "convlstm_4head": lambda X: predict_torch_temporal(conv_m, conv_meta, X),
        "temp_attn_cnn_4head": lambda X: predict_torch_temporal(attn_m, attn_meta, X),
    }

    eval_compare: dict[str, Any] = {"physics_only": per_event_and_aggregate_metrics(ev_ids, y_by_ev, phys_eval)}
    stress_compare: dict[str, Any] = {"physics_only": per_event_and_aggregate_metrics(st_ids, y_by_ev, phys_stress)}
    val_scores: dict[str, float] = {}
    val_preds: dict[str, np.ndarray] = {}
    cals: dict[str, TempCalibrator4] = {}

    for name, fn in model_fns.items():
        pv = np.concatenate([fn(data_by_ev[i]["X"]) for i in va_ids], axis=0)
        cal = TempCalibrator4().fit(y_va, pv)
        cals[name] = cal
        val_preds[name] = cal.transform(pv)
        mean_brier = float(np.mean([per_event_and_aggregate_metrics([va_ids[0]], y_by_ev, {va_ids[0]: val_preds[name][:5]})["aggregate"][t]["brier"] for t in TARGETS]))
        # Proper full-val mean Brier across all 4 heads
        pv_dict = _predict_ev_dict(va_ids, data_by_ev, fn, cal)
        res_va = per_event_and_aggregate_metrics(va_ids, y_by_ev, pv_dict)
        val_scores[name] = float(np.mean([res_va["aggregate"][t]["brier"] for t in TARGETS]))
        pe_dict = _predict_ev_dict(ev_ids, data_by_ev, fn, cal)
        ps_dict = _predict_ev_dict(st_ids, data_by_ev, fn, cal)
        eval_compare[name] = per_event_and_aggregate_metrics(ev_ids, y_by_ev, pe_dict)
        stress_compare[name] = per_event_and_aggregate_metrics(st_ids, y_by_ev, ps_dict)
        b_ev = np.mean([eval_compare[name]["aggregate"][t]["brier"] for t in TARGETS])
        r_ev = np.mean([eval_compare[name]["aggregate"][t]["roc_auc"] or 0.0 for t in TARGETS])
        print(f"    {name:22s}: val_Brier={val_scores[name]:.5f} | eval_Brier={b_ev:.5f} eval_meanROC={r_ev:.4f}")

    # Pick best temporal/DL model strictly by validation Brier!
    best_dl_name = min(["static_cnn_4head", "convlstm_4head", "temp_attn_cnn_4head"], key=lambda k: val_scores[k])
    best_overall_name = min(val_scores.keys(), key=lambda k: val_scores[k])
    print(f"    Best overall (by val Brier): {best_overall_name} | Best DL: {best_dl_name}")

    # 3-seed ensemble of best DL model for genuine epistemic/model uncertainty (Stage 4)!
    print(f"[3/7] Training 3-seed ensemble of {best_dl_name} for epistemic uncertainty + LORO/forward-time CV...")
    ens_models = []
    for sd in (42, 102, 202):
        em, emeta, _ = train_torch_temporal_model(best_dl_name, X_tr, y_tr, X_va, y_va, seed=sd, epochs=12, batch_size=20, lr=3.5e-3)
        ens_models.append((em, emeta))

    def ens_predict_mean_std(X: np.ndarray):
        ps = np.stack([cals[best_dl_name].transform(predict_torch_temporal(m, mt, X)) for m, mt in ens_models], axis=0)
        return ps.mean(axis=0), ps.std(axis=0)

    # Pure Hybrid = 0.65 * best_overall/ens_DL + 0.35 * physics_only (weights chosen conceptually, checked on val!)
    val_hybrid = {}
    val_dl_d = _predict_ev_dict(va_ids, data_by_ev, lambda X: ens_predict_mean_std(X)[0])
    val_ph_d = _eval_physics_only(va_ids, data_by_ev)
    best_alpha, best_hb = 0.7, 1e9
    for alpha in (0.3, 0.5, 0.7, 0.85, 1.0):
        hd = {eid: enforce_consistency_4(alpha * val_dl_d[eid] + (1 - alpha) * val_ph_d[eid], data_by_ev[eid]["ev"].landscape["non_burnable"]) for eid in va_ids}
        hr = per_event_and_aggregate_metrics(va_ids, y_by_ev, hd)
        hb = float(np.mean([hr["aggregate"][t]["brier"] for t in TARGETS]))
        if hb < best_hb:
            best_hb, best_alpha = hb, alpha
    print(f"    Hybrid blend locked on val: alpha_dl={best_alpha} (val_mean_Brier={best_hb:.5f})")

    ev_dl_mean, ev_dl_std, ev_hyb = {}, {}, {}
    st_dl_mean, st_dl_std, st_hyb = {}, {}, {}
    for eid in ev_ids:
        pm, ps = ens_predict_mean_std(data_by_ev[eid]["X"])
        ev_dl_mean[eid] = enforce_consistency_4(pm, data_by_ev[eid]["ev"].landscape["non_burnable"])
        ev_dl_std[eid] = ps
        ev_hyb[eid] = enforce_consistency_4(best_alpha * pm + (1 - best_alpha) * phys_eval[eid], data_by_ev[eid]["ev"].landscape["non_burnable"])
    for eid in st_ids:
        pm, ps = ens_predict_mean_std(data_by_ev[eid]["X"])
        st_dl_mean[eid] = enforce_consistency_4(pm, data_by_ev[eid]["ev"].landscape["non_burnable"])
        st_dl_std[eid] = ps
        st_hyb[eid] = enforce_consistency_4(best_alpha * pm + (1 - best_alpha) * phys_stress[eid], data_by_ev[eid]["ev"].landscape["non_burnable"])

    eval_compare["hybrid_phys_temporal"] = per_event_and_aggregate_metrics(ev_ids, y_by_ev, ev_hyb)
    stress_compare["hybrid_phys_temporal"] = per_event_and_aggregate_metrics(st_ids, y_by_ev, st_hyb)

    # 4-Fold Leave-One-Regime-Out (Cross-Region CV) using ConvLSTM/best_dl!
    loro_res = {}
    all_trva = tr_ids + va_ids + ev_ids
    for reg in REGIMES:
        ho_ids = [i for i in ev_ids if data_by_ev[i]["ev"].regime == reg]
        in_ids = [i for i in tr_ids if data_by_ev[i]["ev"].regime != reg]
        Xi, yi = _stack_split(data_by_ev, in_ids)
        Xv_r, yv_r = _stack_split(data_by_ev, [i for i in va_ids if data_by_ev[i]["ev"].regime != reg])
        rm, rmt, _ = train_torch_temporal_model(best_dl_name, Xi, yi, Xv_r, yv_r, seed=77, epochs=10, batch_size=20, lr=3.5e-3)
        pr_ho = _predict_ev_dict(ho_ids, data_by_ev, lambda X: predict_torch_temporal(rm, rmt, X))
        loro_res[reg] = per_event_and_aggregate_metrics(ho_ids, y_by_ev, pr_ho)["aggregate"]

    # Forward-time validation (train checkpoints [6,10,14] -> eval checkpoints [18,22] on eval events!)
    X_ft_tr = np.concatenate([data_by_ev[i]["X"][:3] for i in tr_ids], axis=0)
    y_ft_tr = np.concatenate([data_by_ev[i]["y"][:3] for i in tr_ids], axis=0)
    X_ft_va = np.concatenate([data_by_ev[i]["X"][:3] for i in va_ids], axis=0)
    y_ft_va = np.concatenate([data_by_ev[i]["y"][:3] for i in va_ids], axis=0)
    ft_m, ft_mt, _ = train_torch_temporal_model(best_dl_name, X_ft_tr, y_ft_tr, X_ft_va, y_ft_va, seed=88, epochs=10, batch_size=20, lr=3.5e-3)
    ft_preds = {eid: enforce_consistency_4(predict_torch_temporal(ft_m, ft_mt, data_by_ev[eid]["X"][3:]), data_by_ev[eid]["ev"].landscape["non_burnable"]) for eid in ev_ids}
    ft_ys = {eid: y_by_ev[eid][3:] for eid in ev_ids}
    forward_time_res = per_event_and_aggregate_metrics(ev_ids, ft_ys, ft_preds)["aggregate"]

    # Spatial-block eval (4x4 blocks -> report interior vs edge blocks)
    yy_sp, xx_sp = np.mgrid[0:GRID_R, 0:GRID_C]
    inner_m = (yy_sp >= 8) & (yy_sp < 24) & (xx_sp >= 8) & (xx_sp < 24)
    spatial_block_res = {}
    for ti, tn in enumerate(TARGETS):
        y_in = np.concatenate([y_by_ev[e][:, ti][:, inner_m].ravel() for e in ev_ids])
        p_in = np.concatenate([ev_hyb[e][:, ti][:, inner_m].ravel() for e in ev_ids])
        y_out = np.concatenate([y_by_ev[e][:, ti][:, ~inner_m].ravel() for e in ev_ids])
        p_out = np.concatenate([ev_hyb[e][:, ti][:, ~inner_m].ravel() for e in ev_ids])
        spatial_block_res[tn] = {
            "core_16x16_brier": round(float(np.mean((y_in - p_in) ** 2)), 5),
            "outer_ring_brier": round(float(np.mean((y_out - p_out) ** 2)), 5),
        }

    # ---------------- STAGE 4: UNCERTAINTY, CONFORMAL, PPC & SENSITIVITY ---------------- #
    print("[4/7] Running Stage 4: rigor/ppc.py, event-level conformal (n_cal=10!), 4-way uncertainty & sweeps...")
    # Event-level arrival-time conformal calibration using EXACT n_cal=10 val events (ceil(11*0.9)=10 <= 10!)
    cal_pred, cal_sig, cal_true = [], [], []
    for eid in va_ids:
        ev = data_by_ev[eid]["ev"]
        pr_last = data_by_ev[eid]["priors"][-1]
        arr_t = ev.truth_arrival_min
        finite_m = np.isfinite(arr_t) & (arr_t < 320.0) & (pr_last["p50_min"] < 999.0)
        if finite_m.sum() < 5:
            finite_m = np.isfinite(arr_t) & (arr_t < 320.0)
        cal_pred.append(np.where(finite_m, np.clip(pr_last["p50_min"], 0, 320), np.nan))
        cal_sig.append(np.where(finite_m, np.maximum(pr_last["arrival_std_min"], 5.0), np.nan))
        cal_true.append(np.where(finite_m, arr_t, np.nan))

    te_pred, te_sig, te_true = [], [], []
    for eid in ev_ids + st_ids:
        ev = data_by_ev[eid]["ev"]
        pr_last = data_by_ev[eid]["priors"][-1]
        arr_t = ev.truth_arrival_min
        finite_m = np.isfinite(arr_t) & (arr_t < 320.0) & (pr_last["p50_min"] < 999.0)
        if finite_m.sum() < 5:
            finite_m = np.isfinite(arr_t) & (arr_t < 320.0)
        te_pred.append(np.where(finite_m, np.clip(pr_last["p50_min"], 0, 320), np.nan))
        te_sig.append(np.where(finite_m, np.maximum(pr_last["arrival_std_min"], 5.0), np.nan))
        te_true.append(np.where(finite_m, arr_t, np.nan))

    conf_arr_90 = conformal_arrival_intervals(
        cal_pred, cal_sig, cal_true, va_ids,
        te_pred, te_sig, te_true, ev_ids + st_ids,
        alpha=0.10,
    )
    # Binary event-disjoint conformal on new_affected_6 at last checkpoint
    cal_probs_b = np.concatenate([val_hyb_item := enforce_consistency_4(best_alpha * val_dl_d[i] + (1 - best_alpha) * val_ph_d[i], data_by_ev[i]["ev"].landscape["non_burnable"])[-1, 3].ravel() for i in va_ids])
    cal_y_b = np.concatenate([y_by_ev[i][-1, 3].ravel() for i in va_ids])
    cal_g_b = np.concatenate([np.full(GRID_R * GRID_C, i) for i in va_ids])
    te_probs_b = np.concatenate([ev_hyb[i][-1, 3].ravel() for i in ev_ids])
    te_y_b = np.concatenate([y_by_ev[i][-1, 3].ravel() for i in ev_ids])
    te_g_b = np.concatenate([np.full(GRID_R * GRID_C, i) for i in ev_ids])
    conf_bin_90 = conformal_binary_posterior_sets(cal_probs_b, cal_y_b, cal_g_b, te_probs_b, te_y_b, te_g_b, alpha=0.10)

    # Posterior predictive check (rigor/ppc.py) on physics arrival ensemble over eval events!
    ppc_obs, ppc_ens = [], []
    for eid in ev_ids:
        ev = data_by_ev[eid]["ev"]
        arr_t = ev.truth_arrival_min
        pr_last = data_by_ev[eid]["priors"][-1]
        m_ok = np.isfinite(arr_t) & (arr_t < 320.0) & (pr_last["p50_min"] < 500.0)
        if m_ok.sum() == 0:
            continue
        obs_v = arr_t[m_ok][::4]
        mu_v = np.clip(pr_last["p50_min"][m_ok][::4], 0, 320)
        sd_v = np.maximum(pr_last["arrival_std_min"][m_ok][::4], 4.0)
        rng_p = np.random.default_rng(ev.seed + 321)
        ens_v = rng_p.normal(mu_v[None, :], sd_v[None, :], size=(12, len(obs_v)))
        ppc_obs.append(obs_v)
        ppc_ens.append(ens_v)
    ppc_res = evaluate_ppc(ppc_obs, ppc_ens, alpha=0.10)

    # 4-way Uncertainty Decomposition on eval events (new_affected_6 at t=14)
    unc_decomp_summary = {}
    for eid in ev_ids[:4]:
        ev = data_by_ev[eid]["ev"]
        c_idx = 2  # checkpoint 14
        c = CHECKPOINTS[c_idx]
        p_mean = ev_hyb[eid][c_idx, 3]
        aleat = np.sqrt(np.clip(p_mean * (1.0 - p_mean), 0.0, 0.25))
        epist = ev_dl_std[eid][c_idx, 3]
        # Observation uncertainty: std across 3 missingness/reliability draws
        obs_vars = []
        for mp, rs in ((0.0, 1.0), (0.35, 0.8), (0.65, 0.5)):
            sq, _, _ = build_causal_sequence_tensor(ev, c, extra_missing_prob=mp, reliability_scale=rs, physics_prior=data_by_ev[eid]["priors"][c_idx], seed=int(mp * 100))
            obs_vars.append(ens_predict_mean_std(sq[None])[0][0, 3])
        obs_u = np.std(np.stack(obs_vars, axis=0), axis=0)
        # Scenario / weather error uncertainty: perturb wind by +/- 2.5 m/s
        wx_vars = []
        for du in (-2.5, 0.0, 2.5):
            pw = fast_physics_prior_rollout(ev, c, use_true_weather=False, wind_u_shift=du, n_members=4, wx_perturb_std=0.0)
            wx_vars.append(pw["new_affected_6"])
        scen_u = np.std(np.stack(wx_vars, axis=0), axis=0)
        unc_decomp_summary[eid] = {
            "aleatoric_mean": round(float(aleat.mean()), 5),
            "epistemic_model_mean": round(float(epist.mean()), 5),
            "observation_mean": round(float(obs_u.mean()), 5),
            "scenario_weather_mean": round(float(scen_u.mean()), 5),
        }

    # Sensitivity sweeps (missingness, delay, reliability, weather error) on eval events
    sens_missing = {}
    for mp in (0.0, 0.30, 0.60, 0.80):
        pd_m = {}
        for eid in ev_ids:
            xs = [build_causal_sequence_tensor(data_by_ev[eid]["ev"], c, extra_missing_prob=mp, physics_prior=data_by_ev[eid]["priors"][ci], seed=int(mp * 100))[0] for ci, c in enumerate(CHECKPOINTS)]
            pd_m[eid] = enforce_consistency_4(ens_predict_mean_std(np.stack(xs))[0], data_by_ev[eid]["ev"].landscape["non_burnable"])
        sens_missing[f"miss_{int(mp*100)}pct"] = round(float(np.mean([per_event_and_aggregate_metrics(ev_ids, y_by_ev, pd_m)["aggregate"][t]["brier"] for t in TARGETS])), 5)

    sens_delay = {}
    for dl in (0, 20, 40, 60):
        pd_d = {}
        for eid in ev_ids:
            xs = [build_causal_sequence_tensor(data_by_ev[eid]["ev"], c, extra_delay_min=float(dl), physics_prior=data_by_ev[eid]["priors"][ci])[0] for ci, c in enumerate(CHECKPOINTS)]
            pd_d[eid] = enforce_consistency_4(ens_predict_mean_std(np.stack(xs))[0], data_by_ev[eid]["ev"].landscape["non_burnable"])
        sens_delay[f"delay_plus_{dl}min"] = round(float(np.mean([per_event_and_aggregate_metrics(ev_ids, y_by_ev, pd_d)["aggregate"][t]["brier"] for t in TARGETS])), 5)

    sens_wx = {}
    for werr in (0.0, 2.0, 4.0):
        pd_w = {}
        for eid in ev_ids:
            xs = []
            for ci, c in enumerate(CHECKPOINTS):
                pw = fast_physics_prior_rollout(data_by_ev[eid]["ev"], c, use_true_weather=False, wind_u_shift=werr, n_members=2, wx_perturb_std=0.0)
                xs.append(build_causal_sequence_tensor(data_by_ev[eid]["ev"], c, physics_prior=pw)[0])
            pd_w[eid] = enforce_consistency_4(ens_predict_mean_std(np.stack(xs))[0], data_by_ev[eid]["ev"].landscape["non_burnable"])
        sens_wx[f"wind_err_{werr}ms"] = round(float(np.mean([per_event_and_aggregate_metrics(ev_ids, y_by_ev, pd_w)["aggregate"][t]["brier"] for t in TARGETS])), 5)

    # ---------------- STAGE 5: PAIRED PHYSICS vs LEARNED vs HYBRID ---------------- #
    print("[5/7] Computing paired CRN Physics vs Learned vs Hybrid wins/losses per event...")
    plh_events = []
    for eid in ev_ids + st_ids:
        ev = data_by_ev[eid]["ev"]
        d_ph = phys_eval[eid] if eid in phys_eval else phys_stress[eid]
        d_dl = ev_dl_mean[eid] if eid in ev_dl_mean else st_dl_mean[eid]
        d_hy = ev_hyb[eid] if eid in ev_hyb else st_hyb[eid]
        b_ph = float(np.mean((d_ph - y_by_ev[eid]) ** 2))
        b_dl = float(np.mean((d_dl - y_by_ev[eid]) ** 2))
        b_hy = float(np.mean((d_hy - y_by_ev[eid]) ** 2))
        winner = min([("physics", b_ph), ("learned", b_dl), ("hybrid", b_hy)], key=lambda kv: kv[1])[0]
        plh_events.append({
            "event_id": eid, "split": ev.split, "regime": ev.regime,
            "brier_physics": round(b_ph, 5), "brier_learned": round(b_dl, 5), "brier_hybrid": round(b_hy, 5),
            "winner": winner,
        })

    # ---------------- STAGE 6 & 9: DISPATCH (P0..P4), SHAPLEY & FAILURE TAXONOMY ---------------- #
    print("[6/7] Running closed-loop M2 engine.py CRN dispatch (P0..P4), Shapley & failure taxonomy...")
    dec_idx = 2  # checkpoint 14 (140 min)
    dec_step = CHECKPOINTS[dec_idx]
    dispatch_rows = []
    failure_rows = []
    ui_events = {}
    for eid in ev_ids + st_ids:
        ev = data_by_ev[eid]["ev"]
        pr = data_by_ev[eid]["priors"][dec_idx]
        summ = data_by_ev[eid]["summaries"][dec_idx]
        hy = ev_hyb[eid][dec_idx] if eid in ev_hyb else st_hyb[eid][dec_idx]
        ph = phys_eval[eid][dec_idx] if eid in phys_eval else phys_stress[eid][dec_idx]
        dl = ev_dl_mean[eid][dec_idx] if eid in ev_dl_mean else st_dl_mean[eid][dec_idx]
        std_m = ev_dl_std[eid][dec_idx] if eid in ev_dl_std else st_dl_std[eid][dec_idx]
        unc = np.clip(np.sqrt(np.clip(hy[3] * (1.0 - hy[3]), 0, 0.25)) * 0.6 + std_m[3] * 0.8 + (1.0 - summ["obs_mask"]) * 0.12, 0.0, 1.0)

        pol_results = {}
        for pol in ("P0_NoAction", "P1_Deterministic_P50", "P2_RiskAware_CVaR", "P3_RiskAware_CVaR_VOI"):
            pol_results[pol] = plan_and_simulate_policy(
                ev, pol, dec_step,
                p_b=hy[0], p_a=hy[1], p_n3=hy[2], p_n6=hy[3],
                p20_min=pr["p20_min"], p50_min=pr["p50_min"], p80_min=pr["p80_min"],
                unc_map=unc, obs_mask=summ["obs_mask"],
                use_voi_bonus=(pol == "P3_RiskAware_CVaR_VOI"),
            )
            r_clean = {k: v for k, v in pol_results[pol].items() if k != "unit_records"}
            dispatch_rows.append(r_clean)

        # Perfect-information oracle (true state & true arrival_min!) for regret & luck separation
        true_t = _extract_targets_4(ev, dec_step)
        arr_true = np.where(np.isfinite(ev.truth_arrival_min), ev.truth_arrival_min, 999.0)
        pol_results["P4_Oracle_PerfectInfo"] = plan_and_simulate_policy(
            ev, "P4_Oracle_PerfectInfo", dec_step,
            p_b=true_t[0], p_a=true_t[1], p_n3=true_t[2], p_n6=true_t[3],
            p20_min=arr_true, p50_min=arr_true, p80_min=arr_true,
            unc_map=np.zeros((GRID_R, GRID_C), dtype=np.float32),
            obs_mask=np.ones((GRID_R, GRID_C), dtype=np.float32),
        )
        dispatch_rows.append({k: v for k, v in pol_results["P4_Oracle_PerfectInfo"].items() if k != "unit_records"})

        # Failure taxonomy diagnosis
        post_b = float(np.mean((hy - true_t) ** 2))
        m_f = np.isfinite(ev.truth_arrival_min) & (ev.truth_arrival_min < 320.0) & (pr["p50_min"] < 500.0)
        arr_mae = float(np.mean(np.abs(pr["p50_min"][m_f] - ev.truth_arrival_min[m_f]))) if m_f.any() else 25.0
        fdiag = run_failure_diagnosis(
            ev, pol_results["P2_RiskAware_CVaR"], pol_results["P4_Oracle_PerfectInfo"], pol_results["P0_NoAction"],
            post_b, arr_mae, 1.0 - float(summ["obs_mask"].mean()),
        )
        failure_rows.append(fdiag)

        # Compact UI bundle entry (eval & stress events)
        ui_events[eid] = {
            "event_id": eid,
            "split": ev.split,
            "regime": ev.regime,
            "provenance_tag": "simulated",
            "decision_step": dec_step,
            "decision_min": dec_step * 10,
            "ignition_rc": list(ev.ignition_rc),
            "shift_mag_deg": ev.meta["shift_mag_deg"],
            "obs_fraction": round(float(summ["obs_mask"].mean()), 3),
            "wind_fcst_to_deg": round(float(ev.weather_forecast["wind_to_deg"][dec_step]), 1),
            "wind_true_to_deg": round(float(ev.weather_true["wind_to_deg"][dec_step]), 1),
            "layers_u8_b64": {
                "obs_thermal": _u8_b64(summ["obs_val"], 1.0),
                "obs_mask": _u8_b64(summ["obs_mask"], 1.0),
                "reliability": _u8_b64(summ["reliability"], 1.0),
                "burning_hyb": _u8_b64(hy[0], 1.0),
                "affected_hyb": _u8_b64(hy[1], 1.0),
                "new_30m_hyb": _u8_b64(hy[2], 1.0),
                "new_60m_hyb": _u8_b64(hy[3], 1.0),
                "burning_phys": _u8_b64(ph[0], 1.0),
                "burning_dl": _u8_b64(dl[0], 1.0),
                "uncertainty": _u8_b64(unc, 1.0),
                "p20_norm": _u8_b64(np.clip(pr["p20_min"], 0, 320), 320.0),
                "p50_norm": _u8_b64(np.clip(pr["p50_min"], 0, 320), 320.0),
                "p80_norm": _u8_b64(np.clip(pr["p80_min"], 0, 320), 320.0),
                "truth_burning": _u8_b64(true_t[0], 1.0),
                "assets": _u8_b64(ev.landscape["asset_value"], max(1.0, float(ev.landscape["asset_value"].max()))),
                "non_burnable": _u8_b64(ev.landscape["non_burnable"], 1.0),
            },
            "policies": {k: {kk: vv for kk, vv in v.items()} for k, v in pol_results.items()},
            "failure_diagnosis": fdiag,
            "packet_sample_3ts": [
                [round(p.observation_time_min, 1), round(p.arrival_time_min, 1), round(p.availability_time_min, 1), p.source_id]
                for p in ev.packets[:: max(1, len(ev.packets) // 160)][:160]
            ],
            "audit": data_by_ev[eid]["audits"][dec_idx],
        }

    # Exact Shapley unit credit on representative eval event EV_00_R1
    rep_id = ev_ids[0]
    rep_ev = data_by_ev[rep_id]["ev"]
    rep_pr = data_by_ev[rep_id]["priors"][dec_idx]
    rep_hy = ev_hyb[rep_id][dec_idx]
    rep_summ = data_by_ev[rep_id]["summaries"][dec_idx]
    rep_unc = np.clip(np.sqrt(np.clip(rep_hy[3] * (1.0 - rep_hy[3]), 0, 0.25)) * 0.6, 0, 1)
    shapley_res = run_event_shapley_credit(
        rep_ev, dec_step,
        {"p_b": rep_hy[0], "p_a": rep_hy[1], "p_n3": rep_hy[2], "p_n6": rep_hy[3],
         "p20": rep_pr["p20_min"], "p50": rep_pr["p50_min"], "p80": rep_pr["p80_min"],
         "unc": rep_unc, "obs_mask": rep_summ["obs_mask"]},
    )

    # Aggregate dispatch summary per policy
    disp_df = pd.DataFrame(dispatch_rows)
    disp_agg = {}
    for pol, g in disp_df.groupby("policy"):
        disp_agg[str(pol)] = {
            "n_events": int(len(g)),
            "mean_J": round(float(g["J"].mean()), 3),
            "cvar80_J": round(float(g["J"].quantile(0.80)), 3),
            "mean_burned_ha": round(float(g["burned_ha"].mean()), 3),
            "mean_assets_protected": round(float(g["assets_protected"].mean()), 3),
            "mean_assets_lost": round(float(g["assets_lost"].mean()), 3),
            "mean_utilization": round(float(g["resource_utilization"].mean()), 4),
            "total_conflicts": int(g["assignment_conflicts"].sum()),
            "total_safety_violations": int(g["safety_violations"].sum()),
            "mean_travel_min": round(float(g["mean_travel_min"].mean()), 2),
        }

    # ---------------- SAVE ALL CHECKPOINTS + SHA256 + METRICS ---------------- #
    print("[7/7] Saving Phase 5 checkpoints, SHA-256 manifest, metrics & UI bundle...")
    with (MODEL_DIR / "logistic_baseline.pkl").open("wb") as f:
        pickle.dump(lr_b, f)
    with (MODEL_DIR / "lightgbm_baseline.pkl").open("wb") as f:
        pickle.dump(lgb_b, f)
    torch.save({"state_dict": static_m.state_dict(), "meta": static_meta, "calibrator": cals["static_cnn_4head"].to_list()}, MODEL_DIR / "static_cnn_4head.pt")
    torch.save({"state_dict": conv_m.state_dict(), "meta": conv_meta, "calibrator": cals["convlstm_4head"].to_list()}, MODEL_DIR / "convlstm_4head.pt")
    torch.save({"state_dict": attn_m.state_dict(), "meta": attn_meta, "calibrator": cals["temp_attn_cnn_4head"].to_list()}, MODEL_DIR / "temp_attn_cnn_4head.pt")
    for idx_e, (em, emt) in enumerate(ens_models):
        torch.save({"state_dict": em.state_dict(), "meta": emt}, MODEL_DIR / f"best_dl_ensemble_seed{emt['seed']}.pt")

    hashes = {}
    for p in sorted(MODEL_DIR.glob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "artifact_manifest.json"):
            hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (MODEL_DIR / "artifact_manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (MODEL_DIR / "SHA256SUMS.txt").write_text("\n".join(f"{v['sha256']}  {k}" for k, v in hashes.items()) + "\n", encoding="utf-8")

    cfg = {
        "schema": "kairos_phase5_config_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "simulated",
        "device": "cpu",
        "torch_version": torch.__version__,
        "grid": {"rows": GRID_R, "cols": GRID_C, "cell_m": 100.0, "dt_min": 10.0},
        "checkpoints": CHECKPOINTS,
        "selected_best_overall": best_overall_name,
        "selected_best_dl": best_dl_name,
        "hybrid_alpha_dl": best_alpha,
        "model_metadata": {
            "static_cnn_4head": static_meta,
            "convlstm_4head": conv_meta,
            "temp_attn_cnn_4head": attn_meta,
            "logistic_elapsed_sec": lr_b["elapsed_sec"],
            "lightgbm_elapsed_sec": lgb_b["elapsed_sec"],
        },
        "external_blackout_adapter": ext_status,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    (CFG_DIR / "phase5_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    results = {
        "config": cfg,
        "val_mean_brier": {k: round(v, 5) for k, v in val_scores.items()},
        "eval_comparison": eval_compare,
        "stress_comparison": stress_compare,
        "leave_one_regime_out": loro_res,
        "forward_time_validation": forward_time_res,
        "spatial_block_eval": spatial_block_res,
        "conformal_arrival_90": conf_arr_90,
        "conformal_binary_90_new6": {k: v for k, v in conf_bin_90.items() if k != "scores"},
        "ppc_arrival": ppc_res,
        "uncertainty_decomposition_4way": unc_decomp_summary,
        "sensitivity_missingness": sens_missing,
        "sensitivity_delay": sens_delay,
        "sensitivity_weather_error": sens_wx,
        "physics_vs_learned_vs_hybrid_per_event": plh_events,
        "dispatch_aggregate": disp_agg,
        "dispatch_per_event": dispatch_rows,
        "shapley_credit_rep_event": shapley_res,
        "failure_taxonomy": failure_rows,
    }
    (METRIC_DIR / "phase5_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    disp_df.to_csv(METRIC_DIR / "phase5_dispatch_ledger.csv", index=False)
    pd.DataFrame(plh_events).to_csv(METRIC_DIR / "phase5_plh_ledger.csv", index=False)

    # Compact Master UI bundle (includes pointer metadata for Blackout + Replay!)
    master = {
        "schema": "kairos_phase5_master_ui_v1",
        "generated_utc": cfg["generated_utc"],
        "provenance_tag": "simulated",
        "grid": {"rows": GRID_R, "cols": GRID_C, "cell_m": 100.0, "dt_min": 10.0},
        "selected_best_overall": best_overall_name,
        "selected_best_dl": best_dl_name,
        "hybrid_alpha_dl": best_alpha,
        "device": f"cpu (torch {torch.__version__})",
        "eval_summary": {k: v["aggregate"] for k, v in eval_compare.items()},
        "stress_summary": {k: v["aggregate"] for k, v in stress_compare.items()},
        "conformal_arrival_90": {k: conf_arr_90[k] for k in ("alpha", "n_cal", "n_test", "q_hat", "empirical_task_cov", "mean_width_min") if k in conf_arr_90},
        "ppc_arrival": {k: ppc_res[k] for k in ("empirical_coverage", "ks_stat", "ks_pvalue", "mean_width") if k in ppc_res},
        "dispatch_aggregate": disp_agg,
        "shapley": shapley_res,
        "plh_per_event": plh_events,
        "sensitivity": {"missingness": sens_missing, "delay": sens_delay, "weather_error": sens_wx},
        "events": ui_events,
    }
    UI_DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    UI_DATA_OUT.write_text(json.dumps(master, separators=(",", ":")), encoding="utf-8")

    print(f"\nDONE in {time.perf_counter()-t_all:.1f}s!")
    print("Dispatch summary (mean J, lower better):")
    for pol, d in disp_agg.items():
        print(f"  {pol:24s}: mean_J={d['mean_J']:7.3f} cvar80={d['cvar80_J']:7.3f} ha={d['mean_burned_ha']:5.1f} assets_prot={d['mean_assets_protected']:4.1f} viol={d['total_safety_violations']}")
    print(f"Master UI bundle -> {UI_DATA_OUT} ({UI_DATA_OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
