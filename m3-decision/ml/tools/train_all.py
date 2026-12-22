#!/usr/bin/env python3
"""End-to-end deterministic S1-S8 training, evaluation, ONNX export, and artifact bundling.

Supports --tier T0 (CPU laptop) and --tier T1 (GPU) via the exact same code path.
Evaluates against frozen KILL_CRITERIA.md and emits honest survival_table.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_ml import MODEL_TAG_SIMULATED
from witness_ml.adversarial import build_stress_suite, generate_adversarial_scenarios
from witness_ml.alphafire import (
    alphafire_actions,
    build_alphafire_from_cfg,
    collect_warmstart_samples,
    cvar_from_quantiles,
    predict_policy_cvar,
    run_expert_iteration,
    train_alphafire_on_samples,
)
from witness_ml.artifacts import write_model_bundle
from witness_ml.baselines import full_rollout_actions, tuned_heuristic_actions
from witness_ml.config import config_hash, load_tier_config
from witness_ml.distill import (
    build_distilled_from_cfg,
    distilled_actions_with_fallback,
    train_distilled_policy,
)
from witness_ml.export_onnx import export_and_verify_onnx
from witness_ml.mappo import build_mappo_from_cfg, mappo_actions, train_mappo
from witness_ml.ood import OODDetector
from witness_ml.representation import SUMMARY_DIM, TOKEN_DIM, build_tokens, extract_summary_vector
from witness_ml.repro import (
    count_parameters,
    estimate_model_flops,
    get_git_sha,
    resolve_device,
    save_checkpoint,
    set_deterministic,
    sha256_file,
)
from witness_ml.safety import action_feasibility_mask, build_candidate_segments
from witness_ml.stubs import StubWildfireEngine, generate_stub_arrival_fields, make_stub_scenario
from witness_ml.world_model import (
    ACTION_FEAT_DIM,
    DriftMonitor,
    LatentWorldModel,
    cem_latent_mpc_actions,
    collect_world_model_transitions,
    evaluate_rollout_error,
    train_world_model,
)


def _cvar_upper(values: list[float], alpha: float = 0.25) -> float:
    """Upper-tail CVaR_alpha for loss J (higher J = worse; mean of worst alpha fraction)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    k = max(1, int(np.ceil(alpha * arr.size)))
    return float(np.mean(arr[-k:]))


def _make_split(cfg: dict[str, Any], start: int, count: int):
    out = []
    for s in range(int(start), int(start) + int(count)):
        land, wea, scen = make_stub_scenario(s, cfg)
        arr = generate_stub_arrival_fields(scen, land, wea)
        out.append((land, wea, scen, arr))
    return out


def _eval_policy_on_scenarios(
    scenarios,
    cfg: dict[str, Any],
    policy_fn,
    max_steps: int = 8,
) -> dict[str, Any]:
    js: list[float] = []
    latencies: list[float] = []
    total_viol = 0
    total_fallbacks = 0
    for land, wea, scen, arr in scenarios:
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        for _ in range(min(max_steps, eng.horizon)):
            t0 = time.perf_counter()
            acts, viol, fb = policy_fn(eng, st, arr)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            total_viol += int(viol)
            total_fallbacks += int(fb)
            st, _ = eng.step(st, acts, record_history=True)
        js.append(float(eng.compute_metrics(st)["J"]))
    return {
        "mean_J": round(float(np.mean(js)), 4),
        "std_J": round(float(np.std(js)), 4),
        "cvar_025_J": round(_cvar_upper(js, 0.25), 4),
        "worst_J": round(float(np.max(js)), 4),
        "p50_latency_ms": round(float(np.median(latencies)), 3) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
        "gate_violations": int(total_viol),
        "fallbacks": int(total_fallbacks),
        "per_scenario_J": [round(x, 4) for x in js],
    }


def _quantile_calibration_xy(net, samples, device) -> tuple[list[float], list[float]]:
    if not samples:
        return [], []
    toks = torch.from_numpy(np.stack([s["tokens"] for s in samples])).to(device)
    vm = torch.from_numpy(np.stack([s["valid_mask"] for s in samples])).to(device)
    fm = torch.from_numpy(np.stack([s["feas_mask"] for s in samples])).to(device)
    targets = np.array([s["ret_target"] for s in samples], dtype=np.float64)
    net.eval()
    with torch.no_grad():
        _logits, q_pred = net(toks, vm, fm)
        q_np = q_pred.cpu().numpy()
    taus = net.taus.cpu().numpy().tolist()
    emp = [round(float(np.mean(targets <= q_np[:, k])), 4) for k in range(q_np.shape[1])]
    return [round(float(t), 4) for t in taus], emp


def _binned_calibration_xy(preds: np.ndarray, obs: np.ndarray, n_bins: int = 5) -> tuple[list[float], list[float]]:
    if preds.size == 0 or obs.size == 0:
        return [], []
    order = np.argsort(preds)
    p_s = preds[order]
    o_s = obs[order]
    k = max(1, min(int(n_bins), int(preds.size)))
    chunks_p = np.array_split(p_s, k)
    chunks_o = np.array_split(o_s, k)
    xs = [round(float(np.mean(cp)), 4) for cp in chunks_p if cp.size > 0]
    ys = [round(float(np.mean(co)), 4) for co in chunks_o if co.size > 0]
    return xs, ys


def _wm_reward_calibration_xy(model: LatentWorldModel, trajs: list[dict[str, Any]], device: torch.device) -> tuple[list[float], list[float]]:
    if not trajs:
        return [], []
    s_all = np.concatenate([t["s"] for t in trajs], axis=0)
    a_all = np.concatenate([t["a"] for t in trajs], axis=0)
    r_true = np.concatenate([t["r"] for t in trajs], axis=0).astype(np.float64)
    model.eval()
    with torch.no_grad():
        _ns, r_pred, _z = model(torch.from_numpy(s_all).to(device), torch.from_numpy(a_all).to(device))
        r_hat = r_pred.cpu().numpy().astype(np.float64)
    return _binned_calibration_xy(r_hat, r_true, n_bins=5)


def _mappo_value_calibration_xy(net, scenarios, cfg: dict[str, Any], device: torch.device, max_steps: int) -> tuple[list[float], list[float]]:
    max_c = int(cfg["scenario"]["max_candidates"])
    gamma = float(cfg["mappo"]["gamma"])
    j_sc = float(cfg["scenario"]["j_scale"])
    max_front = max(1, int(net.cand_start) - int(cfg["scenario"]["max_units"]))
    preds: list[float] = []
    obs_rets: list[float] = []
    net.eval()
    with torch.no_grad():
        for land, wea, scen, arr in scenarios:
            eng = StubWildfireEngine(land, wea, scen, cfg)
            st = eng.init_state()
            prev_J = float(eng.compute_metrics(st)["J"])
            step_vals: list[float] = []
            step_rews: list[float] = []
            for _ in range(min(max_steps, eng.horizon)):
                cands = build_candidate_segments(eng, st, arr, max_candidates=max_c)
                if not st.units:
                    break
                v_list = []
                for ui in range(len(st.units)):
                    feas = action_feasibility_mask(eng, st, ui, cands)
                    tok = build_tokens(eng, st, arr, cands, active_unit_idx=ui, max_front_tokens=max_front)
                    fm = np.zeros(max_c, dtype=np.float32)
                    fm[: len(feas)] = feas.astype(np.float32)
                    _lg, val = net(
                        torch.from_numpy(tok["tokens"]).unsqueeze(0).to(device),
                        torch.from_numpy(tok["valid_mask"]).unsqueeze(0).to(device),
                        torch.from_numpy(fm).unsqueeze(0).to(device),
                    )
                    v_list.append(float(val.item()))
                acts, _viol, _fb = mappo_actions(net, eng, st, arr, cfg, device)
                st, _ = eng.step(st, acts, record_history=False)
                cur_J = float(eng.compute_metrics(st)["J"])
                step_vals.append(float(np.mean(v_list)))
                step_rews.append(-(cur_J - prev_J) / max(j_sc, 1.0))
                prev_J = cur_J
            g = 0.0
            for v_t, r_t in zip(reversed(step_vals), reversed(step_rews)):
                g = r_t + gamma * g
                preds.append(v_t)
                obs_rets.append(g)
    return _binned_calibration_xy(np.asarray(preds, np.float64), np.asarray(obs_rets, np.float64), n_bins=5)


def _distill_confidence_calibration_xy(student, teacher, samples, device: torch.device) -> tuple[list[float], list[float]]:
    if not samples:
        return [], []
    toks = torch.from_numpy(np.stack([s["tokens"] for s in samples])).to(device)
    vm = torch.from_numpy(np.stack([s["valid_mask"] for s in samples])).to(device)
    fm = torch.from_numpy(np.stack([s["feas_mask"] for s in samples])).to(device)
    student.eval()
    teacher.eval()
    with torch.no_grad():
        s_logits = student(toks, vm, fm)
        t_logits, _tq = teacher(toks, vm, fm)
        s_probs = torch.softmax(s_logits, dim=-1).cpu().numpy() * fm.cpu().numpy()
        s_probs = s_probs / np.maximum(s_probs.sum(axis=1, keepdims=True), 1e-12)
        t_probs = torch.softmax(t_logits, dim=-1).cpu().numpy() * fm.cpu().numpy()
        conf = np.max(s_probs, axis=1)
        correct = (np.argmax(s_probs, axis=1) == np.argmax(t_probs, axis=1)).astype(np.float64)
    return _binned_calibration_xy(conf.astype(np.float64), correct, n_bins=5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full M3 ML v2 training, evaluation, ONNX export, and artifact bundling.")
    parser.add_argument("--tier", default="T0")
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--weights-out", default=str(ROOT / "work" / "weights"))
    args = parser.parse_args(argv)

    cfg = load_tier_config(args.tier)
    seed = int(cfg["seed"])
    set_deterministic(seed)
    device = resolve_device(cfg)
    git_sha = get_git_sha()
    cfg_h = config_hash(cfg)
    tier = str(cfg["compute_tier"])
    out_root = Path(args.out)
    weights_root = Path(args.weights_out)
    out_root.mkdir(parents=True, exist_ok=True)
    weights_root.mkdir(parents=True, exist_ok=True)

    sp = cfg["splits"]
    train_scens = _make_split(cfg, sp["train_seed_start"], sp["train_count"])
    val_scens = _make_split(cfg, sp["val_seed_start"], sp["val_count"])
    eval_scens = _make_split(cfg, sp["eval_seed_start"], sp["eval_count"])
    stress_suite = build_stress_suite(cfg)
    stress_list = list(stress_suite.values())
    max_c = int(cfg["scenario"]["max_candidates"])
    max_front = int(cfg["scenario"]["max_front_tokens"])
    eval_steps = min(int(cfg["eval"]["eval_steps"]), int(cfg["scenario"]["horizon_steps"]))
    per_model_budget_s = float(cfg["eval"].get("per_model_budget_s", 90.0))
    parity_tol = float(cfg["eval"]["onnx_parity_tol"])
    n_tok = max_front + int(cfg["scenario"]["max_units"]) + max_c
    n_select_adv = int(cfg["adversarial"]["n_select"])

    sample_toks = torch.randn(1, n_tok, TOKEN_DIM)
    # Exercise both active (1) and padded/masked (0) entries in ONNX parity tests
    sample_vm = torch.ones(1, n_tok)
    if n_tok >= 4:
        sample_vm[:, -2:] = 0.0
    sample_fm = torch.ones(1, max_c)
    if max_c >= 3:
        sample_fm[:, -1] = 0.0
    sample_summ = torch.randn(1, SUMMARY_DIM)
    sample_act = torch.randn(1, ACTION_FEAT_DIM)

    print(f"[m3-ml] Tier={tier} device={device} git={git_sha} cfg_hash={cfg_h[:12]} train={len(train_scens)} eval={len(eval_scens)}")

    # ------------------------------------------------------------------
    # Baselines (S1)
    # ------------------------------------------------------------------
    heur_eval = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (*tuned_heuristic_actions(e, s, a, max_c), 0),
        max_steps=eval_steps,
    )
    roll_eval = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (*full_rollout_actions(e, s, a, max_c, rollout_depth=2), 0),
        max_steps=eval_steps,
    )
    heur_stress = _eval_policy_on_scenarios(
        stress_list,
        cfg,
        lambda e, s, a: (*tuned_heuristic_actions(e, s, a, max_c), 0),
        max_steps=eval_steps,
    )

    # Collect warm-start imitation dataset + FULL-HORIZON OOD summaries strictly on train split
    t_ws0 = time.perf_counter()
    warm_samples, warm_summaries = collect_warmstart_samples(train_scens, cfg, max_steps_per_scenario=3)
    val_samples, _ = collect_warmstart_samples(val_scens, cfg, max_steps_per_scenario=2)
    full_train_summaries = [warm_summaries]
    for land, wea, scen, arr in train_scens:
        eng = StubWildfireEngine(land, wea, scen, cfg)
        st = eng.init_state()
        for _ in range(min(eval_steps, eng.horizon)):
            full_train_summaries.append(extract_summary_vector(eng, st, arr)[None, :])
            h_acts, _ = tuned_heuristic_actions(eng, st, arr, max_c)
            st, _ = eng.step(st, h_acts, record_history=False)
    ood = OODDetector.fit(np.concatenate(full_train_summaries, axis=0))
    ws_collect_s = time.perf_counter() - t_ws0
    print(f"[m3-ml] Collected {len(warm_samples)} warm-start samples in {ws_collect_s:.2f}s (OOD fit on full {eval_steps}-step train horizon)")

    manifest_files: list[dict[str, Any]] = []
    survival_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # S3 Model 8: AlphaFire (warm start + expert iteration + CVaR + MCTS)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_deterministic(seed + 8)
    af_net = build_alphafire_from_cfg(cfg)
    af_opt, ws_losses = train_alphafire_on_samples(
        af_net,
        warm_samples,
        epochs=int(cfg["alphafire"]["warmstart_epochs"]),
        batch_size=int(cfg["alphafire"]["batch_size"]),
        lr=float(cfg["alphafire"]["lr"]),
        device=device,
        seed=seed + 8,
    )
    ex_buf, ex_losses = run_expert_iteration(
        af_net,
        train_scens[: min(6, len(train_scens))],
        cfg,
        device,
        warm_samples,
        seed=seed + 80,
        max_steps_per_scenario=2,
    )
    af_wall = time.perf_counter() - t0
    if af_wall > 2.0 * per_model_budget_s:
        raise RuntimeError(f"[m3-ml][STOP-RULE] model_8_alphafire exceeded 2x budget ({af_wall:.1f}s > {2.0 * per_model_budget_s:.1f}s)")
    if af_wall > per_model_budget_s:
        print(f"[m3-ml][WARN] model_8_alphafire wall_time={af_wall:.1f}s > budget={per_model_budget_s:.1f}s", file=sys.stderr)
    af_ckpt = save_checkpoint(weights_root / "alphafire.pt", af_net, af_opt, epoch=len(ws_losses) + len(ex_losses), metrics={"last_loss": ex_losses[-1] if ex_losses else ws_losses[-1]}, seed=seed + 8, cfg_hash=cfg_h)
    af_onnx = export_and_verify_onnx(
        af_net,
        (sample_toks, sample_vm, sample_fm),
        ["tokens", "valid_mask", "feasible_mask"],
        ["policy_logits", "value_quantiles"],
        weights_root / "alphafire.onnx",
        parity_tol=parity_tol,
    )
    manifest_files.append({"path": "alphafire.pt", "sha256": sha256_file(af_ckpt)})
    manifest_files.append({"path": "alphafire.onnx", "sha256": af_onnx["onnx_sha256"]})

    # Equal-budget & equal-latency eval on held-out eval_scens
    af_eval_eq_budget = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (lambda r: (r[0], r[1], 1 if r[2] else 0))(
            alphafire_actions(af_net, e, s, a, cfg, device, ood_detector=ood, n_simulations=int(cfg["eval"]["search_budget_sims"]))
        ),
        max_steps=eval_steps,
    )
    af_eval_eq_latency = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (lambda r: (r[0], r[1], 1 if r[2] else 0))(
            alphafire_actions(af_net, e, s, a, cfg, device, ood_detector=ood, latency_budget_ms=float(cfg["eval"]["latency_budget_ms"]))
        ),
        max_steps=eval_steps,
    )
    af_no_search = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (lambda r: (r[0], r[1], 1 if r[2] else 0))(
            alphafire_actions(af_net, e, s, a, cfg, device, ood_detector=ood, n_simulations=1)
        ),
        max_steps=eval_steps,
    )

    # Data-size scaling curve (>=4 sizes, sliced strictly by scenario_idx)
    scale_sizes = [min(int(x), len(train_scens)) for x in cfg["eval"]["scaling_sizes"]]
    scale_vals = []
    for k_sz in scale_sizes:
        sub_samples = [s for s in warm_samples if int(s.get("scenario_idx", 0)) < k_sz]
        if not sub_samples:
            sub_samples = warm_samples[:4]
        set_deterministic(seed + 100 + k_sz)
        tmp_net = build_alphafire_from_cfg(cfg)
        train_alphafire_on_samples(tmp_net, sub_samples, epochs=6, batch_size=int(cfg["alphafire"]["batch_size"]), lr=float(cfg["alphafire"]["lr"]), device=device, seed=seed + k_sz)
        ev = _eval_policy_on_scenarios(eval_scens[:4], cfg, lambda e, s, a, _n=tmp_net: (lambda r: (r[0], r[1], int(r[2])))(alphafire_actions(_n, e, s, a, cfg, device, n_simulations=4)), max_steps=6)
        scale_vals.append(ev["mean_J"])

    # Search-budget scaling curve (S8)
    budget_sizes = [int(b) for b in cfg["eval"]["search_budget_curve"]]
    budget_vals = []
    for b in budget_sizes:
        ev_b = _eval_policy_on_scenarios(eval_scens[:4], cfg, lambda e, s, a, _b=b: (lambda r: (r[0], r[1], int(r[2])))(alphafire_actions(af_net, e, s, a, cfg, device, n_simulations=_b)), max_steps=6)
        budget_vals.append(ev_b["mean_J"])

    af_survives = (
        af_eval_eq_budget["gate_violations"] == 0
        and af_onnx["parity_passed"]
        and (
            af_eval_eq_budget["mean_J"] <= heur_eval["mean_J"] * 0.99
            or af_eval_eq_budget["cvar_025_J"] <= heur_eval["cvar_025_J"] * 0.98
        )
    )
    af_cal_x, af_cal_y = _quantile_calibration_xy(af_net, val_samples, device)
    af_metrics = {
        "mean_J": af_eval_eq_budget["mean_J"],
        "cvar_025_J": af_eval_eq_budget["cvar_025_J"],
        "eq_latency_mean_J": af_eval_eq_latency["mean_J"],
        "heuristic_mean_J": heur_eval["mean_J"],
        "heuristic_cvar_025_J": heur_eval["cvar_025_J"],
        "full_rollout_mean_J": roll_eval["mean_J"],
        "p50_latency_ms": af_eval_eq_budget["p50_latency_ms"],
        "p95_latency_ms": af_eval_eq_budget["p95_latency_ms"],
        "gate_violations": af_eval_eq_budget["gate_violations"],
        "ood_fallbacks": af_eval_eq_budget["fallbacks"],
        "survives_kill_criteria": bool(af_survives),
        "tag": MODEL_TAG_SIMULATED,
    }
    write_model_bundle(
        out_root / "model_8_alphafire",
        "Model 8: AlphaFire (Set Transformer + Quantile CVaR + MCTS PW)",
        MODEL_TAG_SIMULATED,
        {
            "model": "model_8_alphafire",
            "tag": MODEL_TAG_SIMULATED,
            "compute_tier": tier,
            "device": str(device),
            "seed": seed + 8,
            "git_sha": git_sha,
            "config_hash": cfg_h,
            "params": count_parameters(af_net),
            "flops": estimate_model_flops(af_net, (sample_toks, sample_vm, sample_fm)),
            "wall_time_s": round(af_wall, 3),
            "onnx_parity": af_onnx,
            "ood_detector": ood.to_dict(),
        },
        af_metrics,
        [
            {"variant": "tuned_heuristic_baseline", "mean_J": heur_eval["mean_J"], "cvar_025_J": heur_eval["cvar_025_J"], "gate_violations": heur_eval["gate_violations"]},
            {"variant": "full_rollout_baseline", "mean_J": roll_eval["mean_J"], "cvar_025_J": roll_eval["cvar_025_J"], "gate_violations": roll_eval["gate_violations"]},
            {"variant": "alphafire_1_sim_no_search", "mean_J": af_no_search["mean_J"], "cvar_025_J": af_no_search["cvar_025_J"], "gate_violations": af_no_search["gate_violations"]},
            {"variant": "alphafire_eq_budget", "mean_J": af_eval_eq_budget["mean_J"], "cvar_025_J": af_eval_eq_budget["cvar_025_J"], "gate_violations": af_eval_eq_budget["gate_violations"]},
            {"variant": "alphafire_eq_latency", "mean_J": af_eval_eq_latency["mean_J"], "cvar_025_J": af_eval_eq_latency["cvar_025_J"], "gate_violations": af_eval_eq_latency["gate_violations"]},
        ],
        {"xlabel": "Training scenarios", "ylabel": "Held-out mean J (lower better)", "sizes": scale_sizes, "values": scale_vals, "search_budget_curve": {"budgets": budget_sizes, "values": budget_vals}},
        (af_cal_x, af_cal_y, "Nominal quantile tau", "Empirical coverage"),
    )
    survival_rows.append({"model": "Model 8: AlphaFire", "baseline": "tuned_heuristic", "mean_J": af_metrics["mean_J"], "baseline_J": heur_eval["mean_J"], "cvar_025_J": af_metrics["cvar_025_J"], "gate_violations": af_metrics["gate_violations"], "status": "SURVIVE" if af_survives else "KILL/MARGINAL"})

    # ------------------------------------------------------------------
    # S4 Model 9: World Model + CEM MPC + Drift Monitor
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_deterministic(seed + 9)
    tr_trajs = collect_world_model_transitions(train_scens, cfg, max_steps=8)
    ev_trajs = collect_world_model_transitions(eval_scens, cfg, max_steps=6)
    wm = LatentWorldModel(latent_dim=int(cfg["model"]["latent_dim"]), hidden_dim=int(cfg["model"]["hidden_dim"]))
    wm_opt, wm_losses = train_world_model(
        wm, tr_trajs, epochs=int(cfg["world_model"]["epochs"]), batch_size=int(cfg["world_model"]["batch_size"]), lr=float(cfg["world_model"]["lr"]), device=device, seed=seed + 9
    )
    wm_wall = time.perf_counter() - t0
    if wm_wall > 2.0 * per_model_budget_s:
        raise RuntimeError(f"[m3-ml][STOP-RULE] model_9_world_model exceeded 2x budget ({wm_wall:.1f}s > {2.0 * per_model_budget_s:.1f}s)")
    if wm_wall > per_model_budget_s:
        print(f"[m3-ml][WARN] model_9_world_model wall_time={wm_wall:.1f}s > budget={per_model_budget_s:.1f}s", file=sys.stderr)
    wm_ckpt = save_checkpoint(weights_root / "world_model.pt", wm, wm_opt, epoch=len(wm_losses), metrics={"loss": wm_losses[-1]}, seed=seed + 9, cfg_hash=cfg_h)
    wm_onnx = export_and_verify_onnx(
        wm, (sample_summ, sample_act), ["summary", "action_vec"], ["next_summary_pred", "reward_pred", "next_latent"], weights_root / "world_model.onnx", parity_tol=parity_tol
    )
    manifest_files.append({"path": "world_model.pt", "sha256": sha256_file(wm_ckpt)})
    manifest_files.append({"path": "world_model.onnx", "sha256": wm_onnx["onnx_sha256"]})

    wm_horizon_errs = evaluate_rollout_error(wm, ev_trajs, device, max_horizon=5)
    h1_wm = wm_horizon_errs["world_model_mse_by_horizon"].get("1", 1.0)
    h1_pers = wm_horizon_errs["persistence_mse_by_horizon"].get("1", 1.0)
    wm_eval = _eval_policy_on_scenarios(
        eval_scens, cfg, lambda e, s, a: (lambda r: (r[0], r[1], int(r[2])))(cem_latent_mpc_actions(wm, e, s, a, cfg, device, ood_detector=ood, seed=seed + 9)), max_steps=eval_steps
    )
    # Drift monitor test on synthetic perturbed summary
    dm = DriftMonitor(threshold=float(cfg["world_model"]["drift_threshold"]))
    drifted_flag, _ = dm.check_and_resync(wm, np.zeros(SUMMARY_DIM, np.float32), np.ones(SUMMARY_DIM, np.float32), device)

    wm_scale_vals = []
    for k_sz in scale_sizes:
        set_deterministic(seed + 200 + k_sz)
        tmp_wm = LatentWorldModel(latent_dim=int(cfg["model"]["latent_dim"]), hidden_dim=int(cfg["model"]["hidden_dim"]))
        train_world_model(tmp_wm, tr_trajs[: max(2, k_sz)], epochs=10, batch_size=16, lr=float(cfg["world_model"]["lr"]), device=device, seed=seed + k_sz)
        wm_scale_vals.append(evaluate_rollout_error(tmp_wm, ev_trajs, device, max_horizon=1)["world_model_mse_by_horizon"]["1"])

    wm_survives = (
        wm_eval["gate_violations"] == 0
        and wm_onnx["parity_passed"]
        and h1_wm < h1_pers * 0.80
        and wm_eval["mean_J"] <= heur_eval["mean_J"] * 1.02
    )
    wm_metrics = {
        "mean_J": wm_eval["mean_J"],
        "cvar_025_J": wm_eval["cvar_025_J"],
        "heuristic_mean_J": heur_eval["mean_J"],
        "horizon_1_mse": h1_wm,
        "persistence_h1_mse": h1_pers,
        "drift_resync_triggered": bool(drifted_flag),
        "p95_latency_ms": wm_eval["p95_latency_ms"],
        "gate_violations": wm_eval["gate_violations"],
        "survives_kill_criteria": bool(wm_survives),
        "rollout_errors": wm_horizon_errs,
        "tag": MODEL_TAG_SIMULATED,
    }
    wm_cal_x, wm_cal_y = _wm_reward_calibration_xy(wm, ev_trajs, device)
    write_model_bundle(
        out_root / "model_9_world_model",
        "Model 9: Latent World Model + CEM MPC",
        MODEL_TAG_SIMULATED,
        {"model": "model_9_world_model", "tag": MODEL_TAG_SIMULATED, "compute_tier": tier, "device": str(device), "seed": seed + 9, "git_sha": git_sha, "config_hash": cfg_h, "params": count_parameters(wm), "flops": estimate_model_flops(wm, (sample_summ, sample_act)), "wall_time_s": round(wm_wall, 3), "onnx_parity": wm_onnx, "ood_detector_ref": "MANIFEST.json#ood_detector"},
        wm_metrics,
        [
            {"variant": "persistence_h1", "h1_mse": h1_pers, "mean_J": heur_eval["mean_J"]},
            {"variant": "world_model_cem_mpc", "h1_mse": h1_wm, "mean_J": wm_eval["mean_J"]},
        ],
        {"xlabel": "Training trajectories", "ylabel": "Held-out horizon-1 MSE", "sizes": scale_sizes, "values": wm_scale_vals},
        (wm_cal_x, wm_cal_y, "Predicted 1-step reward (-dJ/scale)", "Observed 1-step reward (-dJ/scale)"),
        notes="Open-loop multi-step rollout MSE vs persistence is stored in metrics.json['rollout_errors'].",
    )
    survival_rows.append({"model": "Model 9: World Model", "baseline": "heuristic+persist", "mean_J": wm_metrics["mean_J"], "baseline_J": heur_eval["mean_J"], "cvar_025_J": wm_metrics["cvar_025_J"], "gate_violations": wm_metrics["gate_violations"], "status": "SURVIVE" if wm_survives else "KILL/MARGINAL"})

    # ------------------------------------------------------------------
    # S5 Model 10: Adversarial Scenario Designer (minimax regret + diversity)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_deterministic(seed + 10)
    adv_net = build_alphafire_from_cfg(cfg)
    adv_net.load_state_dict(af_net.state_dict())
    # Unconfounded equal-epoch ablation: compare uniform fine-tuning vs adversarial fine-tuning
    uni_ft_net = build_alphafire_from_cfg(cfg)
    uni_ft_net.load_state_dict(af_net.state_dict())
    train_alphafire_on_samples(uni_ft_net, warm_samples, epochs=int(cfg["adversarial"]["finetune_epochs"]), batch_size=int(cfg["alphafire"]["batch_size"]), lr=float(cfg["alphafire"]["lr"]), device=device, seed=seed + 10)
    adv_stress_before = _eval_policy_on_scenarios(
        stress_list, cfg, lambda e, s, a: (lambda r: (r[0], r[1], int(r[2])))(alphafire_actions(uni_ft_net, e, s, a, cfg, device, ood_detector=ood, n_simulations=6)), max_steps=eval_steps
    )
    adv_res = generate_adversarial_scenarios(
        cfg,
        lambda eng, arr: eng.rollout_policy(lambda e, s: alphafire_actions(adv_net, e, s, arr, cfg, device, ood_detector=ood, n_simulations=4)[0], max_steps=5)[1]["J"],
        lambda eng, arr: eng.rollout_policy(lambda e, s: tuned_heuristic_actions(e, s, arr, max_c)[0], max_steps=5)[1]["J"],
        seed=seed + 10,
        n_candidates=int(cfg["adversarial"]["candidates_per_iter"]),
        n_select=n_select_adv,
    )
    adv_samples, _ = collect_warmstart_samples(adv_res["selected"], cfg, max_steps_per_scenario=4)
    adv_opt, _ = train_alphafire_on_samples(adv_net, warm_samples + adv_samples, epochs=int(cfg["adversarial"]["finetune_epochs"]), batch_size=int(cfg["alphafire"]["batch_size"]), lr=float(cfg["alphafire"]["lr"]), device=device, seed=seed + 10)
    adv_wall = time.perf_counter() - t0
    if adv_wall > 2.0 * per_model_budget_s:
        raise RuntimeError(f"[m3-ml][STOP-RULE] model_10_adversarial exceeded 2x budget ({adv_wall:.1f}s > {2.0 * per_model_budget_s:.1f}s)")
    if adv_wall > per_model_budget_s:
        print(f"[m3-ml][WARN] model_10_adversarial wall_time={adv_wall:.1f}s > budget={per_model_budget_s:.1f}s", file=sys.stderr)
    adv_stress_after = _eval_policy_on_scenarios(
        stress_list, cfg, lambda e, s, a: (lambda r: (r[0], r[1], int(r[2])))(alphafire_actions(adv_net, e, s, a, cfg, device, ood_detector=ood, n_simulations=6)), max_steps=eval_steps
    )
    adv_ckpt = save_checkpoint(weights_root / "alphafire_adversarial.pt", adv_net, adv_opt, epoch=int(cfg["adversarial"]["finetune_epochs"]), metrics={"stress_J": adv_stress_after["mean_J"]}, seed=seed + 10, cfg_hash=cfg_h)
    adv_onnx = export_and_verify_onnx(
        adv_net,
        (sample_toks, sample_vm, sample_fm),
        ["tokens", "valid_mask", "feasible_mask"],
        ["policy_logits", "value_quantiles"],
        weights_root / "alphafire_adversarial.onnx",
        parity_tol=parity_tol,
    )
    manifest_files.append({"path": "alphafire_adversarial.pt", "sha256": sha256_file(adv_ckpt)})
    manifest_files.append({"path": "alphafire_adversarial.onnx", "sha256": adv_onnx["onnx_sha256"]})

    adv_survives = (
        adv_res["contract_valid_rate"] == 1.0
        and adv_res["diversity_score"] > 0.0
        and adv_stress_after["gate_violations"] == 0
        and (adv_stress_after["mean_J"] <= adv_stress_before["mean_J"] or adv_stress_after["worst_J"] < adv_stress_before["worst_J"])
    )
    adv_metrics = {
        "uniform_policy_stress_mean_J": adv_stress_before["mean_J"],
        "adversarial_policy_stress_mean_J": adv_stress_after["mean_J"],
        "robustness_gain_J": round(adv_stress_before["mean_J"] - adv_stress_after["mean_J"], 4),
        "uniform_stress_worst_J": adv_stress_before["worst_J"],
        "adversarial_stress_worst_J": adv_stress_after["worst_J"],
        "heuristic_stress_mean_J": heur_stress["mean_J"],
        "contract_valid_rate": adv_res["contract_valid_rate"],
        "diversity_score": adv_res["diversity_score"],
        "selected_regrets": adv_res["regrets"],
        "gate_violations": adv_stress_after["gate_violations"],
        "survives_kill_criteria": bool(adv_survives),
        "tag": MODEL_TAG_SIMULATED,
    }
    adv_scale_vals = []
    for k_sz in scale_sizes:
        sub_warm = [s for s in warm_samples if int(s.get("scenario_idx", 0)) < k_sz]
        if not sub_warm:
            sub_warm = warm_samples[:4]
        set_deterministic(seed + 250 + k_sz)
        tmp_adv = build_alphafire_from_cfg(cfg)
        tmp_adv.load_state_dict(af_net.state_dict())
        train_alphafire_on_samples(
            tmp_adv,
            sub_warm + adv_samples,
            epochs=int(cfg["adversarial"]["finetune_epochs"]),
            batch_size=int(cfg["alphafire"]["batch_size"]),
            lr=float(cfg["alphafire"]["lr"]),
            device=device,
            seed=seed + 250 + k_sz,
        )
        ev_adv = _eval_policy_on_scenarios(
            stress_list,
            cfg,
            lambda e, s, a, _n=tmp_adv: (lambda r: (r[0], r[1], int(r[2])))(alphafire_actions(_n, e, s, a, cfg, device, ood_detector=ood, n_simulations=4)),
            max_steps=eval_steps,
        )
        adv_scale_vals.append(ev_adv["mean_J"])
    adv_cal_x, adv_cal_y = _quantile_calibration_xy(adv_net, val_samples, device)
    write_model_bundle(
        out_root / "model_10_adversarial",
        "Model 10: Adversarial Scenario Designer (Minimax Regret + Diversity)",
        MODEL_TAG_SIMULATED,
        {"model": "model_10_adversarial", "tag": MODEL_TAG_SIMULATED, "compute_tier": tier, "device": str(device), "seed": seed + 10, "git_sha": git_sha, "config_hash": cfg_h, "params": count_parameters(adv_net), "flops": estimate_model_flops(adv_net, (sample_toks, sample_vm, sample_fm)), "wall_time_s": round(adv_wall, 3), "onnx_parity": adv_onnx, "ood_detector_ref": "MANIFEST.json#ood_detector"},
        adv_metrics,
        [
            {"variant": "heuristic_stress", "stress_mean_J": heur_stress["mean_J"], "stress_worst_J": heur_stress["worst_J"]},
            {"variant": "uniform_trained_alphafire", "stress_mean_J": adv_stress_before["mean_J"], "stress_worst_J": adv_stress_before["worst_J"]},
            {"variant": "adversarial_finetuned_alphafire", "stress_mean_J": adv_stress_after["mean_J"], "stress_worst_J": adv_stress_after["worst_J"]},
        ],
        {"xlabel": "Base training scenarios (+ adversarial batch)", "ylabel": "Held-out stress mean J (lower better)", "sizes": scale_sizes, "values": adv_scale_vals},
        (adv_cal_x, adv_cal_y, "Nominal quantile tau", "Empirical coverage"),
        notes="Selected scenario minimax regrets and diversity score are recorded in metrics.json['selected_regrets'] and metrics.json['diversity_score'].",
    )
    survival_rows.append({"model": "Model 10: Adversarial", "baseline": "uniform_alphafire", "mean_J": adv_metrics["adversarial_policy_stress_mean_J"], "baseline_J": adv_stress_before["mean_J"], "cvar_025_J": adv_stress_after["cvar_025_J"], "gate_violations": adv_metrics["gate_violations"], "status": "SURVIVE" if adv_survives else "KILL/MARGINAL"})

    # ------------------------------------------------------------------
    # S6 Model 11: MAPPO Comparison Baseline (NOT novelty)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_deterministic(seed + 11)
    mp_net = build_mappo_from_cfg(cfg)
    mp_info = train_mappo(mp_net, train_scens, cfg, device, seed=seed + 11, max_steps=6)
    mp_wall = time.perf_counter() - t0
    if mp_wall > 2.0 * per_model_budget_s:
        raise RuntimeError(f"[m3-ml][STOP-RULE] model_11_mappo exceeded 2x budget ({mp_wall:.1f}s > {2.0 * per_model_budget_s:.1f}s)")
    if mp_wall > per_model_budget_s:
        print(f"[m3-ml][WARN] model_11_mappo wall_time={mp_wall:.1f}s > budget={per_model_budget_s:.1f}s", file=sys.stderr)
    mp_ckpt = save_checkpoint(weights_root / "mappo.pt", mp_net, mp_info["optimizer"], epoch=int(cfg["mappo"]["updates"]), metrics={"return_std": mp_info["return_std_across_updates"]}, seed=seed + 11, cfg_hash=cfg_h)
    mp_onnx = export_and_verify_onnx(
        mp_net, (sample_toks, sample_vm, sample_fm), ["tokens", "valid_mask", "feasible_mask"], ["policy_logits", "state_value"], weights_root / "mappo.onnx", parity_tol=parity_tol
    )
    manifest_files.append({"path": "mappo.pt", "sha256": sha256_file(mp_ckpt)})
    manifest_files.append({"path": "mappo.onnx", "sha256": mp_onnx["onnx_sha256"]})

    mp_eval = _eval_policy_on_scenarios(
        eval_scens, cfg, lambda e, s, a: (lambda r: (r[0], r[1], int(r[2])))(mappo_actions(mp_net, e, s, a, cfg, device, ood_detector=ood)), max_steps=eval_steps
    )
    mp_scale_vals = []
    for k_sz in scale_sizes:
        set_deterministic(seed + 300 + k_sz)
        tmp_mp = build_mappo_from_cfg(cfg)
        sub_cfg = dict(cfg)
        sub_cfg["mappo"] = {**cfg["mappo"], "updates": 4, "episodes_per_update": 2}
        train_mappo(tmp_mp, train_scens[: max(2, k_sz)], sub_cfg, device, seed=seed + k_sz, max_steps=4)
        mp_scale_vals.append(_eval_policy_on_scenarios(eval_scens[:4], cfg, lambda e, s, a, _n=tmp_mp: (lambda r: (r[0], r[1], int(r[2])))(mappo_actions(_n, e, s, a, cfg, device)), max_steps=6)["mean_J"])

    mp_survives = mp_eval["gate_violations"] == 0 and mp_eval["mean_J"] <= heur_eval["mean_J"]
    mp_cal_x, mp_cal_y = _mappo_value_calibration_xy(mp_net, eval_scens, cfg, device, max_steps=eval_steps)
    mp_metrics = {
        "mean_J": mp_eval["mean_J"],
        "cvar_025_J": mp_eval["cvar_025_J"],
        "heuristic_mean_J": heur_eval["mean_J"],
        "return_std_across_updates": mp_info["return_std_across_updates"],
        "mean_clip_frac": mp_info["mean_clip_frac"],
        "update_returns": [round(float(x), 4) for x in mp_info["update_returns"]],
        "p95_latency_ms": mp_eval["p95_latency_ms"],
        "gate_violations": mp_eval["gate_violations"],
        "label": "comparison_baseline_not_novelty",
        "survives_vs_heuristic": bool(mp_survives),
        "tag": MODEL_TAG_SIMULATED,
    }
    write_model_bundle(
        out_root / "model_11_mappo",
        "Model 11: MAPPO (Comparison Baseline, NOT Novelty)",
        MODEL_TAG_SIMULATED,
        {"model": "model_11_mappo", "tag": MODEL_TAG_SIMULATED, "compute_tier": tier, "device": str(device), "seed": seed + 11, "git_sha": git_sha, "config_hash": cfg_h, "params": count_parameters(mp_net), "flops": estimate_model_flops(mp_net, (sample_toks, sample_vm, sample_fm)), "wall_time_s": round(mp_wall, 3), "onnx_parity": mp_onnx, "ood_detector_ref": "MANIFEST.json#ood_detector"},
        mp_metrics,
        [
            {"variant": "tuned_heuristic_baseline", "mean_J": heur_eval["mean_J"], "return_std": 0.0},
            {"variant": "mappo_comparison", "mean_J": mp_eval["mean_J"], "return_std": mp_info["return_std_across_updates"]},
        ],
        {"xlabel": "Training scenarios", "ylabel": "Held-out mean J (lower better)", "sizes": scale_sizes, "values": mp_scale_vals},
        (mp_cal_x, mp_cal_y, "Predicted critic value V(s)", "Observed discounted return"),
        notes="Labeled strictly as a comparison baseline (not novelty). Update instability is reported directly via return_std_across_updates, mean_clip_frac, and update_returns in metrics.json.",
    )
    survival_rows.append({"model": "Model 11: MAPPO (cmp)", "baseline": "tuned_heuristic", "mean_J": mp_metrics["mean_J"], "baseline_J": heur_eval["mean_J"], "cvar_025_J": mp_metrics["cvar_025_J"], "gate_violations": mp_metrics["gate_violations"], "status": "SURVIVE" if mp_survives else "KILL/MARGINAL"})

    # ------------------------------------------------------------------
    # S7 Distilled Fast Policy (with low-confidence fallback to AlphaFire)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    set_deterministic(seed + 12)
    student = build_distilled_from_cfg(cfg)
    st_opt, st_losses = train_distilled_policy(
        student, ex_buf, epochs=int(cfg["distill"]["epochs"]), batch_size=int(cfg["distill"]["batch_size"]), lr=float(cfg["distill"]["lr"]), device=device, seed=seed + 12
    )
    st_wall = time.perf_counter() - t0
    if st_wall > 2.0 * per_model_budget_s:
        raise RuntimeError(f"[m3-ml][STOP-RULE] distilled_policy exceeded 2x budget ({st_wall:.1f}s > {2.0 * per_model_budget_s:.1f}s)")
    if st_wall > per_model_budget_s:
        print(f"[m3-ml][WARN] distilled_policy wall_time={st_wall:.1f}s > budget={per_model_budget_s:.1f}s", file=sys.stderr)
    st_ckpt = save_checkpoint(weights_root / "distilled_policy.pt", student, st_opt, epoch=len(st_losses), metrics={"loss": st_losses[-1]}, seed=seed + 12, cfg_hash=cfg_h)
    st_onnx = export_and_verify_onnx(
        student, (sample_toks, sample_vm, sample_fm), ["tokens", "valid_mask", "feasible_mask"], ["policy_logits"], weights_root / "distilled_policy.onnx", parity_tol=parity_tol
    )
    manifest_files.append({"path": "distilled_policy.pt", "sha256": sha256_file(st_ckpt)})
    manifest_files.append({"path": "distilled_policy.onnx", "sha256": st_onnx["onnx_sha256"]})

    st_eval = _eval_policy_on_scenarios(
        eval_scens,
        cfg,
        lambda e, s, a: (lambda r: (r[0], r[1], int(r[2]["search_fallbacks"] > 0 or r[2]["ood_fallback"])))(
            distilled_actions_with_fallback(student, af_net, e, s, a, cfg, device, ood_detector=ood)
        ),
        max_steps=eval_steps,
    )
    regret = round(st_eval["mean_J"] - af_eval_eq_budget["mean_J"], 4)
    st_survives = (
        st_eval["gate_violations"] == 0
        and st_onnx["parity_passed"]
        and st_eval["p95_latency_ms"] < af_eval_eq_budget["p95_latency_ms"]
        and regret <= 0.10 * max(abs(af_eval_eq_budget["mean_J"]), 1.0)
    )
    st_scale_vals = []
    for k_sz in scale_sizes:
        sub_buf = [s for s in ex_buf if int(s.get("scenario_idx", 0)) < k_sz]
        if not sub_buf:
            sub_buf = ex_buf[:4]
        set_deterministic(seed + 400 + k_sz)
        tmp_st = build_distilled_from_cfg(cfg)
        train_distilled_policy(tmp_st, sub_buf, epochs=8, batch_size=16, lr=float(cfg["distill"]["lr"]), device=device, seed=seed + k_sz)
        st_scale_vals.append(_eval_policy_on_scenarios(eval_scens[:4], cfg, lambda e, s, a, _n=tmp_st: (lambda r: (r[0], r[1], int(r[2]["search_fallbacks"] > 0)))(distilled_actions_with_fallback(_n, af_net, e, s, a, cfg, device, confidence_threshold=0.0)), max_steps=6)["mean_J"])

    st_cal_x, st_cal_y = _distill_confidence_calibration_xy(student, af_net, val_samples, device)
    st_metrics = {
        "mean_J": st_eval["mean_J"],
        "cvar_025_J": st_eval["cvar_025_J"],
        "teacher_mean_J": af_eval_eq_budget["mean_J"],
        "regret_vs_alphafire": regret,
        "p50_latency_ms": st_eval["p50_latency_ms"],
        "p95_latency_ms": st_eval["p95_latency_ms"],
        "teacher_p95_latency_ms": af_eval_eq_budget["p95_latency_ms"],
        "fallback_events": st_eval["fallbacks"],
        "final_kl_loss": round(float(st_losses[-1]), 6) if st_losses else 0.0,
        "gate_violations": st_eval["gate_violations"],
        "survives_kill_criteria": bool(st_survives),
        "tag": MODEL_TAG_SIMULATED,
    }
    write_model_bundle(
        out_root / "distilled_policy",
        "Distilled Fast Policy (AlphaFire Student + Search Fallback)",
        MODEL_TAG_SIMULATED,
        {"model": "distilled_policy", "tag": MODEL_TAG_SIMULATED, "compute_tier": tier, "device": str(device), "seed": seed + 12, "git_sha": git_sha, "config_hash": cfg_h, "params": count_parameters(student), "flops": estimate_model_flops(student, (sample_toks, sample_vm, sample_fm)), "wall_time_s": round(st_wall, 3), "onnx_parity": st_onnx, "ood_detector_ref": "MANIFEST.json#ood_detector"},
        st_metrics,
        [
            {"variant": "alphafire_teacher", "mean_J": af_eval_eq_budget["mean_J"], "p95_latency_ms": af_eval_eq_budget["p95_latency_ms"]},
            {"variant": "distilled_with_fallback", "mean_J": st_eval["mean_J"], "p95_latency_ms": st_eval["p95_latency_ms"]},
        ],
        {"xlabel": "Training buffer fraction (equiv scenarios)", "ylabel": "Held-out mean J (no fallback)", "sizes": scale_sizes, "values": st_scale_vals},
        (st_cal_x, st_cal_y, "Student max predicted probability", "Empirical teacher-match accuracy"),
        notes="Calibrates the low-confidence search fallback threshold against the AlphaFire teacher policy on held-out val samples.",
    )
    survival_rows.append({"model": "S7: Distilled Policy", "baseline": "alphafire_teacher", "mean_J": st_metrics["mean_J"], "baseline_J": af_eval_eq_budget["mean_J"], "cvar_025_J": st_metrics["cvar_025_J"], "gate_violations": st_metrics["gate_violations"], "status": "SURVIVE" if st_survives else "KILL/MARGINAL"})

    # Survival table + MANIFEST.json
    st_lines = [
        "# Survival Table (`m3-decision/ml`)",
        "",
        f"Tier: `{tier}` | Device: `{device}` | Eval steps: `{eval_steps}`/{cfg['scenario']['horizon_steps']} | Git SHA: `{git_sha}` | Config hash: `{cfg_h}` | Tag: `{MODEL_TAG_SIMULATED}`",
        "",
        "| Model | Baseline | Model mean J | Baseline J | CVaR_0.25(J) | Gate viols | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in survival_rows:
        st_lines.append(
            f"| {r['model']} | {r['baseline']} | {r['mean_J']} | {r['baseline_J']} | {r['cvar_025_J']} | {r['gate_violations']} | **{r['status']}** |"
        )
    st_lines.extend(
        [
            "",
            f"Reference non-ML baselines on held-out eval seeds: `tuned_heuristic` mean_J=`{heur_eval['mean_J']}` (CVaR=`{heur_eval['cvar_025_J']}`, p95=`{heur_eval['p95_latency_ms']}ms`), "
            f"`full_rollout` mean_J=`{roll_eval['mean_J']}` (CVaR=`{roll_eval['cvar_025_J']}`, p95=`{roll_eval['p95_latency_ms']}ms`).",
            "",
            "Negative/marginal results are reported directly per ML Rule v2 #2.",
            "",
        ]
    )
    (out_root / "survival_table.md").write_text("\n".join(st_lines), encoding="utf-8", newline="\n")

    manifest_path = out_root / "MANIFEST.json"
    manifest_payload = {
        "schema": "witness_m3_ml_manifest_v1",
        "git_sha": git_sha,
        "config_hash": cfg_h,
        "compute_tier": tier,
        "tag": MODEL_TAG_SIMULATED,
        "weights_dir": str(weights_root.relative_to(ROOT).as_posix() if weights_root.is_relative_to(ROOT) else weights_root),
        "weights": manifest_files,
        "ood_detector": ood.to_dict(),
        "baselines": {"tuned_heuristic": heur_eval, "full_rollout": roll_eval},
        "survival": survival_rows,
    }
    manifest_path.write_text(json.dumps(manifest_payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[m3-ml] Complete! Wrote artifacts and survival_table.md to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
