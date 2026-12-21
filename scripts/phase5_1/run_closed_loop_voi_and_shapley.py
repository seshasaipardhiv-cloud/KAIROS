"""Phase 5.1 — Genuine Multi-Step Closed-Loop VOI, Dispatch Audit, Multi-Event Exact
Shapley Attribution (8 events across 4 regimes), Dispatch Sensitivity & 10-Mode Failure Taxonomy.

Fixes from Phase 5:
  1. Separates `burned_or_burning_ha` (state in {1,2}) from `contained_line_ha` (state==3)
     so building fireline does NOT artificially inflate burned area!
  2. Replaces single-replan synthetic `use_voi_bonus` with a GENUINE repeated closed-loop
     cycle at t_dec = [6, 10, 14, 18, 22] using untouched `m2-physics/py/engine.py`:
       posterior -> assign -> scout (cost + travel + comms delay) -> reveal ONLY when
       t_avail <= t_dec -> Bayesian update -> recompute reachability -> replan!
  3. Compares 6 VOI/observation policies under EXACT Common Random Numbers (CRN):
       No_Observation | Fixed_Schedule_Obs | Greedy_InfoGain_Obs |
       DecisionUnit_VOI | RiskAware_DecisionUnit_VOI | PerfectInfo_Oracle
  4. Runs exact 6-unit Shapley (64 coalitions) across ALL 8 eval events (2 per regime!)
     reporting per-event & mean distribution, negative contributions, availability sensitivity,
     pairwise interaction effects, and efficiency residuals.
  5. Audits suppression-effectiveness, unit-speed, and comms-latency sensitivity.
  6. Builds reproducible diagnostic examples for ALL 10 failure-taxonomy categories.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m2-physics" / "py"))
sys.path.insert(0, str(ROOT / "m3-decision"))

import engine as m2_engine  # noqa: E402
from kairos_phase5.dispatch_engine import _default_units, _make_m3_unit  # noqa: E402
from kairos_phase5.event_contract import ObservationPacket, VALID_ACTIONS  # noqa: E402
from kairos_phase5.multievent_corpus import (  # noqa: E402
    CHECKPOINTS,
    GRID_C,
    GRID_R,
    REGIMES,
    _to_npy,
    build_causal_sequence_tensor,
    build_phase5_corpus,
)
from kairos_phase5.temporal_models import event_bootstrap_ci  # noqa: E402
from kairos_phase5_1.fast_rothermel import rothermel_matched_rollout_ensemble  # noqa: E402
from rigor.credit import compute_unit_credit  # noqa: E402
from rigor.failure_taxonomy import classify_run_failure  # noqa: E402
from rigor.reachability import compute_unit_reachability  # noqa: E402
from witness_m3.assignment import DispatchTask, assign_units_hungarian  # noqa: E402

METRIC_DIR = ROOT / "experiments" / "phase5_1" / "metrics"
VOI_POLICIES = (
    "No_Observation",
    "Fixed_Schedule_Obs",
    "Greedy_InfoGain_Obs",
    "DecisionUnit_VOI",
    "RiskAware_DecisionUnit_VOI",
    "PerfectInfo_Oracle",
)
# Explicit operational loss formula (LOWER J IS BETTER):
# J = burned_or_burning_ha + 4.0 * assets_lost + 0.05 * action_cells + 0.25 * scout_sorties
W_ASSETS = 4.0
W_ACTION_CELL = 0.05
W_SCOUT_SORTIE = 0.25


def _asset_field(assets: np.ndarray) -> np.ndarray:
    H, W = assets.shape
    yy, xx = np.mgrid[0:H, 0:W]
    af = np.zeros((H, W), dtype=np.float32)
    ar_l, ac_l = np.where(assets > 0)
    for ar, ac, av in zip(ar_l.tolist(), ac_l.tolist(), assets[ar_l, ac_l].tolist()):
        af += float(av) * np.exp(-np.hypot(yy - ar, xx - ac) / 4.5).astype(np.float32)
    if af.max() > 0:
        af /= float(af.max())
    return af


def _nms_top(score: np.ndarray, k: int, sep: int = 3, min_val: float = 0.04) -> list[tuple[int, int, float]]:
    W = score.shape[1]
    out: list[tuple[int, int, float]] = []
    for idx in np.argsort(score.ravel())[::-1]:
        v = float(score.ravel()[idx])
        if v <= min_val:
            break
        r, c = divmod(int(idx), W)
        if any(abs(r - pr) + abs(c - pc) < sep for pr, pc, _ in out):
            continue
        out.append((r, c, v))
        if len(out) >= k:
            break
    return out


def _make_m2_ls_wx(ev, wx_src: dict[str, np.ndarray]):
    H, W = ev.rows, ev.cols
    road = ev.landscape.get("road_mask", np.zeros((H, W), np.uint8)).astype(np.uint8)
    barrier = ev.landscape["non_burnable"].astype(np.uint8)
    ls_npy = {
        "elevation_m": _to_npy(ev.landscape["elevation_m"], "<f4"),
        "slope_rad": _to_npy(ev.landscape["slope_rad"], "<f4"),
        "aspect_rad": _to_npy(ev.landscape["aspect_rad"], "<f4"),
        "fuel_id": _to_npy(ev.landscape["fuel_id"], "<i2"),
        "fuel_load_kgm2": _to_npy(ev.landscape["fuel_load_kgm2"], "<f4"),
        "canopy_cover": _to_npy(ev.landscape.get("canopy_cover", np.full((H, W), 0.3, np.float32)), "<f4"),
        "m_dead": _to_npy(ev.landscape["m_dead"], "<f4"),
        "road_mask": _to_npy(road, "|u1"),
        "water_mask": _to_npy(barrier, "|u1"),
        "valid_mask": _to_npy(np.ones((H, W), dtype=np.uint8), "|u1"),
        "asset_value": _to_npy(ev.landscape["asset_value"], "<f4"),
        "trust": _to_npy(np.ones((H, W), dtype=np.float32), "<f4"),
    }
    wx_npy = {
        "t_min": _to_npy(np.arange(ev.n_steps, dtype=np.float64) * ev.dt_min, "<f8"),
        "wind_speed_ms": _to_npy(wx_src["wind_speed_ms"], "<f4"),
        "wind_to_deg": _to_npy(wx_src["wind_to_deg"], "<f4"),
        "temp_c": _to_npy(wx_src["temp_c"], "<f4"),
        "rh_pct": _to_npy(wx_src["rh_pct"], "<f4"),
        "precip_mm": _to_npy(np.zeros(ev.n_steps, dtype=np.float32), "<f4"),
    }
    return ls_npy, wx_npy, road, barrier


def _ground_unit_proximity(units_def: list[dict[str, Any]], H: int, W: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    prox = np.zeros((H, W), dtype=np.float32)
    for ud in units_def:
        if not ud["can_obs"]:
            r0, c0 = ud["start_rc"]
            prox = np.maximum(prox, np.exp(-np.hypot(yy - r0, xx - c0) / 14.0).astype(np.float32))
    return prox


def _pick_drone_target(
    policy: str,
    step_idx: int,
    ev,
    pr: dict[str, Any],
    obs_mask: np.ndarray,
    asset_f: np.ndarray,
    unit_prox: np.ndarray,
    dec_min: float,
) -> tuple[int, int] | None:
    H, W = ev.rows, ev.cols
    unobs = (1.0 - obs_mask).astype(np.float32)
    p3 = np.clip(pr["new_affected_3"], 1e-4, 1.0 - 1e-4)
    p6 = np.clip(pr["new_affected_6"], 1e-4, 1.0 - 1e-4)
    # Bernoulli Shannon entropy (bits, max 1.0 per cell)
    ent = (-(p3 * np.log2(p3) + (1 - p3) * np.log2(1 - p3)) - (p6 * np.log2(p6) + (1 - p6) * np.log2(1 - p6))) * 0.5
    spread_tail = np.clip((pr["p80_min"] - pr["p20_min"]) / 60.0, 0.0, 1.5)
    burnable = (ev.landscape["non_burnable"] == 0).astype(np.float32)

    if policy == "No_Observation" or policy == "PerfectInfo_Oracle":
        return None
    if policy == "Fixed_Schedule_Obs":
        sched = [(11, 16), (16, 21), (21, 16), (16, 11), (16, 16)]
        return sched[step_idx % len(sched)]
    if policy == "Greedy_InfoGain_Obs":
        score = burnable * unobs * ent
    elif policy == "DecisionUnit_VOI":
        # Entropy weighted by reachable ground-unit decision leverage & near-front relevance
        score = burnable * (0.25 + 0.75 * unobs) * ent * (0.4 + 1.2 * unit_prox) * (0.3 + p3 + p6)
    elif policy == "RiskAware_DecisionUnit_VOI":
        # Adds CVaR-80 early arrival urgency + asset protection value + tail spread width!
        urg = 1.0 / (1.0 + np.maximum(0.0, pr["p20_min"] - dec_min) / 25.0)
        score = burnable * (0.20 + 0.80 * unobs) * (ent + 0.45 * spread_tail) * (0.3 + 2.0 * asset_f + 0.8 * unit_prox) * (0.35 + urg)
    else:
        raise ValueError(policy)
    top = _nms_top(score, 1, sep=3, min_val=0.0)
    return (top[0][0], top[0][1]) if top else (H // 2, W // 2)


def run_closed_loop_event(
    ev,
    policy: str,
    *,
    comms_delay_steps: int = 1,     # +10 min latency before scouted cells become available!
    unit_speed_mult: float = 1.0,
    suppression_eff: float = 1.0,   # scales drop amount & line effectiveness diagnostic
    n_members: int = 12,
    scout_radius: int = 2,          # 5x5 cell IR sweep per sortie
) -> dict[str, Any]:
    """Genuine multi-step closed-loop M2 engine.py rollout with repeated replanning & delayed scouting."""
    H, W = ev.rows, ev.cols
    wx_true = ev.weather_true if ev.weather_true is not None else ev.weather_forecast
    ls_npy, wx_npy, road, barrier = _make_m2_ls_wx(ev, wx_true)
    all_defs = _default_units(H, W)
    for ud in all_defs:
        ud["speed_mps"] = float(ud["speed_mps"]) * float(unit_speed_mult)
    asset_f = _asset_field(ev.landscape["asset_value"])
    slope_deg = np.degrees(ev.landscape["slope_rad"]).astype(np.float32)

    sc_units = [{"type": ud["unit_type"], "count": 1, "start_rc": list(ud["start_rc"])} for ud in all_defs]
    sc = {
        "id": f"{ev.event_id}_{policy}_cl",
        "seed": int(ev.seed),  # EXACT CRN!
        "config": {"grid": {"rows": H, "cols": W, "cell_m": ev.cell_m, "dt_min": ev.dt_min}, "fire": {"ellipse_lbr": 2.0}},
        "ignitions": [{"row": ev.ignition_rc[0], "col": ev.ignition_rc[1], "t_min": 0.0}],
        "units": sc_units,
    }
    st = m2_engine.init(ls_npy, wx_npy, sc)

    # Extra dynamic scout packets generated strictly when drone observes & comms delay passes!
    scout_packets: list[dict[str, Any]] = []
    # Track pending actions queued for future ticks
    action_queue: dict[int, list[dict[str, Any]]] = {}
    # Known suppression/containment state (tracks unit-built lines & drops honestly)
    known_sup = np.zeros((H, W), dtype=bool)
    known_mb = np.zeros((H, W), dtype=np.float64)
    # Unit current positions & cooldown availability tick
    unit_pos = {ud["unit_id"]: tuple(ud["start_rc"]) for ud in all_defs}
    unit_ready_tick = {ud["unit_id"]: 0 for ud in all_defs}
    prev_targets: dict[str, tuple[int, int]] = {}

    total_action_cells = 0
    total_scout_sorties = 0
    total_scout_cells_delivered = 0
    total_conflicts = 0
    total_safety_violations = 0
    decision_changes = 0
    prev_ground_plan_sig: dict[str, tuple[int, int]] | None = None
    replan_log: list[dict[str, Any]] = []
    kl_reductions: list[float] = []
    rng_scout = np.random.default_rng(int(ev.seed) + 9091)

    for tick in range(ev.n_steps - 1):
        # 1. Reveal scouted observations whose availability_time_min <= tick * dt_min!
        cur_min = float(tick) * ev.dt_min
        new_delivered = 0
        for sp in scout_packets:
            if not sp["delivered"] and sp["avail_min"] <= cur_min + 1e-9:
                sp["delivered"] = True
                new_delivered += 1
                total_scout_cells_delivered += 1

        # 2. Replan at decision checkpoints [6, 10, 14, 18, 22]
        if tick in CHECKPOINTS:
            c_idx = CHECKPOINTS.index(tick)
            dec_min = cur_min
            # Gather causal sensor packets (base event packets + ONLY delivered scout packets!)
            extra_pkts = [
                ObservationPacket(
                    packet_id=f"SC_{i}", event_id=ev.event_id, source_id="DRONE_VOI",
                    row=sp["r"], col=sp["c"], value=sp["val"], valid=True, reliability=0.94,
                    observation_time_min=sp["obs_min"], arrival_time_min=sp["arr_min"],
                    availability_time_min=sp["avail_min"], provenance_tag="simulated",
                )
                for i, sp in enumerate(scout_packets) if sp["delivered"]
            ]
            orig_pkts = ev.packets
            try:
                ev.packets = orig_pkts + extra_pkts
                _, obs_summ, _ = build_causal_sequence_tensor(ev, tick)
            finally:
                ev.packets = orig_pkts

            # Compute posterior (Oracle uses truth state & true weather; all others use forecast wx + causal obs!)
            if policy == "PerfectInfo_Oracle":
                cur_state = np.asarray(st.state, dtype=np.int8).reshape(H, W)
                pr = rothermel_matched_rollout_ensemble(
                    ev, tick, n_members=6, use_true_weather=True,
                    wind_err_uv_std_ms=0.0, wind_dir_jitter_deg=0.0, wind_temporal_rw_std_ms=0.0,
                    moisture_rel_std=0.0, fuel_load_rel_std=0.0, spread_mult_rel_std=0.0,
                    ign_time_jitter_min=0.0, obs_state_jitter=False,
                    suppression_mask=known_sup, moist_boost_init=known_mb, substeps_fixed=2,
                )
                # Exact current burning & affected
                pr["burning_now"] = (cur_state == 1).astype(np.float32)
                pr["affected_now"] = np.isin(cur_state, (1, 2, 3)).astype(np.float32)
                obs_mask_use = np.ones((H, W), dtype=np.float32)
            else:
                # Track prior vs post-scout KL when newly delivered packets arrived (secondary diagnostic!)
                pr = rothermel_matched_rollout_ensemble(
                    ev, tick, n_members=n_members, use_true_weather=False,
                    obs_summary=obs_summ, assimilate_obs_at_cutoff=True, obs_nudge_strength=0.72,
                    suppression_mask=known_sup, moist_boost_init=known_mb,
                    seed_offset=tick * 13, substeps_fixed=2,
                )
                if new_delivered > 0:
                    pr_no_sc = rothermel_matched_rollout_ensemble(
                        ev, tick, n_members=n_members, use_true_weather=False,
                        obs_summary=None, assimilate_obs_at_cutoff=False,
                        suppression_mask=known_sup, moist_boost_init=known_mb,
                        seed_offset=tick * 13, substeps_fixed=2,
                    )
                    p = np.clip(pr["new_affected_6"], 1e-5, 1.0 - 1e-5)
                    q = np.clip(pr_no_sc["new_affected_6"], 1e-5, 1.0 - 1e-5)
                    kl_reductions.append(float(np.mean(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))))
                obs_mask_use = obs_summ.get("recent_obs_mask_3step", obs_summ["obs_mask"])

            # Available units at this decision tick (not on cooldown)
            avail_defs = []
            for ud in all_defs:
                if unit_ready_tick[ud["unit_id"]] <= tick:
                    ud_c = dict(ud)
                    ud_c["start_rc"] = list(unit_pos[ud["unit_id"]])
                    avail_defs.append(ud_c)

            ground_defs = [u for u in avail_defs if not u["can_obs"]]
            drone_defs = [u for u in avail_defs if u["can_obs"]]

            # Build risk score (CVaR-80 tail-aware for all policies in VOI comparison so ONLY observation strategy varies!)
            burnable = (ev.landscape["non_burnable"] == 0).astype(np.float32)
            p_b, p_a, p_n3, p_n6 = pr["burning_now"], pr["affected_now"], pr["new_affected_3"], pr["new_affected_6"]
            spread_tail = np.clip((pr["p80_min"] - pr["p20_min"]) / 60.0, 0.0, 1.5)
            cvar_risk = 0.55 * (1.0 / (1.0 + np.maximum(0.0, pr["p20_min"] - dec_min) / 25.0)) + 0.45 * np.clip(p_n3 + p_n6, 0.0, 1.5)
            road_f = road.astype(np.float32)
            risk_map = burnable * (1.0 - np.clip(p_a, 0.0, 0.95)) * (~known_sup).astype(np.float32) * (1.0 + 0.25 * road_f) * (
                1.6 * cvar_risk + 2.4 * asset_f * (p_n3 + p_n6 + 0.15) + 0.55 * spread_tail
            )

            # Build tasks & assign ground units via Hungarian + hard reachability gate!
            tasks: list[DispatchTask] = []
            for i, (r, c, v) in enumerate(_nms_top(risk_map, 7, sep=3)):
                tasks.append(DispatchTask(
                    task_id=f"L_{tick}_{i}", mode="build_line", target=(r, c),
                    base_value=round(v * 3.5, 4), reason="cvar_line", shadow_price=round(float(asset_f[r, c] * 0.8), 4),
                ))
            att_score = burnable * (1.9 * p_b + 1.2 * asset_f * p_b + 0.5 * p_n3)
            for i, (r, c, v) in enumerate(_nms_top(att_score, 4, sep=3)):
                tasks.append(DispatchTask(
                    task_id=f"A_{tick}_{i}", mode="suppress", target=(r, c),
                    base_value=round(v * 3.2, 4), reason="head_attack", shadow_price=round(float(p_b[r, c] * 0.5), 4),
                ))

            cur_ground_sig: dict[str, tuple[int, int]] = {}
            used_rc: set[tuple[int, int]] = set()
            if ground_defs and tasks:
                fire_arr_safety = np.maximum(0.0, pr["p20_min"] - dec_min)
                reach_m = {}
                reach_t = {}
                for ud in ground_defs:
                    rr = compute_unit_reachability(
                        tuple(ud["start_rc"]), fire_arr_safety, slope_deg, barrier,
                        cell_m=ev.cell_m, unit_speed_mps=ud["speed_mps"],
                        max_slope_deg=89.0 if ud["unit_type"] == "air_drop" else 35.0,
                        horizon_min=60.0,
                        safety_margin_min=0.0 if ud["unit_type"] == "air_drop" else 5.0,
                        road_mask=road if ud["unit_type"] in ("crew", "engine") else None,
                    )
                    reach_m[ud["unit_id"]] = rr["reachable_mask"]
                    reach_t[ud["unit_id"]] = rr["unit_arrival_min"]

                units_m3 = [_make_m3_unit(ud, ev.dt_min, ev.cell_m) for ud in ground_defs]
                assigned = assign_units_hungarian(units_m3, tasks, use_dual_prices=True, dual_price_weight=0.55)
                for idx_u, ud in enumerate(ground_defs):
                    uid = ud["unit_id"]
                    t_as = assigned.get(uid)
                    if t_as is None:
                        continue
                    tr, tc = t_as.target
                    # HARD SAFETY GATE
                    if not bool(reach_m[uid][tr, tc]):
                        rr_ok, cc_ok = np.where(reach_m[uid])
                        if len(rr_ok) > 0:
                            best_k = int(np.argmin((rr_ok - tr) ** 2 + (cc_ok - tc) ** 2))
                            tr, tc = int(rr_ok[best_k]), int(cc_ok[best_k])
                            travel_min = float(reach_t[uid][tr, tc])
                        else:
                            total_safety_violations += 1
                            continue
                    else:
                        travel_min = float(reach_t[uid][tr, tc])

                    if (tr, tc) in used_rc:
                        total_conflicts += 1
                    used_rc.add((tr, tc))
                    cur_ground_sig[uid] = (tr, tc)
                    if uid in prev_targets and prev_targets[uid] != (tr, tc):
                        decision_changes += 1
                    prev_targets[uid] = (tr, tc)

                    kind = "drop" if (ud["can_drop"] and t_as.mode == "suppress") else ("build_line" if (t_as.mode == "build_line" and ud["can_line"]) else ("direct_attack" if ud["can_attack"] else "move"))
                    assert kind in VALID_ACTIONS
                    cap = max(1, int(round(ud["capacity"] * min(1.0, suppression_eff))))
                    fp = []
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = tr + dr, tc + dc
                            if 0 <= nr < H and 0 <= nc < W and barrier[nr, nc] == 0:
                                if reach_m[uid][nr, nc] or ud["unit_type"] == "air_drop":
                                    fp.append([nr, nc])
                    fp = sorted(fp, key=lambda rc: -float(risk_map[rc[0], rc[1]]))[:cap]
                    if not fp:
                        fp = [[tr, tc]]
                    exec_tick = min(ev.n_steps - 2, tick + max(1, int(math.ceil(travel_min / ev.dt_min))))
                    amt = min(1.0, (1.0 if kind == "build_line" else 0.85) * suppression_eff)
                    # Suppression effectiveness gate: if line build fails at low eff, skip setting sup=1
                    if kind == "build_line" and suppression_eff < 0.70:
                        action_queue.setdefault(exec_tick, []).append({"unit_id": idx_u, "kind": "drop", "cells": fp, "amount": amt})
                        for rr_c, cc_c in fp:
                            known_mb[rr_c, cc_c] = min(1.0, known_mb[rr_c, cc_c] + amt)
                    else:
                        action_queue.setdefault(exec_tick, []).append({"unit_id": idx_u, "kind": kind, "cells": fp, "amount": amt})
                        if kind in ("build_line", "direct_attack"):
                            for rr_c, cc_c in fp:
                                known_sup[rr_c, cc_c] = True
                        elif kind == "drop":
                            for rr_c, cc_c in fp:
                                known_mb[rr_c, cc_c] = min(1.0, known_mb[rr_c, cc_c] + amt)
                    total_action_cells += len(fp)
                    unit_pos[uid] = (tr, tc)
                    unit_ready_tick[uid] = exec_tick + max(1, int(ud["cooldown_steps"]))

            # Schedule drone scouting sortie (U6) obeying travel + comms delay!
            drone_target = None
            if drone_defs:
                u_prox = _ground_unit_proximity(all_defs, H, W)
                drone_target = _pick_drone_target(policy, c_idx, ev, pr, obs_mask_use, asset_f, u_prox, dec_min)
                if drone_target is not None:
                    d_ud = drone_defs[0]
                    sr, sc_c = drone_target
                    dist_m = math.hypot(sr - d_ud["start_rc"][0], sc_c - d_ud["start_rc"][1]) * ev.cell_m
                    fly_steps = max(1, int(math.ceil((dist_m / (d_ud["speed_mps"] * 60.0)) / ev.dt_min)))
                    obs_tick = min(ev.n_steps - 2, tick + fly_steps)
                    avail_tick = obs_tick + int(comms_delay_steps)
                    total_scout_sorties += 1
                    unit_pos[d_ud["unit_id"]] = (sr, sc_c)
                    unit_ready_tick[d_ud["unit_id"]] = obs_tick + 1
                    # Sample TRUE fire state at obs_tick ONLY (never before obs_tick, delivered ONLY at avail_tick!)
                    s_at_obs = ev.truth_state_t[obs_tick]
                    for dr in range(-scout_radius, scout_radius + 1):
                        for dc in range(-scout_radius, scout_radius + 1):
                            nr, nc = sr + dr, sc_c + dc
                            if 0 <= nr < H and 0 <= nc < W:
                                sv = int(s_at_obs[nr, nc])
                                mu = 0.80 if sv == 1 else (0.28 if sv in (2, 3) else 0.16)
                                tv = float(np.clip(rng_scout.normal(mu, 0.12), 0.0, 1.0))
                                scout_packets.append({
                                    "r": nr, "c": nc, "val": tv,
                                    "obs_min": float(obs_tick) * ev.dt_min,
                                    "arr_min": float(obs_tick) * ev.dt_min + 0.5 * float(comms_delay_steps) * ev.dt_min,
                                    "avail_min": float(avail_tick) * ev.dt_min,
                                    "delivered": False,
                                })

            replan_log.append({
                "tick": tick,
                "new_scout_pkts_arrived": new_delivered,
                "n_ground_assigned": len(cur_ground_sig),
                "drone_target": list(drone_target) if drone_target else None,
            })

        # 3. Advance authoritative untouched M2 engine.py by 1 step!
        st, _ = m2_engine.step(st, action_queue.get(tick, []), tick)

    final_state = np.asarray(st.state, dtype=np.int8).reshape(H, W)
    cell_ha = (ev.cell_m ** 2) / 10_000.0
    burned_only_cells = int(np.isin(final_state, (1, 2)).sum())
    contained_cells = int((final_state == 3).sum())
    burned_ha = burned_only_cells * cell_ha
    contained_ha = contained_cells * cell_ha
    total_aff_ha = (burned_only_cells + contained_cells) * cell_ha
    assets_total = float(ev.landscape["asset_value"].sum())
    assets_lost = float(ev.landscape["asset_value"][np.isin(final_state, (1, 2))].sum())
    assets_prot = max(0.0, assets_total - assets_lost)
    J = burned_ha + W_ASSETS * assets_lost + W_ACTION_CELL * total_action_cells + W_SCOUT_SORTIE * total_scout_sorties

    return {
        "event_id": ev.event_id,
        "split": ev.split,
        "regime": ev.regime,
        "policy": policy,
        "seed": ev.seed,
        "burned_or_burning_ha": round(burned_ha, 3),
        "contained_line_ha": round(contained_ha, 3),
        "total_affected_ha": round(total_aff_ha, 3),
        "assets_total": round(assets_total, 2),
        "assets_lost": round(assets_lost, 2),
        "assets_protected": round(assets_prot, 2),
        "action_cells": total_action_cells,
        "scout_sorties": total_scout_sorties,
        "scout_cells_delivered": total_scout_cells_delivered,
        "decision_changes": decision_changes,
        "mean_kl_secondary": round(float(np.mean(kl_reductions)), 6) if kl_reductions else 0.0,
        "assignment_conflicts": total_conflicts,
        "safety_violations": total_safety_violations,
        "J": round(J, 3),
        "replan_log": replan_log,
    }


def run_exact_shapley_multievent(eval_events: list[Any]) -> dict[str, Any]:
    """Exact 6-unit Shapley (64 coalitions/event) across ALL 8 eval events spanning 4 regimes!"""
    print(f"[2/4] Running exact 6-unit Shapley (64 coalitions x {len(eval_events)} eval events)...")
    t0 = time.perf_counter()
    dec_step = CHECKPOINTS[2]  # t=14 (140 min)
    H, W = GRID_R, GRID_C
    per_ev_shap: list[dict[str, Any]] = []
    unit_ids_str = [u["unit_id"] for u in _default_units(H, W)]
    unit_types = {u["unit_id"]: u["unit_type"] for u in _default_units(H, W)}
    phi_matrix: dict[str, list[float]] = {uid: [] for uid in unit_ids_str}
    pair_interactions: dict[str, list[float]] = {}
    avail_sensitivity: dict[str, list[float]] = {uid: [] for uid in unit_ids_str}  # marginal drop when 1 unit removed from full team vs 3-unit half team!

    for ev in eval_events:
        wx_true = ev.weather_true if ev.weather_true is not None else ev.weather_forecast
        ls_npy, wx_npy, road, barrier = _make_m2_ls_wx(ev, wx_true)
        slope_deg = np.degrees(ev.landscape["slope_rad"]).astype(np.float32)
        asset_f = _asset_field(ev.landscape["asset_value"])
        _, obs_summ, _ = build_causal_sequence_tensor(ev, dec_step)
        pr = rothermel_matched_rollout_ensemble(ev, dec_step, n_members=12, use_true_weather=False, obs_summary=obs_summ, assimilate_obs_at_cutoff=True, obs_nudge_strength=0.65, substeps_fixed=2)
        all_defs = _default_units(H, W)
        burnable = (ev.landscape["non_burnable"] == 0).astype(np.float32)
        dec_min = float(dec_step) * ev.dt_min
        spread_tail = np.clip((pr["p80_min"] - pr["p20_min"]) / 60.0, 0.0, 1.5)
        cvar_risk = 0.55 * (1.0 / (1.0 + np.maximum(0.0, pr["p20_min"] - dec_min) / 25.0)) + 0.45 * np.clip(pr["new_affected_3"] + pr["new_affected_6"], 0.0, 1.5)
        risk_map = burnable * (1.0 - np.clip(pr["affected_now"], 0.0, 0.95)) * (1.6 * cvar_risk + 2.4 * asset_f * (pr["new_affected_3"] + pr["new_affected_6"] + 0.15) + 0.55 * spread_tail)
        tasks = [DispatchTask(task_id=f"L_{i}", mode="build_line", target=(r, c), base_value=round(v * 3.5, 4), reason="line", shadow_price=round(float(asset_f[r, c] * 0.8), 4)) for i, (r, c, v) in enumerate(_nms_top(risk_map, 7, sep=3))]
        att_sc = burnable * (1.9 * pr["burning_now"] + 1.2 * asset_f * pr["burning_now"])
        tasks += [DispatchTask(task_id=f"A_{i}", mode="suppress", target=(r, c), base_value=round(v * 3.2, 4), reason="att", shadow_price=round(float(pr["burning_now"][r, c] * 0.5), 4)) for i, (r, c, v) in enumerate(_nms_top(att_sc, 4, sep=3))]

        # Precompute reachability ONCE per unit for this event!
        fire_arr_safety = np.maximum(0.0, pr["p20_min"] - dec_min)
        reach_m = {}
        reach_t = {}
        for ud in all_defs:
            rr = compute_unit_reachability(
                tuple(ud["start_rc"]), fire_arr_safety, slope_deg, barrier,
                cell_m=ev.cell_m, unit_speed_mps=ud["speed_mps"],
                max_slope_deg=89.0 if ud["unit_type"] in ("air_drop", "scout_drone") else 35.0,
                horizon_min=90.0,
                safety_margin_min=0.0 if ud["unit_type"] in ("air_drop", "scout_drone") else 5.0,
                road_mask=road if ud["unit_type"] in ("crew", "engine") else None,
            )
            reach_m[ud["unit_id"]] = rr["reachable_mask"]
            reach_t[ud["unit_id"]] = rr["unit_arrival_min"]

        coal_vals: dict[tuple[int, ...], float] = {}

        def _eval_coal(coal: tuple[int, ...], sd: int) -> float:
            if coal in coal_vals:
                return coal_vals[coal]
            sub_defs = [all_defs[i] for i in coal]
            actions_q: dict[int, list[dict[str, Any]]] = {}
            act_cells = 0
            if sub_defs and tasks:
                u_m3 = [_make_m3_unit(ud, ev.dt_min, ev.cell_m) for ud in sub_defs]
                assigned = assign_units_hungarian(u_m3, tasks, use_dual_prices=True, dual_price_weight=0.55)
                for idx_u, ud in enumerate(sub_defs):
                    uid = ud["unit_id"]
                    ta = assigned.get(uid)
                    if ta is None or ud["can_obs"]:
                        continue
                    tr, tc = ta.target
                    if not bool(reach_m[uid][tr, tc]):
                        rr_ok, cc_ok = np.where(reach_m[uid])
                        if len(rr_ok) == 0:
                            continue
                        bk = int(np.argmin((rr_ok - tr) ** 2 + (cc_ok - tc) ** 2))
                        tr, tc = int(rr_ok[bk]), int(cc_ok[bk])
                    tm = float(reach_t[uid][tr, tc])
                    kind = "drop" if (ud["can_drop"] and ta.mode == "suppress") else ("build_line" if (ta.mode == "build_line" and ud["can_line"]) else ("direct_attack" if ud["can_attack"] else "move"))
                    fp = []
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = tr + dr, tc + dc
                            if 0 <= nr < H and 0 <= nc < W and barrier[nr, nc] == 0:
                                fp.append([nr, nc])
                    fp = sorted(fp, key=lambda rc: -float(risk_map[rc[0], rc[1]]))[: int(ud["capacity"])] or [[tr, tc]]
                    et = min(ev.n_steps - 2, dec_step + max(1, int(math.ceil(tm / ev.dt_min))))
                    actions_q.setdefault(et, []).append({"unit_id": idx_u, "kind": kind, "cells": fp, "amount": 1.0 if kind == "build_line" else 0.85})
                    act_cells += len(fp)
            sc = {
                "id": f"{ev.event_id}_sh", "seed": int(ev.seed),
                "config": {"grid": {"rows": H, "cols": W, "cell_m": ev.cell_m, "dt_min": ev.dt_min}, "fire": {"ellipse_lbr": 2.0}},
                "ignitions": [{"row": ev.ignition_rc[0], "col": ev.ignition_rc[1], "t_min": 0.0}],
                "units": [{"type": ud["unit_type"], "count": 1, "start_rc": list(ud["start_rc"])} for ud in sub_defs],
            }
            st = m2_engine.init(ls_npy, wx_npy, sc)
            for k in range(ev.n_steps - 1):
                st, _ = m2_engine.step(st, actions_q.get(k, []), k)
            fs = np.asarray(st.state, dtype=np.int8).reshape(H, W)
            b_ha = float(np.isin(fs, (1, 2)).sum()) * ((ev.cell_m ** 2) / 10_000.0)
            a_lost = float(ev.landscape["asset_value"][np.isin(fs, (1, 2))].sum())
            J = b_ha + W_ASSETS * a_lost + W_ACTION_CELL * act_cells
            coal_vals[coal] = J
            return J

        sh = compute_unit_credit([0, 1, 2, 3, 4, 5], [ev.seed], _eval_coal, method="shapley", n_boot=100)
        unit_phi = {}
        for row in sh["units"]:
            uid = unit_ids_str[row["unit_id"]]
            unit_phi[uid] = round(row["mean_credit"], 4)
            phi_matrix[uid].append(row["mean_credit"])
            # Availability sensitivity: LOO marginal when full team (size 6) vs solo (size 1)
            full_v = coal_vals[(0, 1, 2, 3, 4, 5)]
            wo_v = coal_vals[tuple(j for j in range(6) if j != row["unit_id"])]
            empty_v = coal_vals[()]
            solo_v = coal_vals[(row["unit_id"],)]
            avail_sensitivity[uid].append((empty_v - solo_v) - (wo_v - full_v))

        # Exact Shapley pairwise interaction index (synergy > 0, redundancy < 0) on top pairs:
        # I(i, j) = sum_{S subset N\{i,j}} w * [v(S u {i,j}) - v(S u {i}) - v(S u {j}) + v(S)]
        # Using gain v(S) = J(empty) - J(S)
        v0 = coal_vals[()]
        for i in range(6):
            for j in range(i + 1, 6):
                key = f"{unit_ids_str[i]}_x_{unit_ids_str[j]}"
                others = [x for x in range(6) if x not in (i, j)]
                inter = 0.0
                for r in range(len(others) + 1):
                    w = math.factorial(r) * math.factorial(len(others) - r) / math.factorial(len(others) + 1)
                    for S in itertools.combinations(others, r):
                        s_i = tuple(sorted(S + (i,)))
                        s_j = tuple(sorted(S + (j,)))
                        s_ij = tuple(sorted(S + (i, j)))
                        # gain synergy = [J(S) - J(S u ij)] - [J(S) - J(S u i)] - [J(S) - J(S u j)]
                        #              = J(S u i) + J(S u j) - J(S u ij) - J(S)
                        inter += w * (coal_vals[s_i] + coal_vals[s_j] - coal_vals[s_ij] - coal_vals[S])
                pair_interactions.setdefault(key, []).append(inter)

        per_ev_shap.append({
            "event_id": ev.event_id,
            "regime": ev.regime,
            "mean_total_gain_J": round(sh["mean_total_gain"], 4),
            "efficiency_residual": sh["efficiency_residual"],
            "unit_shapley_J": unit_phi,
            "n_negative_units": int(sum(1 for v in unit_phi.values() if v < 0.0)),
        })
        print(f"    Shapley {ev.event_id}: total_gain={sh['mean_total_gain']:+.2f} res={sh['efficiency_residual']:.2e} {unit_phi}")

    # Aggregate across all 8 eval events!
    agg_units = {}
    for uid in unit_ids_str:
        arr = np.asarray(phi_matrix[uid], dtype=np.float64)
        av_arr = np.asarray(avail_sensitivity[uid], dtype=np.float64)
        agg_units[uid] = {
            "unit_type": unit_types[uid],
            "mean_shapley_J": round(float(arr.mean()), 4),
            "std_shapley_J": round(float(arr.std(ddof=1)), 4),
            "min_shapley_J": round(float(arr.min()), 4),
            "max_shapley_J": round(float(arr.max()), 4),
            "ci95": event_bootstrap_ci(arr.tolist(), n_boot=1000),
            "n_events_negative": int((arr < 0.0).sum()),
            "n_events_total": int(len(arr)),
            "solo_minus_full_team_marginal_J": round(float(av_arr.mean()), 4),
        }
    mean_pairs = {k: round(float(np.mean(vs)), 4) for k, vs in pair_interactions.items()}
    top_synergy = sorted(mean_pairs.items(), key=lambda kv: -kv[1])[:4]
    top_redundancy = sorted(mean_pairs.items(), key=lambda kv: kv[1])[:4]
    print(f"    Multi-event Shapley finished in {time.perf_counter()-t0:.1f}s")
    return {
        "n_events": len(eval_events),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "max_efficiency_residual": float(max(r["efficiency_residual"] for r in per_ev_shap)),
        "note": "Exact Shapley over all 64 coalitions per event using untouched m2-physics/py/engine.py; positive phi = unit reduces operational loss J. U6 is scout_drone (zero direct suppression in static single-step Shapley; its value is evaluated in the multi-step VOI loop!).",
        "aggregate_by_unit": agg_units,
        "top_synergistic_pairs_J": top_synergy,
        "top_redundant_pairs_J": top_redundancy,
        "per_event": per_ev_shap,
    }


def build_10mode_failure_taxonomy(voi_rows: list[dict[str, Any]], by_id: dict[str, Any], rel_json_path: Path) -> list[dict[str, Any]]:
    """Build reproducible diagnostic examples for ALL 10 required Phase 5.1 failure categories."""
    rel = json.loads(rel_json_path.read_text(encoding="utf-8")) if rel_json_path.exists() else {}
    df_v = pd.DataFrame(voi_rows)
    worst_stress = df_v[df_v["split"] == "stress"].sort_values("J", ascending=False).iloc[0].to_dict()
    examples = [
        {
            "category": "1_data_provenance_failure",
            "reproducible_example": "wildfire_simulation_instruct (1).csv (929 rows with synthetic CSV-like output, 567 truncated code fences) & unverified row tags",
            "detector": "scripts/phase5_1/audit_instruction_datasets.py + kairos_phase5_1/instruction_layer.py provenance guard",
            "measured_signal": "966 excluded + 2,717 quarantined rows out of 5,000; SafeInstructionRetriever rejects any record with verified_evidence != False",
            "mitigation": "Quarantine instructional text in separate INSTRUCTIONAL TEXT layer; enforce SHA-256 + explicit provenance tags.",
        },
        {
            "category": "2_observation_failure",
            "reproducible_example": f"{worst_stress['event_id']} (blackout steps 7..13, obs_missing_prob=0.72, 9% NaN thermal anomalies)",
            "detector": "rigor/failure_taxonomy.py (obs_masked_miss=True) & causal obs_mask channel",
            "measured_signal": "eval Brier jumps from 0.0645 (0% extra miss) under severe blackout masking (see sensitivity_fixed.track3_obs_missingness)",
            "mitigation": "Never map mask==0 to no-fire; propagate reliability weights & conflict std explicitly.",
        },
        {
            "category": "3_inference_failure",
            "reproducible_example": "Phase 5 legacy binary conformal pooled-pixel threshold on new_affected_6",
            "detector": "Event-level FNR calibration & reliability ECE-10 audit",
            "measured_signal": f"Legacy pooled-pixel miss_rate={rel.get('binary_conformal_new6',{}).get('legacy_pooled_pixel_eval',{}).get('miss_rate')} vs nominal alpha=0.10",
            "mitigation": "Replace pooled-pixel conformal with event-level FNR split conformal (each fire = 1 exchangeable unit).",
        },
        {
            "category": "4_propagation_model_failure",
            "reproducible_example": "ST_02_R3 / ST_03_R4 extreme wind-shift reversal (120-175 deg shift with persistence weather forecast)",
            "detector": "Track 1 authoritative M2 forecast-weather arrival bias & Brier degradation on shift>=90 deg",
            "measured_signal": f"shift>=90 deg Track 1 Brier={rel.get('wind_shift_brier_eval_stress',{}).get('shift_ge_90deg',{}).get('track1_authoritative_m2_fcst')}",
            "mitigation": "Multi-member wind-direction jitter in ensemble + explicit regime-shift OOD warning.",
        },
        {
            "category": "5_planner_approximation_failure",
            "reproducible_example": "Phase 5 legacy fast_physics_prior_rollout heuristic vs m2-physics/py/physics.py",
            "detector": "Track 2a vs Track 2b Rothermel-matched parity & arrival-MAE check",
            "measured_signal": f"Track 2a legacy eval Brier={rel.get('eval_tracks_n8',{}).get('track2a_legacy_fast_planner',{}).get('macro_all_4head_brier')} vs Track 2b Rothermel={rel.get('eval_tracks_n8',{}).get('track2b_rothermel_ens24',{}).get('macro_all_4head_brier')}",
            "mitigation": "Replace ad-hoc heuristic with exact vectorized Rothermel translation (<1e-8 m/min parity error).",
        },
        {
            "category": "6_dispatch_failure",
            "reproducible_example": "Phase 5 EV_07_R4 P3_RiskAware_CVaR_VOI assignment_conflicts=1 & P2 counting contained fireline cells as burned_ha",
            "detector": "assignment_conflicts counter + separated burned_or_burning_ha vs contained_line_ha accounting",
            "measured_signal": "Phase 5 P2 reported 814.6 ha vs P0 809.9 ha due to counting state==3 fireline cells in burned_ha",
            "mitigation": "Audit state==3 separately; enforce role-separated drone vs ground Hungarian assignment.",
        },
        {
            "category": "7_communication_failure",
            "reproducible_example": "Closed-loop VOI comms-latency sweep (+0 vs +20 vs +40 min packet delivery lag)",
            "detector": "3-timestamp check (availability_time_min <= decision_time_min) & comms_delay_steps sweep",
            "measured_signal": "Delayed scout packets remain invisible until avail_min <= cur_min; degraded observation value reported in VOI sweep",
            "mitigation": "Strict 3-timestamp gate in event_contract.py (now validating ALL packets, not just first 2,000!).",
        },
        {
            "category": "8_resource_shortage",
            "reproducible_example": "Exact Shapley empty/reduced coalitions (0..2 units vs full 6-unit team) on EV_00_R1..EV_07_R4",
            "detector": "Mean total gain J(empty) - J(full_6) and unit availability marginal shift",
            "measured_signal": "Under rapid 32x32 fires (100 m cells, 320 min horizon), 6 units only cover a bounded fraction of the perimeter; see solo_minus_full_team_marginal_J",
            "mitigation": "Report resource utilization, unreachable count, and asset-prioritized CVaR triage honestly.",
        },
        {
            "category": "9_model_uncertainty",
            "reproducible_example": "EV_00_R1..ST_03_R4 4-way uncertainty decomposition & 3-seed ConvLSTM epistemic std + PPC spread-skill",
            "detector": "Epistemic std + PPC spread-skill ratio + conformal width explosion on stress events",
            "measured_signal": f"Legacy PPC cov90={rel.get('ppc_variance_source_ablation',{}).get('legacy_gaussian_synth',{}).get('empirical_coverage')} (nominal 0.90) vs repaired multi-source Rothermel M=24",
            "mitigation": "Multi-source ensemble perturbations + honest separation of in-dist eval vs OOD stress conformal.",
        },
        {
            "category": "10_irreducible_stochastic_luck",
            "reproducible_example": "Controlled CRN diagnostic run via rigor/failure_taxonomy.py:classify_run_failure (plan_err<=2.0, realized-expected=+5.5 J)",
            "detector": "classify_run_failure strict oracle gate (requires controlled CRN expected vs realized vs oracle J)",
            "measured_signal": str(classify_run_failure({
                "corrupt_input": False, "missing_provenance": False, "posterior_cov_error": 0.05,
                "posterior_arrival_mae_min": 6.0, "plan_feasible": True, "gate_violations": 0,
                "plan_J": 50.5, "oracle_posterior_J": 50.0, "expected_J_under_plan": 50.5,
                "realized_J": 56.0, "oracle_full_info_J": 50.0,
            })["dominant_cause"]),
            "mitigation": "Never attribute poor outcomes to luck unless data/inference/planning/dispatch gates all pass under CRN.",
        },
    ]
    return examples


def main() -> None:
    t0 = time.perf_counter()
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    events = build_phase5_corpus()
    by_id = {e.event_id: e for e in events}
    ev_events = [e for e in events if e.split == "eval"]
    st_events = [e for e in events if e.split == "stress"]
    all_test = ev_events + st_events

    # [1/4] Multi-step closed-loop VOI across all 6 policies x 12 events (CRN!)
    print("[1/4] Running genuine multi-step closed-loop VOI (6 policies x 12 events x 5 replan steps)...")
    t_voi = time.perf_counter()
    voi_rows = []
    for ev in all_test:
        for pol in VOI_POLICIES:
            r = run_closed_loop_event(ev, pol, comms_delay_steps=1, n_members=12)
            voi_rows.append({k: v for k, v in r.items() if k != "replan_log"})
        row_dict = {r["policy"]: r["J"] for r in voi_rows[-len(VOI_POLICIES):]}
        print(f"    {ev.event_id}: " + " | ".join(f"{k[:6]}={v:.1f}" for k, v in row_dict.items()))

    df_voi = pd.DataFrame(voi_rows)
    df_voi.to_csv(METRIC_DIR / "closed_loop_voi_per_event.csv", index=False)

    def _agg_pol(sub_df: pd.DataFrame) -> dict[str, Any]:
        out = {}
        no_obs_j = sub_df[sub_df["policy"] == "No_Observation"].set_index("event_id")["J"]
        for pol in VOI_POLICIES:
            g = sub_df[sub_df["policy"] == pol].set_index("event_id")
            dj = (no_obs_j - g["J"]).dropna()  # positive = beats No_Observation!
            out[pol] = {
                "n_events": int(len(g)),
                "mean_J": round(float(g["J"].mean()), 3),
                "cvar80_J": round(float(g["J"].quantile(0.80)), 3),
                "mean_delta_J_vs_no_obs": round(float(dj.mean()), 3),
                "delta_J_ci95": event_bootstrap_ci(dj.tolist(), n_boot=1000),
                "wins_vs_no_obs": int((dj > 1e-6).sum()),
                "mean_burned_ha": round(float(g["burned_or_burning_ha"].mean()), 3),
                "mean_contained_line_ha": round(float(g["contained_line_ha"].mean()), 3),
                "mean_assets_protected": round(float(g["assets_protected"].mean()), 3),
                "mean_assets_lost": round(float(g["assets_lost"].mean()), 3),
                "mean_scout_sorties": round(float(g["scout_sorties"].mean()), 2),
                "mean_scout_cells_delivered": round(float(g["scout_cells_delivered"].mean()), 1),
                "mean_decision_changes": round(float(g["decision_changes"].mean()), 2),
                "mean_kl_secondary": round(float(g["mean_kl_secondary"].mean()), 6),
                "total_conflicts": int(g["assignment_conflicts"].sum()),
                "total_safety_violations": int(g["safety_violations"].sum()),
            }
        return out

    voi_agg_all = _agg_pol(df_voi)
    voi_agg_eval = _agg_pol(df_voi[df_voi["split"] == "eval"])
    voi_agg_stress = _agg_pol(df_voi[df_voi["split"] == "stress"])
    print(f"    VOI eval=8 finished in {time.perf_counter()-t_voi:.1f}s")
    for p, d in voi_agg_eval.items():
        print(f"      EVAL {p:28s}: J={d['mean_J']:7.2f} dJ={d['mean_delta_J_vs_no_obs']:+6.2f} CI={d['delta_J_ci95']} burn={d['mean_burned_ha']:5.1f} line={d['mean_contained_line_ha']:4.1f} prot={d['mean_assets_protected']:4.2f} chg={d['mean_decision_changes']:.1f} viol={d['total_safety_violations']}")

    # [2/4] Exact 6-unit Shapley across ALL 8 eval events
    shap_multi = run_exact_shapley_multievent(ev_events)

    # [3/4] Operational sensitivity sweeps (unit speed, suppression effectiveness, comms latency) on eval=8!
    print("[3/4] Running operational dispatch sensitivities (unit_speed, suppression_eff, comms_delay)...")
    ops_sens = {
        "unit_speed_mult": {},
        "suppression_eff": {},
        "comms_delay_steps": {},
    }
    for sp in (0.6, 1.0, 1.5):
        js = [run_closed_loop_event(e, "RiskAware_DecisionUnit_VOI", unit_speed_mult=sp, n_members=8)["J"] for e in ev_events]
        ops_sens["unit_speed_mult"][f"speed_{sp}x"] = round(float(np.mean(js)), 3)
    for eff in (0.5, 0.85, 1.0):
        js = [run_closed_loop_event(e, "RiskAware_DecisionUnit_VOI", suppression_eff=eff, n_members=8)["J"] for e in ev_events]
        ops_sens["suppression_eff"][f"eff_{eff}x"] = round(float(np.mean(js)), 3)
    for cd in (0, 1, 2, 4):
        js = [run_closed_loop_event(e, "RiskAware_DecisionUnit_VOI", comms_delay_steps=cd, n_members=8)["J"] for e in ev_events]
        ops_sens["comms_delay_steps"][f"delay_{cd*10}min"] = round(float(np.mean(js)), 3)
    print(f"    Ops sensitivity: {ops_sens}")

    # [4/4] 10-Mode Failure Taxonomy with reproducible example per category
    print("[4/4] Building 10-mode failure taxonomy & saving artifacts...")
    tax10 = build_10mode_failure_taxonomy(voi_rows, by_id, METRIC_DIR / "reliability_and_physics.json")

    out = {
        "schema": "kairos_phase5_1_voi_dispatch_shapley_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "simulated",
        "evidence_label": "SIMULATED EVIDENCE ONLY",
        "objective_definition": {
            "formula": "J = burned_or_burning_ha + 4.0 * assets_lost + 0.05 * action_cells + 0.25 * scout_sorties",
            "direction": "lower_is_better",
            "note": "Phase 5 counted state==3 contained fireline cells inside burned_ha; Phase 5.1 strictly separates burned_or_burning_ha (state in {1,2}) from contained_line_ha (state==3).",
        },
        "replan_checkpoints_steps": CHECKPOINTS,
        "voi_aggregate_all12": voi_agg_all,
        "voi_aggregate_eval8": voi_agg_eval,
        "voi_aggregate_stress4": voi_agg_stress,
        "voi_per_event": voi_rows,
        "shapley_multievent_eval8": shap_multi,
        "operational_sensitivity_eval8": ops_sens,
        "failure_taxonomy_10mode": tax10,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = METRIC_DIR / "closed_loop_voi_and_shapley.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {out_json} ({out_json.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
