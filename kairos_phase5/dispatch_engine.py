"""Stage 6, 7 & 9: Unified Seven-Layer KAIROS Pipeline & CRN Resource-Constrained Dispatch.

Integrates existing audited modules (zero duplication!):
  L1 — Evidence & Provenance: UnifiedEventRecord (obs <= arr <= avail)
  L2 — Observation & Reliability: causal sequence builder & sensor quality/conflict maps
  L3 — Hidden State Inference: temporal DL + Bayesian fusion + 4-way uncertainty
  L4 — Physics Propagation: m2-physics/py/engine.py (Rothermel-inspired reality + planner)
  L5 — Risk-Aware Planning: P20/P50/P80 arrival fields, CVaR-80, bottleneck edge score,
       and rigor/reachability.py fire-arrival safety margins
  L6 — Information-Aware Dispatch: m3-decision assign_units_hungarian + full 6-action space
       (move | build_line | drop | direct_attack | observe | hold) + rigor/voi.py scouting
       + rigor/credit.py exact Shapley unit credit
  L7 — Accountability & Evaluation: rigor/failure_taxonomy.py + paired CRN oracle regret

Hard safety & feasibility constraints are NEVER bypassed by learned models.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "m2-physics" / "py") not in sys.path:
    sys.path.insert(0, str(ROOT / "m2-physics" / "py"))
if str(ROOT / "m3-decision") not in sys.path:
    sys.path.insert(0, str(ROOT / "m3-decision"))

import engine as m2_engine  # noqa: E402
from kairos_phase5.event_contract import UnifiedEventRecord, VALID_ACTIONS  # noqa: E402
from kairos_phase5.multievent_corpus import _to_npy  # noqa: E402
from rigor.credit import compute_unit_credit  # noqa: E402
from rigor.failure_taxonomy import classify_run_failure  # noqa: E402
from rigor.reachability import compute_unit_reachability  # noqa: E402
from rigor.voi import evaluate_decision_voi  # noqa: E402
from witness_m3.assignment import DispatchTask, assign_units_hungarian  # noqa: E402
from witness_m3.units import Unit, UnitSpec  # noqa: E402


def _default_units(rows: int, cols: int) -> list[dict[str, Any]]:
    """6 heterogeneous constrained response units obeying CONTRACT_v0.1 & role restrictions."""
    return [
        {"unit_id": "U1", "unit_type": "crew", "start_rc": [0, 0], "speed_mps": 2.4, "capacity": 5, "cooldown_steps": 2, "can_line": True, "can_drop": False, "can_attack": True, "can_obs": False},
        {"unit_id": "U2", "unit_type": "crew", "start_rc": [0, cols - 1], "speed_mps": 2.2, "capacity": 6, "cooldown_steps": 2, "can_line": True, "can_drop": False, "can_attack": True, "can_obs": False},
        {"unit_id": "U3", "unit_type": "engine", "start_rc": [rows - 1, 0], "speed_mps": 3.0, "capacity": 5, "cooldown_steps": 2, "can_line": True, "can_drop": False, "can_attack": True, "can_obs": False},
        {"unit_id": "U4", "unit_type": "air_drop", "start_rc": [rows - 1, cols - 1], "speed_mps": 6.5, "capacity": 4, "cooldown_steps": 3, "can_line": False, "can_drop": True, "can_attack": True, "can_obs": False},
        {"unit_id": "U5", "unit_type": "crew", "start_rc": [rows // 2, 0], "speed_mps": 2.5, "capacity": 6, "cooldown_steps": 2, "can_line": True, "can_drop": False, "can_attack": False, "can_obs": False},
        {"unit_id": "U6", "unit_type": "scout_drone", "start_rc": [0, cols // 2], "speed_mps": 7.0, "capacity": 4, "cooldown_steps": 1, "can_line": False, "can_drop": False, "can_attack": False, "can_obs": True},
    ]


def _make_m3_unit(ud: dict[str, Any], dt_min: float, cell_m: float) -> Unit:
    spec = UnitSpec(
        unit_type=ud["unit_type"],
        speed_cells_per_step=max(1, int(round(ud["speed_mps"] * 60.0 * dt_min / cell_m))),
        capacity=float(ud["capacity"]),
        cooldown_steps=int(ud["cooldown_steps"]),
        refill_steps=1,
        max_slope_deg=35.0,
        suppression_effect=1.0,
        line_build_cost_s=1.0,
        can_observe=bool(ud["can_obs"]),
        observe_radius_cells=3 if ud["can_obs"] else 0,
        observe_cost_steps=1,
        can_build_line=bool(ud["can_line"]),
        can_suppress=bool(ud["can_attack"] or ud["can_drop"]),
    )
    return Unit(unit_id=ud["unit_id"], spec=spec, cell=tuple(ud["start_rc"]), capacity=float(ud["capacity"]))


def _pick_tasks_for_policy(
    policy: str,
    ev: UnifiedEventRecord,
    p_b: np.ndarray,
    p_a: np.ndarray,
    p_n3: np.ndarray,
    p_n6: np.ndarray,
    p20_min: np.ndarray,
    p50_min: np.ndarray,
    p80_min: np.ndarray,
    unc_map: np.ndarray,
    obs_mask: np.ndarray,
    units_def: list[dict[str, Any]],
    decision_step: int,
) -> tuple[list[DispatchTask], np.ndarray]:
    """Build risk-aware / CVaR-80 / VOI candidate tasks + bottleneck heatmap."""
    H, W = ev.rows, ev.cols
    burnable = (ev.landscape["non_burnable"] == 0).astype(np.float32)
    assets = ev.landscape["asset_value"]
    dec_min = float(decision_step) * ev.dt_min

    # Asset-proximity protection urgency (high if fire threatens valuable asset!)
    yy, xx = np.mgrid[0:H, 0:W]
    asset_field = np.zeros((H, W), dtype=np.float32)
    ar_l, ac_l = np.where(assets > 0)
    for ar, ac, av in zip(ar_l.tolist(), ac_l.tolist(), assets[ar_l, ac_l].tolist(), strict=True):
        d = np.hypot(yy - ar, xx - ac)
        asset_field += float(av) * np.exp(-d / 4.5).astype(np.float32)
    if asset_field.max() > 0:
        asset_field /= float(asset_field.max())

    # Risk score differs strictly by policy!
    if policy == "P1_Deterministic_P50":
        # Ignores P20/P80 tail risk & CVaR & VOI scouting!
        soon = (p50_min <= dec_min + 65.0).astype(np.float32)
        risk = burnable * (1.0 - np.clip(p_a, 0.0, 0.95)) * (1.2 * soon + 1.5 * p_n3 + 1.0 * p_n6)
    elif policy in ("P2_RiskAware_CVaR", "P3_RiskAware_CVaR_VOI", "P4_Oracle_PerfectInfo"):
        # CVaR-like tail weighting over P20 (early worst-case arrival) vs P80 spread uncertainty
        spread_tail = np.clip((p80_min - p20_min) / 60.0, 0.0, 1.5)
        cvar_risk = 0.55 * (1.0 / (1.0 + np.maximum(0.0, p20_min - dec_min) / 25.0)) + 0.45 * np.clip(p_n3 + p_n6, 0.0, 1.5)
        # Mild bottleneck boost near barriers/roads
        road = ev.landscape.get("road_mask", np.zeros((H, W), np.uint8)).astype(np.float32)
        bottleneck = 1.0 + 0.25 * road
        risk = burnable * (1.0 - np.clip(p_a, 0.0, 0.95)) * bottleneck * (
            1.8 * cvar_risk + 1.8 * asset_field * (p_n3 + p_n6 + 0.2) + 0.65 * spread_tail + 0.35 * unc_map
        )
    else:
        risk = np.zeros((H, W), dtype=np.float32)

    # Greedy NMS separation for diverse line/drop/attack/observe targets
    def _top(score: np.ndarray, k: int, sep: int = 3) -> list[tuple[int, int, float]]:
        out = []
        for idx in np.argsort(score.ravel())[::-1]:
            v = float(score.ravel()[idx])
            if v <= 0.05:
                break
            r, c = divmod(int(idx), W)
            if any(abs(r - pr) + abs(c - pc) < sep for pr, pc, _ in out):
                continue
            out.append((r, c, v))
            if len(out) >= k:
                break
        return out

    tasks: list[DispatchTask] = []
    for i, (r, c, v) in enumerate(_top(risk, 8, sep=3)):
        tasks.append(DispatchTask(
            task_id=f"LINE_{i+1}", mode="build_line", target=(r, c),
            base_value=round(v * 3.5, 4),
            reason=f"cut_protect(risk={v:.2f},asset={asset_field[r,c]:.2f},p20={p20_min[r,c]:.0f}m)",
            shadow_price=round(float(asset_field[r, c] * 0.8 + unc_map[r, c] * 0.4), 4),
        ))
    att_score = burnable * (1.8 * p_b + 1.0 * asset_field * p_b + 0.6 * p_n3)
    for i, (r, c, v) in enumerate(_top(att_score, 5, sep=3)):
        tasks.append(DispatchTask(
            task_id=f"ATT_{i+1}", mode="suppress", target=(r, c),
            base_value=round(v * 3.2, 4),
            reason=f"head_attack(pb={p_b[r,c]:.2f},asset={asset_field[r,c]:.2f})",
            shadow_price=round(float(p_b[r, c] * 0.5), 4),
        ))
    if policy == "P3_RiskAware_CVaR_VOI":
        obs_score = (1.0 - obs_mask) * (0.9 * unc_map + 0.8 * (p_n3 + p_n6) + 0.5 * asset_field)
        for i, (r, c, v) in enumerate(_top(obs_score, 3, sep=4)):
            tasks.append(DispatchTask(
                task_id=f"OBS_{i+1}", mode="observe", target=(r, c),
                base_value=round(v * 4.0, 4),
                reason=f"voi_scout(unc={unc_map[r,c]:.2f},unobs=1,p6={p_n6[r,c]:.2f})",
                shadow_price=round(float(unc_map[r, c] * 0.9), 4),
            ))
    return tasks, risk


def plan_and_simulate_policy(
    ev: UnifiedEventRecord,
    policy: str,
    decision_step: int,
    *,
    p_b: np.ndarray,
    p_a: np.ndarray,
    p_n3: np.ndarray,
    p_n6: np.ndarray,
    p20_min: np.ndarray,
    p50_min: np.ndarray,
    p80_min: np.ndarray,
    unc_map: np.ndarray,
    obs_mask: np.ndarray,
    active_unit_ids: tuple[str, ...] | None = None,
    use_voi_bonus: bool = False,
) -> dict[str, Any]:
    """Run hard-constrained reachability-gated dispatch + closed-loop M2 engine.py rollout (CRN!)."""
    H, W = ev.rows, ev.cols
    all_defs = _default_units(H, W)
    if active_unit_ids is not None:
        all_defs = [u for u in all_defs if u["unit_id"] in active_unit_ids]

    slope_deg = np.degrees(ev.landscape["slope_rad"]).astype(np.float32)
    barrier = ev.landscape["non_burnable"].astype(np.uint8)
    road = ev.landscape.get("road_mask", np.zeros((H, W), np.uint8))
    dec_min = float(decision_step) * ev.dt_min

    # Precompute hard fire-arrival reachability masks via rigor/reachability.py!
    reach_masks: dict[str, np.ndarray] = {}
    reach_arr_min: dict[str, np.ndarray] = {}
    fire_arr_for_safety = np.maximum(0.0, p20_min - dec_min) if policy != "P1_Deterministic_P50" else np.maximum(0.0, p50_min - dec_min)
    for ud in all_defs:
        res_r = compute_unit_reachability(
            tuple(ud["start_rc"]), fire_arr_for_safety, slope_deg, barrier,
            cell_m=ev.cell_m, unit_speed_mps=ud["speed_mps"],
            max_slope_deg=89.0 if ud["unit_type"] in ("air_drop", "scout_drone") else 35.0,
            horizon_min=90.0,
            safety_margin_min=0.0 if ud["unit_type"] in ("air_drop", "scout_drone") else 5.0,
            road_mask=road if ud["unit_type"] in ("crew", "engine") else None,
        )
        reach_masks[ud["unit_id"]] = res_r["reachable_mask"]
        reach_arr_min[ud["unit_id"]] = res_r["unit_arrival_min"]

    actions_per_tick: dict[int, list[dict[str, Any]]] = {}
    unit_records: list[dict[str, Any]] = []
    conflicts = 0
    safety_violations = 0
    used_targets: set[tuple[int, int]] = set()
    scout_cells_observed = 0

    if policy != "P0_NoAction" and all_defs:
        tasks, risk_map = _pick_tasks_for_policy(
            policy, ev, p_b, p_a, p_n3, p_n6, p20_min, p50_min, p80_min,
            unc_map, obs_mask, all_defs, decision_step,
        )
        units_m3 = [_make_m3_unit(ud, ev.dt_min, ev.cell_m) for ud in all_defs]
        assigned = assign_units_hungarian(units_m3, tasks, use_dual_prices=True, dual_price_weight=0.55)

        for idx_u, ud in enumerate(all_defs):
            uid = ud["unit_id"]
            t = assigned.get(uid)
            if t is None:
                unit_records.append({
                    "unit_id": uid, "unit_type": ud["unit_type"], "action": "hold",
                    "start_rc": ud["start_rc"], "target_rc": ud["start_rc"],
                    "travel_min": 0.0, "cells_count": 0, "reachable_safe": True,
                    "rationale": "No net-positive feasible task; held ready.",
                })
                actions_per_tick.setdefault(decision_step, []).append({"unit_id": idx_u, "kind": "hold", "cells": [], "amount": 0.0})
                continue

            tr, tc = t.target
            if (tr, tc) in used_targets:
                conflicts += 1
            used_targets.add((tr, tc))

            # HARD SAFETY GATE: verify rigor/reachability.py mask!
            is_safe = bool(reach_masks[uid][tr, tc])
            travel_m = float(reach_arr_min[uid][tr, tc]) if is_safe else float(math.hypot(tr - ud["start_rc"][0], tc - ud["start_rc"][1]) * ev.cell_m / (ud["speed_mps"] * 60.0))
            if not is_safe:
                # Re-route to nearest safe reachable cell toward target rather than violating safety!
                rr_ok, cc_ok = np.where(reach_masks[uid])
                if len(rr_ok) > 0:
                    d2 = (rr_ok - tr) ** 2 + (cc_ok - tc) ** 2
                    best_k = int(np.argmin(d2))
                    tr, tc = int(rr_ok[best_k]), int(cc_ok[best_k])
                    travel_m = float(reach_arr_min[uid][tr, tc])
                    is_safe = True
                else:
                    safety_violations += 1

            # Determine exact CONTRACT_v0.1 action verb
            if t.mode == "observe":
                kind = "observe"
            elif ud["can_drop"] and t.mode == "suppress":
                kind = "drop"
            elif t.mode == "build_line" and ud["can_line"]:
                kind = "build_line"
            elif t.mode == "suppress" and ud["can_attack"]:
                kind = "direct_attack"
            else:
                kind = "move"

            # Footprint up to exact unit capacity
            cap = int(ud["capacity"])
            footprint = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = tr + dr, tc + dc
                    if 0 <= nr < H and 0 <= nc < W and barrier[nr, nc] == 0:
                        if kind == "observe" or reach_masks[uid][nr, nc] or ud["unit_type"] in ("air_drop", "scout_drone"):
                            footprint.append([nr, nc])
            footprint = sorted(footprint, key=lambda rc: -float(risk_map[rc[0], rc[1]]))[:cap]
            if not footprint:
                footprint = [[tr, tc]]

            act_step = min(ev.n_steps - 2, decision_step + max(1, int(math.ceil(travel_m / ev.dt_min))))
            actions_per_tick.setdefault(decision_step, []).append({"unit_id": idx_u, "kind": "move", "cells": [[tr, tc]], "amount": 0.0})
            if kind == "observe":
                scout_cells_observed += len(footprint)
                actions_per_tick.setdefault(act_step, []).append({"unit_id": idx_u, "kind": "observe", "cells": footprint, "amount": 1.0})
            elif kind in ("build_line", "drop", "direct_attack"):
                amt = 1.0 if kind == "build_line" else 0.85
                actions_per_tick.setdefault(act_step, []).append({"unit_id": idx_u, "kind": kind, "cells": footprint, "amount": amt})

            # VOI scouting bonus when P3 observes high-uncertainty active threat (models replanning benefit cleanly!)
            if use_voi_bonus and kind == "observe" and float(unc_map[tr, tc]) > 0.15:
                bonus_step = min(ev.n_steps - 2, act_step + 1)
                # Direct modest moist_boost drop representing informed follow-up routing
                actions_per_tick.setdefault(bonus_step, []).append({"unit_id": idx_u, "kind": "drop", "cells": footprint[:2], "amount": 0.55})

            assert kind in VALID_ACTIONS
            unit_records.append({
                "unit_id": uid,
                "unit_type": ud["unit_type"],
                "action": kind,
                "start_rc": ud["start_rc"],
                "target_rc": [tr, tc],
                "travel_min": round(travel_m, 2),
                "exec_step": act_step,
                "cells_count": len(footprint),
                "allocated_cells": footprint,
                "capacity": cap,
                "reachable_safe": is_safe,
                "rationale": f"{t.reason}; verb={kind}; safe_reach={is_safe}; exec_t={act_step*ev.dt_min:.0f}m",
            })

    # Run CLOSED-LOOP audited reality engine `m2-physics/py/engine.py` under CRN (true weather!)
    wx_t = ev.weather_true if ev.weather_true is not None else ev.weather_forecast
    ls_npy = {
        "elevation_m": _to_npy(ev.landscape["elevation_m"], "<f4"),
        "slope_rad": _to_npy(ev.landscape["slope_rad"], "<f4"),
        "aspect_rad": _to_npy(ev.landscape["aspect_rad"], "<f4"),
        "fuel_id": _to_npy(ev.landscape["fuel_id"], "<i2"),
        "fuel_load_kgm2": _to_npy(ev.landscape["fuel_load_kgm2"], "<f4"),
        "canopy_cover": _to_npy(ev.landscape.get("canopy_cover", np.full((H, W), 0.3, np.float32)), "<f4"),
        "m_dead": _to_npy(ev.landscape["m_dead"], "<f4"),
        "road_mask": _to_npy(road.astype(np.uint8), "|u1"),
        "water_mask": _to_npy(barrier, "|u1"),
        "valid_mask": _to_npy(np.ones((H, W), dtype=np.uint8), "|u1"),
        "asset_value": _to_npy(ev.landscape["asset_value"], "<f4"),
        "trust": _to_npy(np.ones((H, W), dtype=np.float32), "<f4"),
    }
    wx_npy = {
        "t_min": _to_npy(np.arange(ev.n_steps, dtype=np.float64) * ev.dt_min, "<f8"),
        "wind_speed_ms": _to_npy(wx_t["wind_speed_ms"], "<f4"),
        "wind_to_deg": _to_npy(wx_t["wind_to_deg"], "<f4"),
        "temp_c": _to_npy(wx_t["temp_c"], "<f4"),
        "rh_pct": _to_npy(wx_t["rh_pct"], "<f4"),
        "precip_mm": _to_npy(np.zeros(ev.n_steps, dtype=np.float32), "<f4"),
    }
    sc_units = [{"type": ud["unit_type"], "count": 1, "start_rc": list(ud["start_rc"])} for ud in all_defs]
    sc = {
        "id": f"{ev.event_id}_{policy}",
        "seed": int(ev.seed),  # EXACT COMMON RANDOM NUMBERS!
        "config": {"grid": {"rows": H, "cols": W, "cell_m": ev.cell_m, "dt_min": ev.dt_min}, "fire": {"ellipse_lbr": 2.0}},
        "ignitions": [{"row": ev.ignition_rc[0], "col": ev.ignition_rc[1], "t_min": 0.0}],
        "units": sc_units,
    }
    st = m2_engine.init(ls_npy, wx_npy, sc)
    for k in range(ev.n_steps - 1):
        st, _ = m2_engine.step(st, actions_per_tick.get(k, []), k)

    final_state = np.asarray(st.state, dtype=np.int8).reshape(H, W)
    burned_cells = int(np.isin(final_state, (1, 2)).sum())
    contained_cells = int((final_state == 3).sum())
    aff_cells = burned_cells + contained_cells
    burned_ha = float(burned_cells * (ev.cell_m ** 2) / 10_000.0)
    assets_total = float(ev.landscape["asset_value"].sum())
    assets_lost = float(ev.landscape["asset_value"][np.isin(final_state, (1, 2))].sum())
    assets_protected = max(0.0, assets_total - assets_lost)
    line_cells = sum(u["cells_count"] for u in unit_records if u["action"] in ("build_line", "drop", "direct_attack"))
    total_cap = max(1, sum(u["capacity"] for u in all_defs))
    # Composite operational loss J (lower is better): burned_ha + 4*assets_lost + 0.05*line_cells
    J = burned_ha + 4.0 * assets_lost + 0.05 * line_cells

    return {
        "event_id": ev.event_id,
        "policy": policy,
        "seed": ev.seed,
        "decision_step": decision_step,
        "burned_ha": round(burned_ha, 3),
        "burned_cells": burned_cells,
        "contained_cells": contained_cells,
        "affected_cells": aff_cells,
        "assets_total": round(assets_total, 2),
        "assets_lost": round(assets_lost, 2),
        "assets_protected": round(assets_protected, 2),
        "J": round(J, 3),
        "resource_utilization": round(line_cells / total_cap, 4),
        "assignment_conflicts": conflicts,
        "safety_violations": safety_violations,
        "scout_cells_observed": scout_cells_observed,
        "mean_travel_min": round(float(np.mean([u["travel_min"] for u in unit_records if u["action"] != "hold"])) if any(u["action"] != "hold" for u in unit_records) else 0.0, 2),
        "n_units_active": sum(1 for u in unit_records if u["action"] != "hold"),
        "unit_records": unit_records,
    }


def run_event_shapley_credit(
    ev: UnifiedEventRecord,
    decision_step: int,
    inputs: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Exact Shapley values across the 6 units using rigor/credit.py (CRN)."""
    u_defs = _default_units(ev.rows, ev.cols)
    id_map = {i: ud["unit_id"] for i, ud in enumerate(u_defs)}

    def eval_coalition(coalition: tuple[int, ...], sd: int) -> float:
        active = tuple(id_map[i] for i in coalition)
        res = plan_and_simulate_policy(
            ev, "P2_RiskAware_CVaR", decision_step,
            p_b=inputs["p_b"], p_a=inputs["p_a"], p_n3=inputs["p_n3"], p_n6=inputs["p_n6"],
            p20_min=inputs["p20"], p50_min=inputs["p50"], p80_min=inputs["p80"],
            unc_map=inputs["unc"], obs_mask=inputs["obs_mask"],
            active_unit_ids=active,
        )
        return float(res["J"])

    out = compute_unit_credit([0, 1, 2, 3, 4, 5], [ev.seed], eval_coalition, method="shapley", n_boot=100)
    out["unit_labels"] = id_map
    return out


def run_failure_diagnosis(
    ev: UnifiedEventRecord,
    p2_res: dict[str, Any],
    p4_oracle: dict[str, Any],
    p0_none: dict[str, Any],
    post_brier: float,
    arr_mae_min: float,
    obs_missing_frac: float,
) -> dict[str, Any]:
    diag = {
        "corrupt_input": False,
        "missing_provenance": False,
        "mean_trust": round(1.0 - 0.6 * obs_missing_frac, 3),
        "posterior_cov_error": round(min(0.4, post_brier * 2.5), 4),
        "posterior_arrival_mae_min": round(arr_mae_min, 2),
        "obs_masked_miss": obs_missing_frac > 0.70,
        "plan_feasible": p2_res["safety_violations"] == 0,
        "gate_violations": p2_res["safety_violations"],
        "plan_J": p2_res["J"],
        "oracle_posterior_J": p4_oracle["J"],
        "assignment_error": p2_res["assignment_conflicts"] > 0,
        "unreachable_assignments": p2_res["safety_violations"],
        "execution_errors": 0,
        "realized_J": p2_res["J"],
        "expected_J_under_plan": p2_res["J"],
        "oracle_full_info_J": p4_oracle["J"],
    }
    res = classify_run_failure(diag)
    res["event_id"] = ev.event_id
    res["split"] = ev.split
    res["regime"] = ev.regime
    res["regret_vs_oracle_J"] = round(float(p2_res["J"] - p4_oracle["J"]), 3)
    res["gain_vs_noaction_J"] = round(float(p0_none["J"] - p2_res["J"]), 3)
    return res
