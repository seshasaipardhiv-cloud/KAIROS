"""Non-ML baselines committed BEFORE novel models (ML Rule v2 #2):

1. Tuned Heuristic Planner (priority + distance + feasibility-masked greedy assignment).
2. Full-Rollout Planner (1-step exhaustive/budgeted lookahead using exact engine rollouts).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .safety import action_feasibility_mask, build_candidate_segments, enforce_safety_gates
from .stubs.stub_engine import StubState, StubWildfireEngine


def candidate_to_action(unit_id: int, cand: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_id": int(unit_id),
        "kind": str(cand["kind"]),
        "cells": [[int(r), int(c)] for r, c in cand.get("cells", [])],
        "amount": float(cand.get("amount", 0.0)),
    }


def tuned_heuristic_actions(
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    max_candidates: int,
) -> tuple[list[dict[str, Any]], int]:
    """Deterministic tuned greedy planner using asset exposure, burn_prob, and unit distance."""
    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_candidates)
    if not cands:
        return [], 0
    actions: list[dict[str, Any]] = []
    claimed: set[tuple[int, int]] = set()
    for ui, u in enumerate(state.units):
        mask = action_feasibility_mask(engine, state, ui, cands)
        best_idx = len(cands) - 1
        best_score = -1e9
        for ci, cand in enumerate(cands):
            if not mask[ci]:
                continue
            if cand["kind"] == "hold" or not cand.get("cells"):
                score = 0.0
            else:
                r, c = int(cand["cells"][0][0]), int(cand["cells"][0][1])
                dist = float(np.hypot(r - u.row, c - u.col))
                dup_pen = 2.0 if (r, c) in claimed else 0.0
                kind_bonus = 1.2 if cand["kind"] == "direct_attack" else (0.9 if cand["kind"] == "build_line" else 0.5)
                score = float(cand.get("priority", 0.0)) + kind_bonus - 0.12 * dist - dup_pen
            if score > best_score:
                best_score = score
                best_idx = ci
        chosen = cands[best_idx]
        if chosen.get("cells"):
            claimed.add((int(chosen["cells"][0][0]), int(chosen["cells"][0][1])))
        actions.append(candidate_to_action(u.unit_id, chosen))
    return enforce_safety_gates(engine, state, actions)


def full_rollout_actions(
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    max_candidates: int,
    rollout_depth: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Sequential lookahead planner scoring every feasible candidate by actual stub-engine rollout J."""
    cands = build_candidate_segments(engine, state, arrival_fields, max_candidates=max_candidates)
    chosen_actions: list[dict[str, Any]] = []
    base_prefix: list[dict[str, Any]] = []
    for ui, u in enumerate(state.units):
        mask = action_feasibility_mask(engine, state, ui, cands)
        best_act = candidate_to_action(u.unit_id, {"kind": "hold", "cells": [], "amount": 0.0})
        best_J = float("inf")
        for ci, cand in enumerate(cands):
            if not mask[ci]:
                continue
            act = candidate_to_action(u.unit_id, cand)
            # Fill trailing units with greedy heuristic rather than idle 'hold' during step-0 lookahead
            trailing = [
                candidate_to_action(ou.unit_id, {"kind": "hold", "cells": [], "amount": 0.0})
                for ou in state.units[ui + 1 :]
            ]
            trial_acts = base_prefix + [act] + trailing
            s_tmp, _ = engine.step(state, trial_acts, record_history=False)
            for _ in range(max(0, int(rollout_depth) - 1)):
                if s_tmp.tick >= engine.horizon:
                    break
                h_acts, _ = tuned_heuristic_actions(engine, s_tmp, arrival_fields, max_candidates=max_candidates)
                s_tmp, _ = engine.step(s_tmp, h_acts, record_history=False)
            j_val = float(engine.compute_metrics(s_tmp)["J"])
            if j_val < best_J:
                best_J = j_val
                best_act = act
        base_prefix.append(best_act)
        chosen_actions.append(best_act)
    return enforce_safety_gates(engine, state, chosen_actions)
