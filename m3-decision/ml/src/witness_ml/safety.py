"""Hard safety gates, feasibility filters, and candidate action generator (ML Rule v2 #7).

Learned models may propose, prune, or guide — they NEVER bypass these checks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .contract import validate_actions
from .stubs.stub_engine import BURNING, NON_BURNABLE, UNBURNED, StubState, StubWildfireEngine, _clamp_step_toward, min_water_required


def build_candidate_segments(
    engine: StubWildfireEngine,
    state: StubState,
    arrival_fields: dict[str, np.ndarray],
    max_candidates: int,
) -> list[dict[str, Any]]:
    """Build candidate discrete tactical actions (fire-front/threatened cells) with feasibility metadata."""
    rows, cols = engine.rows, engine.cols
    burning = np.argwhere(state.state == BURNING)
    unburned = state.state == UNBURNED
    candidates: list[dict[str, Any]] = []

    if burning.size > 0:
        # 1. Threatened unburned perimeter neighbors ranked by asset_value + burn_prob
        seen: set[tuple[int, int]] = set()
        scored_perim: list[tuple[float, int, int, str]] = []
        for br, bc in burning:
            br, bc = int(br), int(bc)
            # Direct attack candidate on burning cell
            if (br, bc) not in seen:
                seen.add((br, bc))
                pri = 2.0 + float(engine.landscape["asset_value"][br, bc]) + float(arrival_fields["burn_prob"][br, bc])
                scored_perim.append((pri, br, bc, "direct_attack"))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = br + dr, bc + dc
                if 0 <= nr < rows and 0 <= nc < cols and unburned[nr, nc]:
                    if (nr, nc) in seen:
                        continue
                    seen.add((nr, nc))
                    p50 = float(arrival_fields["p50_min"][nr, nc])
                    bp = float(arrival_fields["burn_prob"][nr, nc])
                    asset = float(engine.landscape["asset_value"][nr, nc])
                    urgency = 1.0 if np.isfinite(p50) else 0.2
                    pri = 1.5 * asset + 1.2 * bp + urgency
                    kind = "build_line" if asset >= 0.5 else "drop"
                    scored_perim.append((pri, nr, nc, kind))
        scored_perim.sort(key=lambda x: (-x[0], x[1], x[2]))
        for pri, r, c, kind in scored_perim[: max(1, max_candidates - 1)]:
            candidates.append(
                {
                    "kind": kind,
                    "cells": [[int(r), int(c)]],
                    "amount": 1.0 if kind in ("drop", "direct_attack") else 0.0,
                    "build_time_steps": 1.0 if kind == "build_line" else 0.5,
                    "feasibility_slack": float(np.clip(1.0 - float(state.suppression[r, c]), 0.0, 1.0)),
                    "priority": float(pri),
                }
            )
    else:
        # Fallback: watch highest burn_prob valid cell
        bp = np.where(unburned, arrival_fields["burn_prob"], -1.0)
        flat_idx = int(np.argmax(bp))
        rr, cc = divmod(flat_idx, cols)
        if unburned[rr, cc]:
            candidates.append(
                {
                    "kind": "observe",
                    "cells": [[int(rr), int(cc)]],
                    "amount": 0.0,
                    "build_time_steps": 0.5,
                    "feasibility_slack": 1.0,
                    "priority": float(bp[rr, cc]),
                }
            )

    # If any unit is farther than max_move_cells_per_step from the active front, offer a reachable 'move' staging waypoint
    if burning.size > 0 and state.units and max_candidates >= 2:
        max_mv = float(engine.max_move_cells_per_step)
        move_cands: list[dict[str, Any]] = []
        for u in state.units:
            # Find nearest burning cell to this unit
            dists = np.hypot(burning[:, 0] - u.row, burning[:, 1] - u.col)
            min_idx = int(np.argmin(dists))
            if float(dists[min_idx]) <= max_mv + 1e-6:
                continue
            tr, tc = int(burning[min_idx][0]), int(burning[min_idx][1])
            mr, mc, _d_act, _reached = _clamp_step_toward(u.row, u.col, tr, tc, 0.9 * max_mv, rows, cols)
            if state.state[mr, mc] == NON_BURNABLE or engine.landscape["water_mask"][mr, mc] == 1 or engine.landscape["valid_mask"][mr, mc] == 0:
                # Try 4-connected neighbors of (mr, mc) within range
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
                    nr, nc = mr + dr, mc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and float(np.hypot(nr - u.row, nc - u.col)) <= max_mv + 1e-6:
                        if state.state[nr, nc] != NON_BURNABLE and engine.landscape["water_mask"][nr, nc] == 0 and engine.landscape["valid_mask"][nr, nc] == 1:
                            mr, mc = nr, nc
                            break
            if state.state[mr, mc] != NON_BURNABLE and engine.landscape["water_mask"][mr, mc] == 0 and engine.landscape["valid_mask"][mr, mc] == 1:
                if not any(c["kind"] == "move" and c.get("cells") == [[mr, mc]] for c in move_cands):
                    move_cands.append(
                        {
                            "kind": "move",
                            "cells": [[mr, mc]],
                            "amount": 0.0,
                            "build_time_steps": 0.5,
                            "feasibility_slack": 1.0,
                            "priority": 0.5,
                        }
                    )
        if move_cands:
            max_non_hold = max(0, max_candidates - 1)
            if max_non_hold <= 1:
                candidates = move_cands[:max_non_hold]
            else:
                n_mv = min(len(move_cands), max(1, max_non_hold // 3))
                keep_tac = max(1, max_non_hold - n_mv)
                candidates = candidates[:keep_tac] + move_cands[: max_non_hold - keep_tac]

    # Always include safe 'hold' option (never sliced off)
    candidates.append(
        {
            "kind": "hold",
            "cells": [],
            "amount": 0.0,
            "build_time_steps": 0.0,
            "feasibility_slack": 1.0,
            "priority": 0.0,
        }
    )
    if len(candidates) > max_candidates:
        candidates = candidates[: max(0, max_candidates - 1)] + [candidates[-1]]
    return candidates


def action_feasibility_mask(
    engine: StubWildfireEngine,
    state: StubState,
    unit_idx: int,
    candidates: list[dict[str, Any]],
) -> np.ndarray:
    """Return boolean mask (len(candidates),) where True means action passes all hard safety gates."""
    mask = np.zeros(len(candidates), dtype=bool)
    if unit_idx < 0 or unit_idx >= len(state.units):
        return mask
    u = state.units[unit_idx]

    for i, cand in enumerate(candidates):
        kind = str(cand["kind"])
        if kind == "hold":
            mask[i] = True
            continue
        if u.cooldown > 0:
            mask[i] = False
            continue
        cells = cand.get("cells", [])
        if not cells:
            mask[i] = False
            continue
        ok = True
        for rc in cells:
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r < engine.rows and 0 <= c < engine.cols):
                ok = False
                break
            if kind != "observe" and (engine.landscape["valid_mask"][r, c] == 0 or engine.landscape["water_mask"][r, c] == 1):
                ok = False
                break
            if kind not in ("move", "observe") and state.state[r, c] == NON_BURNABLE:
                ok = False
                break
            if kind == "build_line" and state.state[r, c] != UNBURNED:
                ok = False
                break
            if kind == "direct_attack" and state.state[r, c] != BURNING:
                ok = False
                break
            if kind != "observe" and float(np.hypot(r - u.row, c - u.col)) > float(engine.max_move_cells_per_step) + 1e-6:
                ok = False
                break
        if kind in ("drop", "direct_attack") and u.water < min_water_required(kind, float(cand.get("amount", 0.0))):
            ok = False
        mask[i] = ok

    if not np.any(mask):
        # Ensure at least hold is feasible if present
        for i, cand in enumerate(candidates):
            if cand["kind"] == "hold":
                mask[i] = True
                break
    return mask


def enforce_safety_gates(
    engine: StubWildfireEngine,
    state: StubState,
    proposed_actions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Check every proposed action against contract + hard safety gates.

    Returns (safe_actions, n_violations_blocked). Any unsafe action is downgraded to 'hold'.
    """
    safe: list[dict[str, Any]] = []
    violations = 0
    unit_map = {u.unit_id: u for u in state.units}
    seen_units: set[int] = set()
    claimed_suppress: set[tuple[int, int]] = set()

    for act in proposed_actions:
        if not isinstance(act, dict):
            violations += 1
            safe.append({"unit_id": 0, "kind": "hold", "cells": [], "amount": 0.0})
            continue
        raw_uid = act.get("unit_id", -1)
        uid_valid = isinstance(raw_uid, int) and not isinstance(raw_uid, bool) and raw_uid >= 0
        uid = int(raw_uid) if uid_valid else 0
        errs = validate_actions([act], engine.rows, engine.cols)
        u = unit_map.get(uid) if uid_valid else None
        ok = (not errs) and uid_valid and (u is not None) and (uid not in seen_units)
        if ok and u is not None:
            seen_units.add(uid)
            kind = str(act["kind"])
            if kind != "hold":
                if u.cooldown > 0:
                    ok = False
                if kind in ("drop", "direct_attack") and u.water < min_water_required(kind, float(act.get("amount", 0.0))):
                    ok = False
                cells = act.get("cells", [])
                if kind == "observe" and not cells:
                    ok = False
                for rc in cells:
                    r, c = int(rc[0]), int(rc[1])
                    if kind != "observe" and (engine.landscape["valid_mask"][r, c] == 0 or engine.landscape["water_mask"][r, c] == 1):
                        ok = False
                        break
                    if kind not in ("move", "observe") and state.state[r, c] == NON_BURNABLE:
                        ok = False
                        break
                    if kind != "observe" and float(np.hypot(r - u.row, c - u.col)) > float(engine.max_move_cells_per_step) + 1e-6:
                        ok = False
                        break
                    if kind == "build_line" and (state.state[r, c] != UNBURNED or (r, c) in claimed_suppress):
                        ok = False
                        break
                    if kind == "drop" and (state.state[r, c] == 2 or (r, c) in claimed_suppress):
                        ok = False
                        break
                    if kind == "direct_attack" and state.state[r, c] != BURNING:
                        ok = False
                        break
                if ok and kind in ("build_line", "drop"):
                    for rc in cells:
                        claimed_suppress.add((int(rc[0]), int(rc[1])))
        if ok:
            safe.append(
                {
                    "unit_id": uid,
                    "kind": str(act["kind"]),
                    "cells": [[int(r), int(c)] for r, c in act.get("cells", [])],
                    "amount": float(act.get("amount", 0.0)),
                }
            )
        else:
            violations += 1
            safe.append({"unit_id": uid, "kind": "hold", "cells": [], "amount": 0.0})
    return safe, violations
