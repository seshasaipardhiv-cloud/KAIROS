"""S3: Baseline dispatch policies B0, B1, B2 (static/random), and B3 (human heuristic).

- B0_none: No intervention (all units idle).
- B1_nearest: Greedy dispatch to nearest burning cell.
- B2_static_perimeter: Static precomputed perimeter ring around initial ignitions.
- B2_random_perimeter: Seeded deterministic random perimeter cells.
- B3_heuristic: Human heuristic — assets first, head attack, flank anchoring.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .contract import CellState
from .pathing import ReservationTable, build_cost_raster, next_step_toward
from .stubs.engine import EngineState
from .units import Unit


def _neighbors4(cell: tuple[int, int], h: int, w: int) -> list[tuple[int, int]]:
    r, c = cell
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            out.append((nr, nc))
    return out


def _nearest_depot(cell: tuple[int, int], depots: list[tuple[int, int]]) -> tuple[int, int] | None:
    if not depots:
        return None
    return min(depots, key=lambda d: abs(d[0] - cell[0]) + abs(d[1] - cell[1]))


def _act_toward_target(
    unit: Unit,
    target: tuple[int, int],
    mode: str,
    reason: str,
    step_idx: int,
    st: EngineState,
    slope_deg: np.ndarray,
    roads: list[tuple[int, int]],
    depots: list[tuple[int, int]],
    reservations: ReservationTable,
    occupied_others: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    dt_s = float(st.config["time"]["dt_s"])
    h, w = st.state.shape
    is_aerial = unit.spec.is_aerial
    cost = build_cost_raster(st.state, slope_deg, unit.spec, roads=roads, avoid_burning=True)

    # Refill if capacity exhausted
    if unit.capacity < 1.0 and (unit.spec.can_suppress or unit.spec.can_build_line):
        depot = _nearest_depot(unit.cell, depots)
        if depot is None:
            reservations.reserve(step_idx, unit.cell, unit.unit_id)
            return unit.idle("no_depot_available", dt_s)
        if unit.cell != depot:
            nxt, _ = next_step_toward(
                cost, unit.cell, depot, unit.spec.speed_cells_per_step, step_idx, unit.unit_id, reservations,
                occupied_cells=occupied_others, allow_overfly=is_aerial,
            )
            if nxt == unit.cell:
                return unit.idle("depot_unreachable", dt_s)
            return unit.move_to(nxt, "transit_to_refill", dt_s)
        reservations.reserve(step_idx, unit.cell, unit.unit_id)
        return unit.start_refill(dt_s)

    dist = abs(unit.cell[0] - target[0]) + abs(unit.cell[1] - target[1])
    if dist == 1:
        reservations.reserve(step_idx, unit.cell, unit.unit_id)
        if mode == "suppress" and st.state[target[0], target[1]] == CellState.BURNING and unit.spec.can_suppress:
            return unit.suppress(target, reason, dt_s)
        if mode == "build_line" and st.state[target[0], target[1]] == CellState.UNBURNED and unit.spec.can_build_line:
            return unit.build_line(target, reason, dt_s)
        return unit.idle(f"{reason}_standby", dt_s)
    if dist == 0:
        if mode == "suppress" and st.state[target[0], target[1]] == CellState.BURNING and unit.spec.can_suppress:
            reservations.reserve(step_idx, unit.cell, unit.unit_id)
            return unit.suppress(target, reason, dt_s)
        # Never build a barrier directly under the unit's own feet; step off to a safe neighbor first
        if mode == "build_line":
            occ = occupied_others or set()
            escape = [
                nb
                for nb in _neighbors4(unit.cell, h, w)
                if st.state[nb[0], nb[1]] == CellState.UNBURNED
                and math.isfinite(float(cost[nb[0], nb[1]]))
                and nb not in occ
                and reservations.is_available(step_idx, nb, unit.unit_id)
            ]
            if escape:
                burning = np.argwhere(st.state == CellState.BURNING)
                if len(burning) > 0:
                    nxt = max(
                        escape,
                        key=lambda cell: min(
                            abs(cell[0] - int(b[0])) + abs(cell[1] - int(b[1])) for b in burning
                        ),
                    )
                else:
                    nxt = escape[0]
                if reservations.reserve(step_idx, nxt, unit.unit_id):
                    return unit.move_to(nxt, f"{reason}_step_off", dt_s)
            reservations.reserve(step_idx, unit.cell, unit.unit_id)
            return unit.idle(f"{reason}_on_target_blocked", dt_s)
        reservations.reserve(step_idx, unit.cell, unit.unit_id)
        return unit.idle(f"{reason}_standby", dt_s)

    # Move toward an unburned neighbor of target (never step directly into fire)
    approach_candidates = [
        nb
        for nb in _neighbors4(target, h, w)
        if st.state[nb[0], nb[1]] != CellState.BURNING and math.isfinite(float(cost[nb[0], nb[1]]))
    ]
    if not approach_candidates:
        reservations.reserve(step_idx, unit.cell, unit.unit_id)
        return unit.idle(f"{reason}_blocked", dt_s)
    approach = min(approach_candidates, key=lambda c: abs(c[0] - unit.cell[0]) + abs(c[1] - unit.cell[1]))
    nxt, _ = next_step_toward(
        cost, unit.cell, approach, unit.spec.speed_cells_per_step, step_idx, unit.unit_id, reservations,
        occupied_cells=occupied_others, allow_overfly=is_aerial,
    )
    if nxt == unit.cell:
        return unit.idle(f"{reason}_stuck", dt_s)
    return unit.move_to(nxt, reason, dt_s)


def _pre_tick_units(
    step_idx: int,
    units: list[Unit],
    engine_state: EngineState,
    reservations: ReservationTable,
) -> tuple[dict[str, dict[str, Any]], list[Unit], set[tuple[int, int]]]:
    """Two-phase reservation helper preventing moving units from stepping onto stationary units.

    Phase 1: Advance passive statuses (LOST/COOLDOWN/REFILLING) and reserve their cells.
    Phase 2: Return (status_actions, active_units, all_active_positions).
    """
    dt_s = float(engine_state.config["time"]["dt_s"])
    status_actions: dict[str, dict[str, Any]] = {}
    active_units: list[Unit] = []
    for u in units:
        status = u.tick_status(int(engine_state.state[u.cell[0], u.cell[1]]), dt_s)
        if status is not None:
            if status["state"] != "LOST":
                reservations.reserve(step_idx, u.cell, u.unit_id)
            status_actions[u.unit_id] = status
        else:
            active_units.append(u)
    remaining_positions = {u.cell for u in active_units}
    return status_actions, active_units, remaining_positions


def _build_pos_counts(active_units: list[Unit]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for u in active_units:
        counts[u.cell] = counts.get(u.cell, 0) + 1
    return counts


def _pop_pos(counts: dict[tuple[int, int], int], cell: tuple[int, int]) -> None:
    if counts.get(cell, 0) <= 1:
        counts.pop(cell, None)
    else:
        counts[cell] -= 1


class _BasePolicy:
    name: str = "base"

    def __init__(self) -> None:
        self.replan_count: int = 0
        self.roads: list[tuple[int, int]] = []
        self.depots: list[tuple[int, int]] = []
        self.config: dict[str, Any] = {}
        self.seed: int = 0

    def reset(self, config: dict[str, Any], seed: int, units: list[Unit]) -> None:
        self.replan_count = 0
        self.config = config
        self.seed = int(seed)
        self.roads = [(int(r), int(c)) for r, c in config.get("roads", [])]
        self.depots = [(int(r), int(c)) for r, c in config.get("depots", [])]


class B0NonePolicy(_BasePolicy):
    name = "B0_none"

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]:
        dt_s = float(engine_state.config["time"]["dt_s"])
        out = []
        for u in units:
            status = u.tick_status(int(engine_state.state[u.cell[0], u.cell[1]]), dt_s)
            if status is not None:
                if status["state"] != "LOST":
                    reservations.reserve(step_idx, u.cell, u.unit_id)
                out.append(status)
            else:
                reservations.reserve(step_idx, u.cell, u.unit_id)
                out.append(u.idle("b0_no_intervention", dt_s))
        return out


class B1NearestBurningPolicy(_BasePolicy):
    name = "B1_nearest"

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]:
        dt_s = float(engine_state.config["time"]["dt_s"])
        burning = [tuple(map(int, p)) for p in np.argwhere(engine_state.state == CellState.BURNING)]
        actions_map, active_units, _ = _pre_tick_units(step_idx, units, engine_state, reservations)
        pos_counts = _build_pos_counts(active_units)
        claimed_targets: set[tuple[int, int]] = set()
        for u in active_units:
            _pop_pos(pos_counts, u.cell)
            if not u.spec.can_suppress or not burning:
                reservations.reserve(step_idx, u.cell, u.unit_id)
                actions_map[u.unit_id] = u.idle("b1_no_target", dt_s)
                continue
            candidates = [b for b in burning if b not in claimed_targets] or burning
            target = min(candidates, key=lambda b: abs(b[0] - u.cell[0]) + abs(b[1] - u.cell[1]))
            claimed_targets.add(target)
            actions_map[u.unit_id] = _act_toward_target(
                u, target, "suppress", "b1_nearest_burning",
                step_idx, engine_state, slope_deg, self.roads, self.depots, reservations,
                occupied_others=set(pos_counts),
            )
        return [actions_map[u.unit_id] for u in units]


class B2PerimeterPolicy(_BasePolicy):
    """Static or seeded-random perimeter ring around initial ignitions."""

    def __init__(self, *, random_mode: bool = False, ring_radius: int = 3) -> None:
        super().__init__()
        self.random_mode = bool(random_mode)
        self.ring_radius = int(ring_radius)
        self.name = "B2_random_perimeter" if self.random_mode else "B2_static_perimeter"
        self._perimeter: list[tuple[int, int]] = []

    def reset(self, config: dict[str, Any], seed: int, units: list[Unit]) -> None:
        super().reset(config, seed, units)
        h = int(config["grid"]["rows"])
        w = int(config["grid"]["cols"])
        ring: set[tuple[int, int]] = set()
        for ir, ic in config["ignitions"]:
            for r in range(max(0, ir - self.ring_radius), min(h, ir + self.ring_radius + 1)):
                for c in range(max(0, ic - self.ring_radius), min(w, ic + self.ring_radius + 1)):
                    if max(abs(r - ir), abs(c - ic)) == self.ring_radius:
                        ring.add((int(r), int(c)))
        ordered = sorted(ring)
        if self.random_mode and ordered:
            rng = np.random.default_rng(int(seed) + 17)
            perm = rng.permutation(len(ordered))
            ordered = [ordered[int(i)] for i in perm]
        self._perimeter = ordered

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]:
        dt_s = float(engine_state.config["time"]["dt_s"])
        remaining = [c for c in self._perimeter if engine_state.state[c[0], c[1]] == CellState.UNBURNED]
        actions_map, active_units, _ = _pre_tick_units(step_idx, units, engine_state, reservations)
        pos_counts = _build_pos_counts(active_units)
        claimed: set[tuple[int, int]] = set()
        for u in active_units:
            _pop_pos(pos_counts, u.cell)
            if not u.spec.can_build_line or not remaining:
                reservations.reserve(step_idx, u.cell, u.unit_id)
                actions_map[u.unit_id] = u.idle("b2_perimeter_complete", dt_s)
                continue
            pool = [c for c in remaining if c not in claimed] or remaining
            if self.random_mode:
                target = pool[0]
            else:
                target = min(pool, key=lambda c: abs(c[0] - u.cell[0]) + abs(c[1] - u.cell[1]))
            claimed.add(target)
            actions_map[u.unit_id] = _act_toward_target(
                u, target, "build_line", self.name,
                step_idx, engine_state, slope_deg, self.roads, self.depots, reservations,
                occupied_others=set(pos_counts),
            )
        return [actions_map[u.unit_id] for u in units]


class B3HumanHeuristicPolicy(_BasePolicy):
    """Assets first, then downwind head attack, then flank anchoring."""

    name = "B3_heuristic"

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]:
        dt_s = float(engine_state.config["time"]["dt_s"])
        h, w = engine_state.state.shape
        burning = [tuple(map(int, p)) for p in np.argwhere(engine_state.state == CellState.BURNING)]
        rad = math.radians(engine_state.wind_dir_deg)
        wx = math.sin(rad)   # +col
        wy = -math.cos(rad)  # +row

        # Build prioritized task queue: (priority_desc, mode, target, reason)
        tasks: list[tuple[float, str, tuple[int, int], str]] = []

        # 1. Assets first: protect unburned cells adjacent to highest-value assets on the fireward side
        if burning:
            for asset in sorted(self.config.get("assets", []), key=lambda a: -float(a["value"])):
                ar, ac = int(asset["cell"][0]), int(asset["cell"][1])
                nearest_fire = min(burning, key=lambda b: abs(b[0] - ar) + abs(b[1] - ac))
                dr = 1 if nearest_fire[0] > ar else (-1 if nearest_fire[0] < ar else 0)
                dc = 1 if nearest_fire[1] > ac else (-1 if nearest_fire[1] < ac else 0)
                shield = (max(0, min(h - 1, ar + dr)), max(0, min(w - 1, ac + dc)))
                if engine_state.state[shield[0], shield[1]] == CellState.UNBURNED:
                    tasks.append((1000.0 + float(asset["value"]), "build_line", shield, "b3_asset_shield"))

            # 2. Head attack: burning cells furthest downwind
            centroid_r = sum(b[0] for b in burning) / len(burning)
            centroid_c = sum(b[1] for b in burning) / len(burning)
            for b in burning:
                downwind_proj = (b[0] - centroid_r) * wy + (b[1] - centroid_c) * wx
                tasks.append((500.0 + downwind_proj * 10.0, "suppress", b, "b3_head_attack"))

            # 3. Flank anchoring: unburned cells bordering burning cells perpendicular to wind
            flank_seen: set[tuple[int, int]] = set()
            for b in burning:
                for nb in _neighbors4(b, h, w):
                    if nb in flank_seen or engine_state.state[nb[0], nb[1]] != CellState.UNBURNED:
                        continue
                    flank_seen.add(nb)
                    cross = abs((nb[0] - centroid_r) * wx - (nb[1] - centroid_c) * wy)
                    tasks.append((200.0 + cross * 5.0, "build_line", nb, "b3_flank_anchor"))

        tasks.sort(key=lambda t: (-t[0], t[2][0], t[2][1]))
        actions_map, active_units, _ = _pre_tick_units(step_idx, units, engine_state, reservations)
        pos_counts = _build_pos_counts(active_units)
        claimed: set[tuple[int, int]] = set()
        for u in active_units:
            _pop_pos(pos_counts, u.cell)
            chosen = None
            for _, mode, target, reason in tasks:
                if target in claimed:
                    continue
                if mode == "suppress" and not u.spec.can_suppress:
                    continue
                if mode == "build_line" and not u.spec.can_build_line:
                    continue
                chosen = (mode, target, reason)
                claimed.add(target)
                break
            if chosen is None:
                reservations.reserve(step_idx, u.cell, u.unit_id)
                actions_map[u.unit_id] = u.idle("b3_no_task", dt_s)
            else:
                mode, target, reason = chosen
                actions_map[u.unit_id] = _act_toward_target(
                    u, target, mode, reason,
                    step_idx, engine_state, slope_deg, self.roads, self.depots, reservations,
                    occupied_others=set(pos_counts),
                )
        return [actions_map[u.unit_id] for u in units]
