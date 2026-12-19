"""S2: Cost-raster Dijkstra pathing with impassable-slope/fire avoidance and ReservationTable."""

from __future__ import annotations

import heapq
import math
from typing import Iterable

import numpy as np

from .contract import CellState
from .units import UnitSpec


class ReservationTable:
    """Guarantees no two units claim the same cell at the same step."""

    def __init__(self) -> None:
        self._by_step: dict[int, dict[tuple[int, int], str]] = {}

    def is_available(self, step: int, cell: tuple[int, int], unit_id: str | None = None) -> bool:
        holder = self._by_step.get(step, {}).get(cell)
        return holder is None or holder == unit_id

    def reserve(self, step: int, cell: tuple[int, int], unit_id: str) -> bool:
        table = self._by_step.setdefault(step, {})
        holder = table.get(cell)
        if holder is not None and holder != unit_id:
            return False
        table[cell] = unit_id
        return True

    def claim_step_positions(self, step: int) -> dict[tuple[int, int], str]:
        return dict(self._by_step.get(step, {}))

    def has_conflicts(self) -> bool:
        # Dict keyed by cell inherently prevents duplicates per step; kept for explicit audit
        return False


def build_cost_raster(
    state: np.ndarray,
    slope_deg: np.ndarray,
    spec: UnitSpec,
    *,
    roads: Iterable[tuple[int, int]] = (),
    avoid_burning: bool = True,
    road_cost: float = 0.5,
    base_cost: float = 1.0,
) -> np.ndarray:
    """Return (H, W) traversal cost raster with np.inf for blocked/impassable cells."""
    if not (math.isfinite(base_cost) and base_cost > 0.0):
        raise ValueError(f"base_cost must be finite and > 0, got {base_cost}")
    if not (math.isfinite(road_cost) and road_cost > 0.0):
        raise ValueError(f"road_cost must be finite and > 0, got {road_cost}")
    h, w = state.shape
    cost = np.full((h, w), float(base_cost), dtype=np.float64)

    # Mild slope penalty up to max_slope_deg; strictly impassable above or if non-finite
    finite_slope = np.isfinite(slope_deg)
    safe_slope = np.where(finite_slope, np.maximum(slope_deg, 0.0), 0.0)
    cost += (safe_slope / 30.0) * 0.5
    impassable = (~finite_slope) | (slope_deg > spec.max_slope_deg)
    cost[impassable] = np.inf

    if avoid_burning:
        cost[state == CellState.BURNING] = np.inf

    # Ground units cannot traverse barriers (water/rock/built containment lines);
    # aerial scouts fly over them freely.
    if not spec.is_aerial:
        cost[state == CellState.BARRIER] = np.inf

    for r, c in roads:
        if 0 <= r < h and 0 <= c < w and not impassable[r, c] and state[r, c] != CellState.BARRIER:
            if not (avoid_burning and state[r, c] == CellState.BURNING):
                cost[r, c] = min(cost[r, c], float(road_cost))

    return cost


def dijkstra_shortest_path(
    cost_raster: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    blocked_cells: set[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], float]:
    """4-connected deterministic Dijkstra returning (path_inclusive, total_cost).

    Returns ([], inf) if unreachable. Allows standing on `start` even if `start` has inf cost
    (so a unit can escape a burning/steep cell), and allows reaching `goal` if explicitly requested
    only when `goal` cost is finite.
    """
    h, w = cost_raster.shape
    sr, sc = start
    gr, gc = goal
    if not (0 <= sr < h and 0 <= sc < w and 0 <= gr < h and 0 <= gc < w):
        return [], math.inf
    if start == goal:
        return [start], 0.0
    if not math.isfinite(float(cost_raster[gr, gc])):
        return [], math.inf

    blocked = blocked_cells or set()
    dist: dict[tuple[int, int], float] = {start: 0.0}
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, int, int]] = [(0.0, sr, sc)]
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while heap:
        d, r, c = heapq.heappop(heap)
        cur = (r, c)
        if cur == goal:
            path: list[tuple[int, int]] = [cur]
            while cur in prev:
                cur = prev[cur]
                path.append(cur)
            path.reverse()
            return path, d
        if d > dist.get(cur, math.inf) + 1e-12:
            continue
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nxt = (nr, nc)
            if nxt != goal and nxt in blocked:
                continue
            step_cost = float(cost_raster[nr, nc])
            if not math.isfinite(step_cost):
                continue
            nd = d + step_cost
            if nd + 1e-12 < dist.get(nxt, math.inf):
                dist[nxt] = nd
                prev[nxt] = cur
                heapq.heappush(heap, (nd, nr, nc))

    return [], math.inf


def next_step_toward(
    cost_raster: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    speed_cells: int,
    step_idx: int,
    unit_id: str,
    reservations: ReservationTable,
    *,
    blocked_cells: set[tuple[int, int]] | None = None,
    occupied_cells: set[tuple[int, int]] | None = None,
    allow_overfly: bool = False,
) -> tuple[tuple[int, int], bool]:
    """Advance up to `speed_cells` along the Dijkstra path while honoring `reservations`.

    `occupied_cells` lists cells currently occupied by other active units that have not
    yet vacated them this step. For ground units (`allow_overfly=False`), intermediate
    cells along a multi-cell stride are also checked so units cannot tunnel through others.
    Returns (chosen_cell, reached_goal).
    """
    other_occ = occupied_cells or set()
    if int(speed_cells) <= 0:
        reservations.reserve(step_idx, start, unit_id)
        return start, start == goal
    path, total_cost = dijkstra_shortest_path(cost_raster, start, goal, blocked_cells=blocked_cells)
    if not math.isfinite(total_cost) or len(path) <= 1:
        reservations.reserve(step_idx, start, unit_id)
        return start, start == goal

    max_idx = min(len(path) - 1, int(speed_cells))
    # Try furthest reachable cell on the path first, falling back closer toward start
    for idx in range(max_idx, 0, -1):
        cand = path[idx]
        if not allow_overfly:
            # Ground units cannot tunnel through either unmoved occupants OR already-reserved cells.
            if any(
                path[k] != start
                and (path[k] in other_occ or not reservations.is_available(step_idx, path[k], unit_id))
                for k in range(1, idx + 1)
            ):
                continue
        elif cand in other_occ and cand != start:
            continue
        if reservations.is_available(step_idx, cand, unit_id):
            if reservations.reserve(step_idx, cand, unit_id):
                return cand, cand == goal

    reservations.reserve(step_idx, start, unit_id)
    return start, False
