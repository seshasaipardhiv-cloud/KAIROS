"""S7: Hungarian assignment augmented with LP dual shadow prices for contention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .units import Unit


@dataclass(frozen=True)
class DispatchTask:
    task_id: str
    mode: str                 # "build_line", "suppress", or "observe"
    target: tuple[int, int]
    base_value: float
    reason: str
    shadow_price: float = 0.0


def load_dual_prices_from_fixture(fixture_data: dict[str, Any]) -> dict[tuple[int, int], float]:
    """Convert LP cell_duals dict (e.g., 'fire:1,2' / 'asset:3,4') into per-cell shadow prices."""
    prices: dict[tuple[int, int], float] = {}
    duals = fixture_data.get("duals", {})
    for key, val in duals.get("cell_duals", {}).items():
        if ":" not in key:
            continue
        _, coord = key.split(":", 1)
        r_s, c_s = coord.split(",", 1)
        rc = (int(r_s), int(c_s))
        prices[rc] = max(prices.get(rc, 0.0), abs(float(val)))
    return prices


def estimate_contention_prices(
    tasks: list[DispatchTask],
    unit_budget_dual: float = 0.0,
) -> dict[tuple[int, int], float]:
    """Compute derived local contention shadow prices when live LP duals are not available.

    Tagged `derived` proxy: combines task count contention per neighborhood with optional
    oracle unit_budget_dual.
    """
    prices: dict[tuple[int, int], float] = {}
    for t in tasks:
        r, c = t.target
        nbr_count = sum(1 for other in tasks if abs(other.target[0] - r) + abs(other.target[1] - c) <= 2)
        prices[t.target] = float(unit_budget_dual + 0.1 * max(0, nbr_count - 1))
    return prices


def assign_units_hungarian(
    units: list[Unit],
    tasks: list[DispatchTask],
    *,
    use_dual_prices: bool = True,
    dual_price_weight: float = 0.5,
    cell_shadow_prices: dict[tuple[int, int], float] | None = None,
    contention_penalties: dict[tuple[int, int], float] | None = None,
    cost_rasters: dict[str, np.ndarray] | None = None,
    max_euclid_cells_by_unit: dict[str, float] | None = None,
    head_attack_bias: float = 1.0,
    asset_priority_weight: float = 1.0,
) -> dict[str, DispatchTask]:
    """Solve minimum-cost assignment of eligible units to tasks using Hungarian algorithm.

    - `cell_shadow_prices`: positive **value** shadow prices (e.g. LP fire duals) -> subtracted from cost.
    - `contention_penalties`: local crowding penalties -> added to cost so crowded neighborhoods
      are discouraged rather than rewarded.
    - `cost_rasters`: optional per-unit Dijkstra cost rasters (`unit_id -> (H, W) float`);
      when provided, unreachable targets (`inf`) are skipped cleanly.
    Returns mapping `{unit_id: DispatchTask}`.
    """
    if not units or not tasks:
        return {}

    from .pathing import dijkstra_shortest_path

    prices = cell_shadow_prices or {}
    penalties = contention_penalties or {}
    rasters = cost_rasters or {}
    BIG_COST = 1e6
    n_u = len(units)
    n_t = len(tasks)
    # Append n_u dummy idle columns at tiny positive cost (1e-9) so break-even 0.0 tasks still assign,
    # while strictly net-negative tasks (travel_cost > value + dual_bonus - contention_pen) leave the unit unassigned.
    cost_mat = np.full((n_u, n_t + n_u), BIG_COST, dtype=np.float64)
    for i in range(n_u):
        cost_mat[i, n_t + i] = 1e-9

    dijkstra_cache: dict[tuple[str, tuple[int, int]], float] = {}
    for i, u in enumerate(units):
        raster = rasters.get(u.unit_id)
        for j, t in enumerate(tasks):
            if t.mode == "suppress" and not u.spec.can_suppress:
                continue
            if t.mode == "build_line" and not u.spec.can_build_line:
                continue
            if t.mode == "observe" and not u.spec.can_observe:
                continue
            if t.mode in ("suppress", "build_line") and u.capacity < 1.0:
                continue
            if max_euclid_cells_by_unit is not None and u.unit_id in max_euclid_cells_by_unit:
                euclid = math.hypot(u.cell[0] - t.target[0], u.cell[1] - t.target[1])
                if euclid > max_euclid_cells_by_unit[u.unit_id]:
                    continue

            if raster is not None:
                key = (u.unit_id, t.target)
                if key not in dijkstra_cache:
                    # Allow reaching a burning target via its cheapest finite 4-neighbor
                    h_r, w_r = raster.shape
                    tr, tc = t.target
                    if math.isfinite(float(raster[tr, tc])):
                        _, d_val = dijkstra_shortest_path(raster, u.cell, t.target)
                    else:
                        best_d = math.inf
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = tr + dr, tc + dc
                            if 0 <= nr < h_r and 0 <= nc < w_r and math.isfinite(float(raster[nr, nc])):
                                _, nd = dijkstra_shortest_path(raster, u.cell, (nr, nc))
                                best_d = min(best_d, nd)
                        d_val = best_d
                    dijkstra_cache[key] = d_val
                dist = dijkstra_cache[key]
                if not math.isfinite(dist):
                    continue
            else:
                dist = float(abs(u.cell[0] - t.target[0]) + abs(u.cell[1] - t.target[1]))
            travel_cost = dist / max(1.0, float(u.spec.speed_cells_per_step))

            value = float(t.base_value)
            if t.reason.startswith("cut_") or "asset" in t.reason:
                value *= asset_priority_weight
            elif "head" in t.reason:
                value *= head_attack_bias

            dual_bonus = 0.0
            contention_pen = 0.0
            if use_dual_prices:
                sp = max(float(t.shadow_price), float(prices.get(t.target, 0.0)))
                dual_bonus = float(dual_price_weight) * sp
                contention_pen = float(dual_price_weight) * float(penalties.get(t.target, 0.0))

            # Minimize (travel_cost + contention_pen - effective_value - dual_bonus)
            c_val = travel_cost + contention_pen - value - dual_bonus
            if not math.isfinite(c_val):
                c_val = BIG_COST
            cost_mat[i, j] = c_val

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    assignments: dict[str, DispatchTask] = {}
    for r, c in zip(row_ind, col_ind, strict=True):
        if int(c) < n_t and cost_mat[r, c] <= 0.0:
            assignments[units[int(r)].unit_id] = tasks[int(c)]
    return assignments
