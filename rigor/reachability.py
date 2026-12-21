"""Feature 7: Time-dependent operational reachability and safe cut-search pruning.

Respects:
- Unit travel speed (cells/min or m/min via cell_m & dt_min)
- Slope/barrier impassability (aligned with m3-decision/witness_m3/pathing.py)
- Fire-arrival safety margin: unit_arrival_min + safety_margin_min < fire_arrival_min
- Horizon time limit

Provides an inspectable UI overlay export (JSON-serializable) and safe-pruning verification
against exhaustive brute-force shortest paths on small grids.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np


def compute_unit_reachability(
    start_rc: tuple[int, int],
    fire_arrival_min: np.ndarray,
    slope_deg: np.ndarray,
    barrier_mask: np.ndarray,
    *,
    cell_m: float,
    unit_speed_mps: float,
    max_slope_deg: float = 35.0,
    horizon_min: float = 180.0,
    safety_margin_min: float = 0.0,
    road_mask: np.ndarray | None = None,
    road_speed_mult: float = 1.5,
) -> dict[str, Any]:
    """Compute time-dependent 4-connected Dijkstra reachability under fire-arrival safety rules."""
    h, w = fire_arrival_min.shape
    sr, sc = int(start_rc[0]), int(start_rc[1])
    if not (0 <= sr < h and 0 <= sc < w):
        raise ValueError(f"start_rc {start_rc} out of bounds for shape {(h, w)}")
    if unit_speed_mps <= 0.0:
        raise ValueError("unit_speed_mps must be positive")
    if safety_margin_min < 0.0:
        raise ValueError("safety_margin_min must be non-negative")

    step_time_base_min = (float(cell_m) / float(unit_speed_mps)) / 60.0
    arrival = np.full((h, w), np.inf, dtype=np.float64)
    arrival[sr, sc] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, sr, sc)]

    while pq:
        t, r, c = heapq.heappop(pq)
        if t > arrival[r, c] + 1e-12:
            continue
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if int(barrier_mask[nr, nc]) != 0 and float(max_slope_deg) < 89.0:
                continue
            sl = float(slope_deg[nr, nc])
            if not math.isfinite(sl) or sl > float(max_slope_deg):
                continue
            # Mild slope slowdown aligned with pathing.py cost structure
            slope_mult = 1.0 + max(sl, 0.0) / 60.0
            on_road = road_mask is not None and int(road_mask[nr, nc]) != 0
            edge_min = step_time_base_min * (slope_mult / float(road_speed_mult) if on_road else slope_mult)
            nt = t + edge_min
            if nt > float(horizon_min) + 1e-9:
                continue
            # Fire-arrival safety constraint: never weaken!
            if nt + float(safety_margin_min) >= float(fire_arrival_min[nr, nc]):
                continue
            if nt + 1e-12 < arrival[nr, nc]:
                arrival[nr, nc] = nt
                heapq.heappush(pq, (nt, nr, nc))

    reachable_mask = np.isfinite(arrival)
    return {
        "start_rc": [sr, sc],
        "unit_arrival_min": arrival,
        "reachable_mask": reachable_mask,
        "reachable_fraction": round(float(np.mean(reachable_mask)), 6),
        "safe_prune_mask": ~reachable_mask,
        "ui_overlay": {
            "layer": "reachability",
            "tag": "derived",
            "shape": [int(h), int(w)],
            "horizon_min": float(horizon_min),
            "safety_margin_min": float(safety_margin_min),
            "mask": reachable_mask.astype(np.uint8).tolist(),
        },
    }


def brute_force_reachable_mask(
    start_rc: tuple[int, int],
    fire_arrival_min: np.ndarray,
    slope_deg: np.ndarray,
    barrier_mask: np.ndarray,
    *,
    cell_m: float,
    unit_speed_mps: float,
    max_slope_deg: float = 35.0,
    horizon_min: float = 180.0,
    safety_margin_min: float = 0.0,
) -> np.ndarray:
    """Bellman-Ford exhaustive relaxation reference for verifying Dijkstra reachability on small grids."""
    h, w = fire_arrival_min.shape
    step_base = (float(cell_m) / float(unit_speed_mps)) / 60.0
    dist = np.full((h, w), np.inf, dtype=np.float64)
    dist[start_rc[0], start_rc[1]] = 0.0
    for _ in range(h * w):
        changed = False
        for r in range(h):
            for c in range(w):
                if not math.isfinite(dist[r, c]):
                    continue
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    if int(barrier_mask[nr, nc]) != 0 and float(max_slope_deg) < 89.0:
                        continue
                    sl = float(slope_deg[nr, nc])
                    if not math.isfinite(sl) or sl > float(max_slope_deg):
                        continue
                    nt = dist[r, c] + step_base * (1.0 + max(sl, 0.0) / 60.0)
                    if nt > float(horizon_min) + 1e-9:
                        continue
                    if nt + float(safety_margin_min) >= float(fire_arrival_min[nr, nc]):
                        continue
                    if nt + 1e-12 < dist[nr, nc]:
                        dist[nr, nc] = nt
                        changed = True
        if not changed:
            break
    return np.isfinite(dist)
