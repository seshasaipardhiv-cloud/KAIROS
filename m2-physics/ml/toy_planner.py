"""Standalone anisotropic MTT Dijkstra reference planner (m2-physics/ml/toy_planner.py).

Implements deterministic 8-neighbor shortest-path travel-time solving with
wind-aligned and slope-aligned elliptical ROS scaling [ASSUMPTION pending spec/physics.md].
Row 0 = north; arrays C-contiguous float32.
"""

from __future__ import annotations

import heapq
import math
from typing import Sequence

import numpy as np

# 8-connected neighbor offsets: (dr, dc, dist_mult)
NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


def directional_ros(
    base_ros: float,
    wx: float,
    wy: float,
    sx: float,
    sy: float,
    dr: float,
    dc: float,
    wind_gain: float = 0.65,
    slope_gain: float = 0.45,
) -> float:
    """Effective rate of spread (m/min) along step (dr, dc) [ASSUMPTION].

    Coordinate convention: row 0 = north => dc = +east (x), dr = +south (-y).
    """
    norm = math.hypot(dr, dc)
    if norm <= 1e-8:
        return base_ros
    ux, uy = dc / norm, -dr / norm  # unit vector in (east, north)
    w_mag = math.hypot(wx, wy)
    w_align = (ux * wx + uy * wy) / w_mag if w_mag > 1e-8 else 0.0
    s_mag = math.hypot(sx, sy)
    s_align = (ux * sx + uy * sy) / s_mag if s_mag > 1e-8 else 0.0
    # Smooth positive elliptical modulation
    w_fac = 1.0 + wind_gain * min(2.0, w_mag) * (0.5 + 0.5 * w_align) ** 2
    s_fac = 1.0 + slope_gain * min(1.5, s_mag) * max(0.0, s_align)
    return max(0.05, float(base_ros * w_fac * s_fac))


def mtt_dijkstra(
    ros_base: np.ndarray,
    wind_xy: tuple[float, float] = (0.0, 0.0),
    slope_xy: np.ndarray | None = None,
    barrier_mask: np.ndarray | None = None,
    ignitions: Sequence[tuple[int, int]] = ((0, 0),),
    cell_m: float = 50.0,
    max_time_min: float = 1e6,
) -> np.ndarray:
    """Deterministic anisotropic 8-neighbor Dijkstra travel-time solver (arrival_min f32)."""
    rb = np.asarray(ros_base, dtype=np.float32)
    rows, cols = int(rb.shape[0]), int(rb.shape[1])
    bar = np.zeros((rows, cols), dtype=bool) if barrier_mask is None else (np.asarray(barrier_mask) > 0.5)
    sx_arr = np.zeros((rows, cols), dtype=np.float32) if slope_xy is None else np.asarray(slope_xy[0], dtype=np.float32)
    sy_arr = np.zeros((rows, cols), dtype=np.float32) if slope_xy is None else np.asarray(slope_xy[1], dtype=np.float32)
    wx, wy = float(wind_xy[0]), float(wind_xy[1])

    dist = np.full((rows, cols), float(max_time_min), dtype=np.float64)
    heap: list[tuple[float, int, int]] = []
    for ir, ic in ignitions:
        r, c = int(np.clip(ir, 0, rows - 1)), int(np.clip(ic, 0, cols - 1))
        if not bar[r, c]:
            dist[r, c] = 0.0
            heapq.heappush(heap, (0.0, r, c))

    while heap:
        t_cur, r, c = heapq.heappop(heap)
        if t_cur > dist[r, c]:
            continue
        r0 = float(rb[r, c])
        sx0, sy0 = float(sx_arr[r, c]), float(sy_arr[r, c])
        for dr, dc, dmult in NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols or bar[nr, nc]:
                continue
            r_eff = 0.5 * (
                directional_ros(r0, wx, wy, sx0, sy0, dr, dc)
                + directional_ros(float(rb[nr, nc]), wx, wy, float(sx_arr[nr, nc]), float(sy_arr[nr, nc]), dr, dc)
            )
            step_t = (float(cell_m) * dmult) / max(1e-4, r_eff)
            nt = t_cur + step_t
            if nt < dist[nr, nc]:
                dist[nr, nc] = nt
                heapq.heappush(heap, (nt, nr, nc))

    return np.ascontiguousarray(dist, dtype=np.float32)


def make_eikonal_scenario(
    seed: int,
    rows: int = 20,
    cols: int = 20,
    cell_m: float = 50.0,
) -> dict[str, np.ndarray | tuple[float, float] | tuple[int, int] | float]:
    """Generate one randomized landscape/wind/barrier/ignition scenario for M2 experiments."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
    patch = np.exp(-(((xx - float(rng.uniform(-0.6, 0.6))) ** 2 + (yy - float(rng.uniform(-0.6, 0.6))) ** 2) / 0.35))
    ros_base = np.clip(float(rng.uniform(2.5, 6.5)) + float(rng.uniform(-1.2, 2.8)) * patch + rng.normal(0.0, 0.25, (rows, cols)), 0.8, 12.0).astype(np.float32)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    wmag = float(rng.uniform(0.0, 1.8))
    wind_xy = (wmag * math.cos(ang), wmag * math.sin(ang))
    slope_xy = np.stack([
        np.full((rows, cols), float(rng.uniform(-0.3, 0.3)), dtype=np.float32),
        np.full((rows, cols), float(rng.uniform(-0.3, 0.3)), dtype=np.float32),
    ], axis=0)
    barrier = np.zeros((rows, cols), dtype=np.float32)
    if rng.random() < 0.7:
        br = int(rng.integers(2, max(3, rows - 2)))
        c0 = int(rng.integers(1, max(2, cols // 2)))
        c1 = int(rng.integers(c0 + 2, max(c0 + 3, cols - 1)))
        barrier[br, c0:c1] = 1.0
    ign = (int(rng.integers(2, max(3, rows - 2))), int(rng.integers(2, max(3, cols - 2))))
    barrier[ign[0], ign[1]] = 0.0
    arr = mtt_dijkstra(ros_base, wind_xy=wind_xy, slope_xy=slope_xy, barrier_mask=barrier, ignitions=[ign], cell_m=cell_m)
    return {
        "ros_base": ros_base,
        "wind_xy": wind_xy,
        "slope_xy": slope_xy,
        "barrier": barrier,
        "ign": ign,
        "cell_m": float(cell_m),
        "arrival": arr,
    }
