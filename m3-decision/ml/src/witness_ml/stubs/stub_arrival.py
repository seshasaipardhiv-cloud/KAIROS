"""Stub ArrivalFields generator matching CONTRACT_v0.1.md §10 (no hardcoded grid sizes).

Uses fast 8-connected Dijkstra propagation respecting road/water/valid barriers,
slope/aspect upslope-wind alignment, and trust-map uncertainty widening.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np

from ..contract import validate_arrival_fields
from ..repro import uniform01

_NEIGHBORS_8 = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
)


def generate_stub_arrival_fields(
    scenario: dict[str, Any],
    landscape: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Produce deterministic barrier-aware ArrivalFields (p20/p50/p80/burn_prob) as float32 C-contiguous."""
    g = scenario["config"]["grid"]
    rows, cols = int(g["rows"]), int(g["cols"])
    cell_m = float(g["cell_m"])
    dt_min = float(g["dt_min"])
    horizon_min = float(weather["t_min"].size * dt_min) if weather["t_min"].size else dt_min
    seed = int(scenario["seed"])

    # Normalized mean initial wind direction (row increases south, so north component negates)
    n_w = min(4, int(weather["wind_to_deg"].size))
    if n_w > 0:
        w_rad = np.deg2rad(np.asarray(weather["wind_to_deg"][:n_w], dtype=np.float64))
        w_spd = float(np.mean(weather["wind_speed_ms"][:n_w]))
        rh_mean = float(np.mean(weather["rh_pct"][:n_w]))
        dir_e = float(np.mean(np.sin(w_rad)))
        dir_n = float(np.mean(np.cos(w_rad)))
        norm = float(np.hypot(dir_e, dir_n))
        if norm > 1e-6:
            dir_r, dir_c = -dir_n / norm, dir_e / norm
        else:
            dir_r, dir_c = 0.0, 0.0
    else:
        w_spd, rh_mean, dir_r, dir_c = 5.0, 35.0, -0.7071, 0.7071

    fuel = np.maximum(np.asarray(landscape["fuel_load_kgm2"], dtype=np.float64), 0.1)
    canopy = np.clip(np.asarray(landscape["canopy_cover"], dtype=np.float64), 0.0, 1.0)
    m_dead = np.clip(np.asarray(landscape["m_dead"], dtype=np.float64), 0.02, 1.0)
    slope = np.asarray(landscape["slope_rad"], dtype=np.float64)
    aspect = np.asarray(landscape["aspect_rad"], dtype=np.float64)
    trust = np.clip(np.asarray(landscape["trust"], dtype=np.float64), 0.0, 1.0)
    non_burn = (landscape["water_mask"] == 1) | (landscape["road_mask"] == 1) | (landscape["valid_mask"] == 0)

    rh_mult = float(np.clip((100.0 - rh_mean) / 70.0, 0.3, 1.5))
    base_speed_mpm = max(2.5, 4.0 + 0.8 * w_spd) * rh_mult  # [ASSUMPTION] stub m/min spread rate
    fuel_mult = np.clip(0.6 + 0.25 * fuel, 0.4, 1.8) * np.clip(1.15 - m_dead, 0.3, 1.2) * np.clip(1.15 - 0.3 * canopy, 0.6, 1.15)
    upslope_r = np.cos(aspect)    # aspect=0 (downslope N) -> upslope S (+r)
    upslope_c = -np.sin(aspect)   # aspect=pi/2 (downslope E) -> upslope W (-c)

    # Track earliest ignition t0 per cell so uncertainty widens travel time (never precedes ignition!)
    best_p50 = np.full((rows, cols), np.inf, dtype=np.float64)
    best_t0 = np.full((rows, cols), 0.0, dtype=np.float64)
    pq: list[tuple[float, int, int]] = []
    for ig in scenario["ignitions"]:
        ir, ic, t0 = int(ig["row"]), int(ig["col"]), float(ig["t_min"])
        if 0 <= ir < rows and 0 <= ic < cols and not non_burn[ir, ic] and t0 < best_p50[ir, ic]:
            best_p50[ir, ic] = t0
            best_t0[ir, ic] = t0
            heapq.heappush(pq, (t0, ir, ic))

    while pq:
        t_cur, r, c = heapq.heappop(pq)
        if t_cur > best_p50[r, c] + 1e-9:
            continue
        for dr, dc, step_len in _NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or non_burn[nr, nc]:
                continue
            step_ur, step_uc = dr / step_len, dc / step_len
            cos_w = step_ur * dir_r + step_uc * dir_c
            cos_slope = step_ur * upslope_r[nr, nc] + step_uc * upslope_c[nr, nc]
            wind_mult = float(np.clip(1.0 + 0.45 * cos_w, 0.45, 1.85))
            slope_mult = float(np.clip(1.0 + 0.65 * np.sin(slope[nr, nc]) * cos_slope, 0.6, 1.8))
            spd = max(base_speed_mpm * wind_mult * slope_mult * float(fuel_mult[nr, nc]), 0.5)
            t_next = t_cur + (step_len * cell_m) / spd
            if t_next < best_p50[nr, nc]:
                best_p50[nr, nc] = t_next
                best_t0[nr, nc] = best_t0[r, c]
                heapq.heappush(pq, (t_next, nr, nc))

    # Low-trust cells widen arrival travel-time uncertainty (never sets p20 before ignition t0)
    spread_factor = np.full((rows, cols), 0.18, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            noise_s = 0.14 + 0.10 * uniform01(seed, r * cols + c, 0, stream_id=301)
            spread_factor[r, c] = np.clip(noise_s + 0.25 * (1.0 - float(trust[r, c])), 0.05, 0.55)

    travel_p50 = np.maximum(best_p50 - best_t0, 0.0)
    p50 = np.where(np.isfinite(best_p50), best_p50, np.inf).astype(np.float32)
    p20 = np.where(np.isfinite(best_p50), best_t0 + travel_p50 * (1.0 - spread_factor), np.inf).astype(np.float32)
    p80 = np.where(np.isfinite(best_p50), best_t0 + travel_p50 * (1.0 + spread_factor), np.inf).astype(np.float32)

    scale_min = max(dt_min * 2.0, 20.0)
    with np.errstate(over="ignore"):
        prob = np.where(
            np.isfinite(best_p50),
            1.0 / (1.0 + np.exp((best_p50 - horizon_min * 0.95) / scale_min)),
            0.0,
        )
    burn_prob = np.clip(prob, 0.0, 1.0).astype(np.float32)

    arrs = {
        "p20_min": np.ascontiguousarray(p20, dtype=np.float32),
        "p50_min": np.ascontiguousarray(p50, dtype=np.float32),
        "p80_min": np.ascontiguousarray(p80, dtype=np.float32),
        "burn_prob": np.ascontiguousarray(burn_prob, dtype=np.float32),
    }
    errs = validate_arrival_fields(arrs, (rows, cols))
    if errs:
        raise ValueError("Stub ArrivalFields failed validation: " + "; ".join(errs))
    return arrs
