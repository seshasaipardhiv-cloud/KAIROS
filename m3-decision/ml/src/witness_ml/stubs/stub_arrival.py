"""Stub ArrivalFields generator matching CONTRACT_v0.1.md §10 (no hardcoded grid sizes)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contract import validate_arrival_fields
from ..repro import uniform01


def generate_stub_arrival_fields(
    scenario: dict[str, Any],
    landscape: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Produce deterministic wind-skewed ArrivalFields (p20/p50/p80/burn_prob) as float32 C-contiguous arrays."""
    g = scenario["config"]["grid"]
    rows, cols = int(g["rows"]), int(g["cols"])
    cell_m = float(g["cell_m"])
    dt_min = float(g["dt_min"])
    horizon_min = float(weather["t_min"][-1]) if weather["t_min"].size else dt_min
    seed = int(scenario["seed"])

    yy, xx = np.indices((rows, cols), dtype=np.float64)
    # Use initial mean wind vector to skew arrival estimates downwind
    n_w = min(4, int(weather["wind_to_deg"].size))
    w_rad = np.deg2rad(np.asarray(weather["wind_to_deg"][:n_w], dtype=np.float64))
    w_spd = float(np.mean(weather["wind_speed_ms"][:n_w])) if n_w else 5.0
    dir_e = float(np.mean(np.sin(w_rad))) if n_w else 0.7
    dir_n = float(np.mean(np.cos(w_rad))) if n_w else 0.7
    # Row increases southward, so north component negates
    dir_r = -dir_n
    dir_c = dir_e

    best_p50 = np.full((rows, cols), np.inf, dtype=np.float64)
    fuel = np.maximum(np.asarray(landscape["fuel_load_kgm2"], dtype=np.float64), 0.1)
    m_dead = np.clip(np.asarray(landscape["m_dead"], dtype=np.float64), 0.02, 1.0)
    base_speed_mpm = max(2.5, 4.0 + 0.8 * w_spd)  # [ASSUMPTION] stub m/min spread rate

    for ig in scenario["ignitions"]:
        ir, ic, t0 = float(ig["row"]), float(ig["col"]), float(ig["t_min"])
        dr = yy - ir
        dc = xx - ic
        dist_cells = np.hypot(dr, dc)
        dist_m = dist_cells * cell_m
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_align = np.where(dist_cells > 1e-9, (dr * dir_r + dc * dir_c) / dist_cells, 0.0)
        wind_mult = np.clip(1.0 + 0.45 * cos_align, 0.45, 1.85)
        fuel_mult = np.clip(0.6 + 0.25 * fuel, 0.4, 1.8) * np.clip(1.15 - m_dead, 0.3, 1.2)
        eta = t0 + dist_m / np.maximum(base_speed_mpm * wind_mult * fuel_mult, 0.5)
        best_p50 = np.minimum(best_p50, eta)

    non_burn = (landscape["water_mask"] == 1) | (landscape["road_mask"] == 1) | (landscape["valid_mask"] == 0)
    best_p50 = np.where(non_burn, np.inf, best_p50)

    spread_factor = np.full((rows, cols), 0.18, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            spread_factor[r, c] = 0.14 + 0.10 * uniform01(seed, r * cols + c, 0, stream_id=301)

    p50 = np.where(np.isfinite(best_p50), best_p50, np.inf).astype(np.float32)
    p20 = np.where(np.isfinite(best_p50), best_p50 * (1.0 - spread_factor), np.inf).astype(np.float32)
    p80 = np.where(np.isfinite(best_p50), best_p50 * (1.0 + spread_factor), np.inf).astype(np.float32)

    # Smooth burn probability in [0, 1] relative to horizon_min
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
