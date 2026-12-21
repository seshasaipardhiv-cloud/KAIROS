"""Standalone contract-compatible toy wildfire propagator (m1-data/ml/toy_sim.py).

Produces deterministic (state_t, arrival_min, units, obs_mask, metrics) sequences
from any config-specified grid (never hardcoded 64/100/10). Tagged 'simulated'.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import numpy as np

MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def noise_u64(seed: int, cell_id: int, step: int, stream_id: int = 0) -> int:
    """Counter-based splitmix64-style noise [ASSUMPTION pending m2-physics/spec/rng.md]."""
    h = splitmix64(seed & MASK64)
    h = splitmix64(h ^ (cell_id & MASK64))
    h = splitmix64(h ^ ((step * 0xD2B74407B1CE6E93) & MASK64))
    return splitmix64(h ^ ((stream_id * 0x9E3779B97F4A7C15) & MASK64))


def _u01(seed: int, cell_id: int, step: int, stream_id: int = 0) -> float:
    return (noise_u64(seed, cell_id, step, stream_id) >> 11) * (1.0 / (1 << 53))


def compute_run_hash(state_t: np.ndarray, arrival_min: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(state_t, dtype="<i1").tobytes(order="C"))
    h.update(np.ascontiguousarray(arrival_min, dtype="<f4").tobytes(order="C"))
    return h.hexdigest()


def simulate_fire(
    landscape: Mapping[str, np.ndarray],
    weather: Mapping[str, np.ndarray],
    ignitions: list[dict[str, Any]],
    cell_m: float,
    dt_min: float,
    seed: int,
    ros_mult_field: np.ndarray | None = None,
    base_spread_prob: float = 0.42,
    burnout_steps: int = 4,
) -> dict[str, Any]:
    """Simulate a deterministic wildfire trajectory obeying CONTRACT_v0.1.md."""
    elev = np.asarray(landscape["elevation_m"], dtype=np.float32)
    rows, cols = int(elev.shape[0]), int(elev.shape[1])
    t_steps = int(np.asarray(weather["t_min"]).shape[0])
    water = np.asarray(landscape["water_mask"], dtype=np.uint8)
    valid = np.asarray(landscape["valid_mask"], dtype=np.uint8)
    fuel_load = np.asarray(landscape["fuel_load_kgm2"], dtype=np.float32)
    m_dead = np.asarray(landscape["m_dead"], dtype=np.float32)
    slope = np.asarray(landscape["slope_rad"], dtype=np.float32)
    aspect = np.asarray(landscape["aspect_rad"], dtype=np.float32)
    rmult = (
        np.ones((rows, cols), dtype=np.float32)
        if ros_mult_field is None
        else np.asarray(ros_mult_field, dtype=np.float32)
    )

    state = np.zeros((rows, cols), dtype=np.int8)
    state[(water > 0) | (valid == 0)] = 4  # non-burnable
    arrival_min = np.full((rows, cols), np.inf, dtype=np.float32)
    burn_age = np.zeros((rows, cols), dtype=np.int32)
    state_t = np.zeros((t_steps, rows, cols), dtype=np.int8)

    wind_speed = np.asarray(weather["wind_speed_ms"], dtype=np.float32)
    wind_to_deg = np.asarray(weather["wind_to_deg"], dtype=np.float32)

    for t in range(t_steps):
        cur_t = float(t * dt_min)
        for ign in ignitions:
            if abs(float(ign["t_min"]) - cur_t) < 1e-6 or (t == 0 and float(ign["t_min"]) <= 0.0):
                ir = int(np.clip(ign["row"], 0, rows - 1))
                ic = int(np.clip(ign["col"], 0, cols - 1))
                if state[ir, ic] == 0:
                    state[ir, ic] = 1
                    arrival_min[ir, ic] = cur_t

        state_t[t] = state

        w_rad = math.radians(float(wind_to_deg[t]))
        wx, wy = math.sin(w_rad), -math.cos(w_rad)  # row 0 = north
        ws = float(wind_speed[t])
        next_state = state.copy()

        burning = np.argwhere(state == 1)
        for r_i, c_i in burning:
            r, c = int(r_i), int(c_i)
            burn_age[r, c] += 1
            if burn_age[r, c] >= burnout_steps:
                next_state[r, c] = 2  # burned
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                        continue
                    if state[nr, nc] != 0:
                        continue
                    norm = math.hypot(dr, dc)
                    align = (dr * wy + dc * wx) / norm
                    wind_fac = 1.0 + 0.07 * ws * max(-0.25, align)
                    # Uphill alignment boost (downslope azimuth = aspect)
                    asp = float(aspect[nr, nc])
                    up_x, up_y = -math.sin(asp), math.cos(asp)
                    up_align = (dr * up_y + dc * up_x) / norm
                    slope_fac = 1.0 + 1.2 * float(slope[nr, nc]) * max(0.0, up_align)
                    fuel_fac = float(np.clip(fuel_load[nr, nc] / 1.5, 0.3, 2.0))
                    moist_fac = float(np.clip(1.3 - 2.6 * float(m_dead[nr, nc]), 0.2, 1.3))
                    prob = (
                        base_spread_prob
                        * wind_fac
                        * slope_fac
                        * fuel_fac
                        * moist_fac
                        * float(np.clip(rmult[nr, nc], 0.1, 3.0))
                    )
                    prob = float(np.clip(prob, 0.0, 0.96))
                    if _u01(seed, nr * cols + nc, t, stream_id=1) < prob:
                        next_state[nr, nc] = 1
                        if not math.isfinite(float(arrival_min[nr, nc])):
                            arrival_min[nr, nc] = float((t + 1) * dt_min)
        state = next_state

    state_t = np.ascontiguousarray(state_t, dtype=np.int8)
    arrival_min = np.ascontiguousarray(arrival_min, dtype=np.float32)
    burned_ha = float(np.sum(np.isin(state_t[-1], [1, 2, 3])) * (cell_m * cell_m) / 10_000.0)
    return {
        "state_t": state_t,
        "arrival_min": arrival_min,
        "burned_ha": burned_ha,
        "run_hash": compute_run_hash(state_t, arrival_min),
        "tag": "simulated",
    }
