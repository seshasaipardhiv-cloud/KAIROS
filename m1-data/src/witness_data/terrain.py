"""Terrain derivative helpers using Horn's (1981) 3x3 gradient operator.

Convention (CONTRACT_v0.1.md §1):
- Row 0 is north; column index increases east.
- aspect_rad is downslope azimuth, clockwise from north (0=N, pi/2=E, pi=S, 3*pi/2=W).
"""

from __future__ import annotations

import numpy as np


def horn_slope_aspect(elevation_m: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute (slope_rad, aspect_rad) as float32 C-contiguous arrays via Horn 3x3."""
    if elevation_m.ndim != 2:
        raise ValueError(f"Expected 2D elevation array, got {elevation_m.ndim}D")
    if not np.isfinite(float(cell_m)) or float(cell_m) <= 0.0:
        raise ValueError(f"cell_m must be finite and positive, got {cell_m}")
    z = np.asarray(elevation_m, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("horn_slope_aspect requires finite elevation_m (fill NaNs before computing slope/aspect)")
    padded = np.pad(z, pad_width=1, mode="edge")

    z_nw = padded[:-2, :-2]
    z_n = padded[:-2, 1:-1]
    z_ne = padded[:-2, 2:]
    z_w = padded[1:-1, :-2]
    z_e = padded[1:-1, 2:]
    z_sw = padded[2:, :-2]
    z_s = padded[2:, 1:-1]
    z_se = padded[2:, 2:]

    dz_dx = ((z_ne + 2.0 * z_e + z_se) - (z_nw + 2.0 * z_w + z_sw)) / (8.0 * float(cell_m))
    # Positive y points north (towards smaller row index)
    dz_dy = ((z_nw + 2.0 * z_n + z_ne) - (z_sw + 2.0 * z_s + z_se)) / (8.0 * float(cell_m))

    grad_mag = np.hypot(dz_dx, dz_dy)
    slope_rad = np.arctan(grad_mag)
    # Downslope vector is (-dz_dx, -dz_dy) in (east, north)
    aspect_rad = np.mod(np.arctan2(-dz_dx, -dz_dy), 2.0 * np.pi)
    flat = grad_mag < 1e-12
    aspect_rad = np.where(flat, 0.0, aspect_rad)

    return (
        np.ascontiguousarray(slope_rad, dtype=np.float32),
        np.ascontiguousarray(aspect_rad, dtype=np.float32),
    )


def topographic_position_index(elevation_m: np.ndarray, radius_cells: int = 3) -> np.ndarray:
    """Compute Topographic Position Index (cell elevation minus mean of neighborhood)."""
    from scipy.ndimage import uniform_filter

    if isinstance(radius_cells, bool) or int(radius_cells) < 0:
        raise ValueError(f"radius_cells must be non-negative int, got {radius_cells!r}")
    z = np.asarray(elevation_m, dtype=np.float64)
    size = 2 * int(radius_cells) + 1
    mean_nb = uniform_filter(z, size=size, mode="nearest")
    return np.ascontiguousarray(z - mean_nb, dtype=np.float32)


def circular_mean_rad(angles_rad: np.ndarray, weights: np.ndarray | None = None, axis: int | None = None) -> np.ndarray:
    """Weighted circular mean of angles in radians, returned in [0, 2*pi)."""
    ang = np.asarray(angles_rad, dtype=np.float64)
    if weights is None:
        s = np.sin(ang)
        c = np.cos(ang)
    else:
        w = np.asarray(weights, dtype=np.float64)
        s = w * np.sin(ang)
        c = w * np.cos(ang)
    sum_s = np.sum(s, axis=axis)
    sum_c = np.sum(c, axis=axis)
    return np.mod(np.arctan2(sum_s, sum_c), 2.0 * np.pi)


def circular_resultant_length(angles_rad: np.ndarray, weights: np.ndarray | None = None, axis: int | None = None) -> np.ndarray:
    """Mean resultant length R in [0, 1] (1 = aligned, 0 = uniform/dispersed)."""
    ang = np.asarray(angles_rad, dtype=np.float64)
    if ang.size == 0:
        return np.array(0.0, dtype=np.float64) if axis is None else np.zeros(tuple(d for i, d in enumerate(ang.shape) if i != axis), dtype=np.float64)
    if weights is None:
        sum_s = np.sum(np.sin(ang), axis=axis)
        sum_c = np.sum(np.cos(ang), axis=axis)
        denom = float(ang.size) if axis is None else float(ang.shape[axis])
    else:
        w = np.asarray(weights, dtype=np.float64)
        sum_s = np.sum(w * np.sin(ang), axis=axis)
        sum_c = np.sum(w * np.cos(ang), axis=axis)
        denom = np.maximum(np.sum(w, axis=axis), 1e-12)
    return np.clip(np.hypot(sum_s, sum_c) / np.maximum(denom, 1e-12), 0.0, 1.0)
