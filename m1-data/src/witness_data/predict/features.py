"""Leakage-free wildfire susceptibility feature engineering (S9).

Explicitly forbids raw spatial coordinates (x, y, row, col, lat, lon, easting, northing)
and future weather observations (weather_step > cutoff_step).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

from ..terrain import topographic_position_index

FORBIDDEN_COORD_PATTERNS = (
    r"^(x|y|i|j|gx|gy|px|py|lng|x0|y0)$",
    r"^([a-z0-9]+_)?(row|col)(s|_idx|_id|_norm)?$",
    r"^(r|c)_norm$",
    r"^([a-z0-9]+_)?(lat|lon|lng)(gitude|itude)?(_deg|_rad|_wgs84|_norm)?(_\d+)?$",
    r"^([a-z0-9]+_)?(easting|northing)(_m|_km|_norm)?$",
    r"^(utm|pos|pixel|grid|cell|centroid|coord)_(x|y|i|j|r|c|lat|lon|0|1|row|col)(_m|_idx|_km)?$",
    r"^(x|y)_(m|km|utm|coord|pos|idx|\d+)$",
)


def compute_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    """Vapor Pressure Deficit (kPa) via Tetens approximation [VERIFY constants for operational use]."""
    t = float(temp_c)
    rh_raw = float(rh_pct)
    if not np.isfinite(t) or not np.isfinite(rh_raw):
        raise ValueError(f"compute_vpd_kpa requires finite inputs, got temp_c={temp_c}, rh_pct={rh_pct}")
    rh = float(np.clip(rh_raw, 0.0, 100.0))
    es = 0.6108 * np.exp((17.27 * t) / max(t + 237.3, 1.0))
    return float(max(0.0, es * (1.0 - rh / 100.0)))


def _safe_distance_m(mask: np.ndarray, cell_m: float) -> np.ndarray:
    m = np.asarray(mask) > 0
    if not np.any(m):
        diag = float(np.hypot(m.shape[0], m.shape[1]) * float(cell_m))
        return np.full(m.shape, diag, dtype=np.float32)
    return np.ascontiguousarray(distance_transform_edt(~m) * float(cell_m), dtype=np.float32)


def assert_no_leakage(feature_names: list[str], feature_meta: dict[str, Any]) -> None:
    """Raise ValueError if any coordinate feature or future-data flag is detected."""
    for name in feature_names:
        low = name.strip().lower()
        for pat in FORBIDDEN_COORD_PATTERNS:
            if re.match(pat, low):
                raise ValueError(f"Leakage violation: forbidden coordinate feature '{name}'")
    w_step = feature_meta.get("weather_step")
    cutoff = feature_meta.get("cutoff_step")
    if w_step is not None and cutoff is not None and int(w_step) > int(cutoff):
        raise ValueError(f"Leakage violation: weather_step={w_step} > cutoff_step={cutoff}")
    if feature_meta.get("uses_future_data", False):
        raise ValueError("Leakage violation: uses_future_data flag is True")


def build_feature_matrix(
    landscape: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
    cell_m: float,
    weather_step: int = 0,
    cutoff_step: int | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Construct leakage-free (N_cells, N_features) float32 matrix from Landscape + Weather at weather_step."""
    if not np.isfinite(float(cell_m)) or float(cell_m) <= 0.0:
        raise ValueError(f"cell_m must be finite and positive, got {cell_m}")
    if isinstance(weather_step, bool):
        raise TypeError("weather_step must be an integer, not bool")
    n_t = int(weather["t_min"].size)
    if weather_step < 0 or weather_step >= n_t:
        raise IndexError(f"weather_step={weather_step} out of range [0, {n_t - 1}]")
    if cutoff_step is not None and int(weather_step) > int(cutoff_step):
        raise ValueError(
            f"Leakage violation: requested weather_step={weather_step} exceeds cutoff_step={cutoff_step}"
        )

    slope = np.asarray(landscape["slope_rad"], dtype=np.float32)
    aspect = np.asarray(landscape["aspect_rad"], dtype=np.float32)
    if slope.shape != aspect.shape:
        raise ValueError(f"slope_rad shape {slope.shape} != aspect_rad shape {aspect.shape}")
    elev = np.asarray(landscape["elevation_m"], dtype=np.float32)
    fuel_load = np.asarray(landscape["fuel_load_kgm2"], dtype=np.float32)
    canopy = np.asarray(landscape["canopy_cover"], dtype=np.float32)
    m_dead = np.asarray(landscape["m_dead"], dtype=np.float32)
    road = np.asarray(landscape["road_mask"], dtype=np.uint8)
    water = np.asarray(landscape["water_mask"], dtype=np.uint8)
    asset = np.asarray(landscape["asset_value"], dtype=np.float32)

    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)
    tpi = topographic_position_index(elev, radius_cells=3)

    # Wind pushes upslope when wind_to aligns with (aspect + pi)
    wind_to_rad = float(np.deg2rad(float(weather["wind_to_deg"][weather_step])))
    wind_spd = float(weather["wind_speed_ms"][weather_step])
    upslope_rad = np.mod(aspect + np.pi, 2.0 * np.pi)
    wind_slope_align = (np.cos(wind_to_rad - upslope_rad) * np.sin(slope)).astype(np.float32)

    vpd = np.full(slope.shape, compute_vpd_kpa(float(weather["temp_c"][weather_step]), float(weather["rh_pct"][weather_step])), dtype=np.float32)
    wind_spd_grid = np.full(slope.shape, wind_spd, dtype=np.float32)
    dryness = np.clip(1.0 - m_dead, 0.0, 1.0).astype(np.float32)

    dist_road = _safe_distance_m(road, cell_m)
    dist_water = _safe_distance_m(water, cell_m)
    asset_thr = float(np.percentile(asset, 75)) if asset.size > 0 else 0.0
    asset_mask = asset > max(asset_thr, 0.0)
    dist_asset = _safe_distance_m(asset_mask, cell_m)

    cols_map: list[tuple[str, np.ndarray]] = [
        ("slope_rad", slope),
        ("aspect_sin", aspect_sin),
        ("aspect_cos", aspect_cos),
        ("tpi", tpi),
        ("wind_slope_alignment", wind_slope_align),
        ("wind_speed_ms", wind_spd_grid),
        ("vpd_kpa", vpd),
        ("dryness", dryness),
        ("fuel_load_kgm2", fuel_load),
        ("canopy_cover", canopy),
        ("dist_road_m", dist_road),
        ("dist_water_m", dist_water),
        ("dist_asset_m", dist_asset),
        ("fuel_load_ctx3", uniform_filter(fuel_load, size=3, mode="nearest").astype(np.float32)),
        ("fuel_load_ctx7", uniform_filter(fuel_load, size=7, mode="nearest").astype(np.float32)),
        ("slope_ctx3", uniform_filter(slope, size=3, mode="nearest").astype(np.float32)),
        ("slope_ctx7", uniform_filter(slope, size=7, mode="nearest").astype(np.float32)),
        ("canopy_ctx3", uniform_filter(canopy, size=3, mode="nearest").astype(np.float32)),
        ("canopy_ctx7", uniform_filter(canopy, size=7, mode="nearest").astype(np.float32)),
        ("dryness_ctx3", uniform_filter(dryness, size=3, mode="nearest").astype(np.float32)),
        ("dryness_ctx7", uniform_filter(dryness, size=7, mode="nearest").astype(np.float32)),
    ]

    names = [n for n, _ in cols_map]
    X = np.column_stack([arr.ravel().astype(np.float32) for _, arr in cols_map])
    meta = {
        "grid_shape": [int(slope.shape[0]), int(slope.shape[1])],
        "cell_m": float(cell_m),
        "weather_step": int(weather_step),
        "cutoff_step": int(cutoff_step) if cutoff_step is not None else int(weather_step),
        "t_min": float(weather["t_min"][weather_step]),
        "uses_future_data": False,
        "contains_raw_coordinates": False,
    }
    assert_no_leakage(names, meta)
    return np.ascontiguousarray(X, dtype=np.float32), names, meta
