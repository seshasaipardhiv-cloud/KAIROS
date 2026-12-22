"""Cleaning, unit conversion, wind convention, gap filling, and regridding (S4)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from .config import load_fuel_table
from .contract import LANDSCAPE_SPEC, WEATHER_SPEC
from .loaders.schema_match import SchemaMatcher
from .terrain import horn_slope_aspect

SENTINEL_VALUES = (-9999.0, -999.0, -32768.0, 9999.0, 99999.0)
MAX_SLOPE_RAD = float(np.deg2rad(85.0))
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "wind_speed_ms": (0.0, 50.0),
    "wind_to_deg": (0.0, 360.0),
    "temp_c": (-60.0, 65.0),
    "rh_pct": (0.0, 100.0),
    "precip_mm": (0.0, 500.0),
}


def replace_sentinels_with_nan(arr: np.ndarray) -> tuple[np.ndarray, int]:
    a = np.asarray(arr, dtype=np.float64).copy()
    mask = ~np.isfinite(a)
    sent_mask = np.zeros(a.shape, dtype=bool)
    for sv in SENTINEL_VALUES:
        sent_mask |= np.isfinite(a) & np.isclose(a, sv, rtol=0.0, atol=1e-3)
    count = int(np.sum(sent_mask))
    a[mask | sent_mask] = np.nan
    return a, count


def fill_nan_nearest(arr: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).copy()
    if a.size == 0:
        return a
    invalid = ~np.isfinite(a)
    if not np.any(invalid):
        return a
    if np.all(invalid):
        return np.full(a.shape, float(fallback), dtype=np.float64)
    _, indices = distance_transform_edt(invalid, return_distances=True, return_indices=True)
    return a[tuple(indices)]


def circular_interp_deg(t_obs: np.ndarray, deg_obs: np.ndarray, t_target: np.ndarray) -> np.ndarray:
    """Interpolate bearings in degrees [0, 360) via Cartesian (u, v) = (sin, cos) components."""
    t_o = np.asarray(t_obs, dtype=np.float64)
    d_o = np.asarray(deg_obs, dtype=np.float64)
    t_q = np.asarray(t_target, dtype=np.float64)
    valid = np.isfinite(t_o) & np.isfinite(d_o)
    if not np.any(valid):
        return np.zeros_like(t_q, dtype=np.float64)
    t_o = t_o[valid]
    d_o = d_o[valid]
    order = np.argsort(t_o)
    t_o = t_o[order]
    rad = np.deg2rad(d_o[order])
    u = np.interp(t_q, t_o, np.sin(rad))
    v = np.interp(t_q, t_o, np.cos(rad))
    ang = np.mod(np.rad2deg(np.arctan2(u, v)), 360.0)
    # Guard exact 180-degree opposite bearing cancellation (u,v ~ 0): fall back to nearest observed bearing
    mag = np.hypot(u, v)
    degenerate = mag < 1e-9
    if np.any(degenerate):
        idx = np.clip(np.searchsorted(t_o, t_q[degenerate], side="left"), 0, t_o.size - 1)
        ang[degenerate] = np.mod(d_o[order][idx], 360.0)
    return ang


def spread_precipitation(values: np.ndarray) -> np.ndarray:
    """Conserve precipitation across missing intervals by uniform spreading (never linear interp)."""
    out = np.asarray(values, dtype=np.float64).copy()
    n = out.size
    i = 0
    while i < n:
        if np.isnan(out[i]):
            start = i
            while i < n and np.isnan(out[i]):
                i += 1
            if i < n and out[i] > 0.0:
                span = i - start + 1
                share = out[i] / float(span)
                out[start : i + 1] = share
            else:
                out[start:i] = 0.0
        else:
            i += 1
    out = np.maximum(np.nan_to_num(out, nan=0.0), 0.0)
    return out


def _convert_unit(canon: str, vals: np.ndarray, unit_hint: str | None) -> tuple[np.ndarray, str | None]:
    a = vals.copy()
    finite = a[np.isfinite(a)]
    if canon == "wind_speed_ms":
        if unit_hint in ("kmh", "kph"):
            return a / 3.6, "km/h->m/s"
        if unit_hint == "mph":
            return a * 0.44704, "mph->m/s"
        if unit_hint == "kt":
            return a * 0.5144444444444445, "kt->m/s"
    elif canon == "temp_c":
        if unit_hint == "F" or (unit_hint is None and finite.size and 55.0 < float(np.median(finite)) < 140.0):
            return (a - 32.0) * 5.0 / 9.0, "F->C"
        if unit_hint == "K" or (unit_hint is None and finite.size and float(np.median(finite)) > 200.0):
            return a - 273.15, "K->C"
    elif canon == "rh_pct":
        if unit_hint == "frac" or (unit_hint is None and finite.size and float(np.max(finite)) <= 1.05 and float(np.min(finite)) >= 0.0):
            return a * 100.0, "frac->pct"
    elif canon == "slope_rad":
        if unit_hint in ("pct", "percent") or (unit_hint is None and finite.size and float(np.max(finite)) > 85.0):
            return np.arctan(np.maximum(a, 0.0) / 100.0), "pct->rad"
        if unit_hint == "deg":
            return np.deg2rad(np.maximum(a, 0.0)), "deg->rad"
    elif canon == "wind_to_deg":
        if unit_hint == "from_deg":
            return np.mod(a + 180.0, 360.0), "from_deg->to_deg"
    elif canon == "fuel_load_kgm2":
        if unit_hint in ("t_ha", "t/ha"):
            return a * 0.1, "t/ha->kg/m2"
    elif canon in ("canopy_cover", "m_dead"):
        if unit_hint == "pct":
            return a * 0.01, "pct->frac"
    elif canon == "precip_mm":
        if unit_hint == "in":
            return a * 25.4, "in->mm"
    elif canon == "elevation_m":
        if unit_hint == "ft":
            return a * 0.3048, "ft->m"
    elif canon == "t_min":
        if unit_hint == "s":
            return a / 60.0, "s->min"
        if unit_hint == "h":
            return a * 60.0, "h->min"
    return a, None


def _compute_gap_methods(t_grid: np.ndarray, present_mask: np.ndarray, dt_min: float) -> tuple[list[str], np.ndarray]:
    """Classify each missing timestep by actual elapsed gap duration.

    For interior gaps bounded by observations on both sides, k missing steps span
    (k + 1) * dt_min between adjacent observations; edge gaps use k * dt_min.
    Rules: <=60 min linear, (60, 360] min diurnal, >360 min imputed_long.
    """
    n = t_grid.size
    methods = ["observed" if present_mask[i] else "missing" for i in range(n)]
    imputed_long = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not present_mask[i]:
            start = i
            while i < n and not present_mask[i]:
                i += 1
            count = i - start
            is_interior = start > 0 and i < n
            span_steps = count + 1 if is_interior else count
            gap_min = span_steps * float(dt_min)
            if gap_min <= 60.0 + 1e-6:
                label = "linear"
            elif gap_min <= 360.0 + 1e-6:
                label = "diurnal"
            else:
                label = "imputed_long"
                imputed_long[start:i] = True
            for j in range(start, i):
                methods[j] = label
        else:
            i += 1
    return methods, imputed_long


def _fill_series_with_rules(
    t_grid: np.ndarray,
    values: np.ndarray,
    gap_methods: list[str],
    circular: bool = False,
) -> tuple[np.ndarray, int]:
    """Fill NaNs in a regular time series using gap-duration rules."""
    obs_mask = np.isfinite(values)
    filled = values.copy()
    if not np.any(obs_mask):
        return np.zeros_like(filled, dtype=np.float64), int(values.size)
    if np.all(obs_mask):
        return filled, 0

    t_obs = t_grid[obs_mask]
    v_obs = values[obs_mask]
    if circular:
        lin_fill = circular_interp_deg(t_obs, v_obs, t_grid)
    else:
        lin_fill = np.interp(t_grid, t_obs, v_obs)

    # Build diurnal profile keyed by hour-of-day (0..23)
    hour_buckets: dict[int, list[float]] = defaultdict(list)
    for t_val, val in zip(t_obs, v_obs):
        hr = int(np.floor((t_val / 60.0) % 24.0))
        hour_buckets[hr].append(float(val))
    diurnal_map: dict[int, float] = {}
    for hr, bucket in hour_buckets.items():
        if circular:
            rad = np.deg2rad(np.asarray(bucket, dtype=np.float64))
            diurnal_map[hr] = float(np.mod(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))), 360.0))
        else:
            diurnal_map[hr] = float(np.median(bucket))

    n_filled = 0
    for i in range(filled.size):
        if np.isfinite(filled[i]):
            continue
        n_filled += 1
        method = gap_methods[i]
        hr = int(np.floor((t_grid[i] / 60.0) % 24.0))
        if method == "linear":
            filled[i] = lin_fill[i]
        elif method == "diurnal":
            filled[i] = diurnal_map.get(hr, lin_fill[i])
        else:
            # Long gap (>6h): deterministic diurnal or linear fill, already flagged imputed_long=True
            filled[i] = diurnal_map.get(hr, lin_fill[i])
    return filled, n_filled


def clean_weather_rows(
    rows: list[dict[str, Any]],
    dt_min: float,
    schema_path: str | Path | None = None,
    min_confidence: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Clean raw weather CSV rows into contract-conformant Weather arrays + cleaning log + gap flags."""
    if not rows:
        raise ValueError("Cannot clean empty weather rows")
    if dt_min <= 0.0:
        raise ValueError(f"dt_min must be positive, got {dt_min}")

    matcher = SchemaMatcher.from_yaml(schema_path)
    raw_cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    col_matches = matcher.match_columns(raw_cols, min_confidence=min_confidence)

    # 1. Exact duplicate drop
    seen_exact: set[tuple[str, ...]] = set()
    dedup_rows: list[dict[str, Any]] = []
    exact_dropped = 0
    for r in rows:
        sig = tuple(str(r.get(c, "")) for c in raw_cols)
        if sig in seen_exact:
            exact_dropped += 1
            continue
        seen_exact.add(sig)
        dedup_rows.append(r)

    # Parse mapped columns into numeric arrays
    raw_arrays: dict[str, np.ndarray] = {}
    unit_hints: dict[str, str | None] = {}
    for raw_c, mr in col_matches.items():
        vals = []
        for r in dedup_rows:
            raw_v = r.get(raw_c, "")
            val_s = "" if raw_v is None else str(raw_v).strip()
            if val_s == "":
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(val_s))
                except ValueError:
                    vals.append(np.nan)
        raw_arrays[mr.canonical] = np.asarray(vals, dtype=np.float64)
        unit_hints[mr.canonical] = mr.unit_hint

    # 2. Sentinels -> NaN
    sentinels_replaced = 0
    for key in list(raw_arrays.keys()):
        cleaned_arr, cnt = replace_sentinels_with_nan(raw_arrays[key])
        raw_arrays[key] = cleaned_arr
        sentinels_replaced += cnt

    # 3. Unit inference & conversion (wind 'from' -> 'to' happens ONCE here)
    unit_fixes: list[str] = []
    unit_ambiguities: list[str] = []
    wind_converted = False
    for key in list(raw_arrays.keys()):
        uh = unit_hints.get(key)
        converted, fix_desc = _convert_unit(key, raw_arrays[key], uh)
        raw_arrays[key] = converted
        if fix_desc:
            unit_fixes.append(f"{key}:{fix_desc}")
            if key == "wind_to_deg" and fix_desc == "from_deg->to_deg":
                wind_converted = True
        elif uh is None and key in ("temp_c", "slope_rad", "wind_to_deg", "rh_pct"):
            unit_ambiguities.append(f"{key}:assumed_canonical_no_unit_hint")

    if "t_min" not in raw_arrays:
        raise ValueError("Weather data missing canonical time column 't_min'")

    # 4. Keyed duplicate resolution (plausible range first, else median, logged)
    conflict_log: list[dict[str, Any]] = []
    t_vals = raw_arrays["t_min"]
    grouped: dict[float, list[int]] = defaultdict(list)
    for idx, tv in enumerate(t_vals):
        if np.isfinite(tv):
            grouped[round(float(tv), 6)].append(idx)

    sorted_times = sorted(grouped.keys())
    resolved_cols: dict[str, list[float]] = {k: [] for k in WEATHER_SPEC.keys()}
    for tk in sorted_times:
        idxs = grouped[tk]
        resolved_cols["t_min"].append(float(tk))
        for key in WEATHER_SPEC.keys():
            if key == "t_min":
                continue
            if key not in raw_arrays:
                resolved_cols[key].append(np.nan)
                continue
            cands = np.asarray([raw_arrays[key][i] for i in idxs], dtype=np.float64)
            cands = cands[np.isfinite(cands)]
            if cands.size == 0:
                resolved_cols[key].append(np.nan)
            elif cands.size == 1:
                resolved_cols[key].append(float(cands[0]))
            else:
                if key == "wind_to_deg":
                    # Circular comparison and circular median so [0, 359.9999] never yields 180 deg
                    rad = np.deg2rad(cands)
                    sin_c, cos_c = np.sin(rad), np.cos(rad)
                    diffs_deg = np.abs(np.rad2deg(np.arctan2(np.sin(rad - rad[0]), np.cos(rad - rad[0]))))
                    if not np.all(diffs_deg <= 1e-4):
                        chosen = float(np.mod(np.rad2deg(np.arctan2(np.mean(sin_c), np.mean(cos_c))), 360.0))
                        if chosen >= 360.0:
                            chosen = 0.0
                        conflict_log.append(
                            {"t_min": float(tk), "field": key, "candidates": cands.tolist(), "chosen": chosen, "strategy": "circular_mean"}
                        )
                        resolved_cols[key].append(chosen)
                    else:
                        resolved_cols[key].append(float(np.mod(cands[0], 360.0)))
                elif not np.allclose(cands, cands[0], atol=1e-6):
                    lo, hi = PLAUSIBLE_RANGES[key]
                    plausible = cands[(cands >= lo) & (cands <= hi)]
                    if plausible.size == 1:
                        chosen = float(plausible[0])
                        strategy = "plausible_range"
                    elif plausible.size > 1:
                        chosen = float(np.median(plausible))
                        strategy = "plausible_median"
                    else:
                        chosen = float(np.median(cands))
                        strategy = "median_fallback"
                    conflict_log.append(
                        {"t_min": float(tk), "field": key, "candidates": cands.tolist(), "chosen": chosen, "strategy": strategy}
                    )
                    resolved_cols[key].append(chosen)
                else:
                    resolved_cols[key].append(float(cands[0]))

    # 5. Physical clipping BEFORE gap-filling so outliers never poison interpolants
    clipped_counts: dict[str, int] = {}
    for key, (lo, hi) in PLAUSIBLE_RANGES.items():
        if key == "precip_mm":
            arr = np.asarray(resolved_cols[key], dtype=np.float64)
            bad = np.isfinite(arr) & (arr < 0.0)
            clipped_counts[key] = int(np.sum(bad))
            arr[bad] = 0.0
            resolved_cols[key] = arr.tolist()
            continue
        arr = np.asarray(resolved_cols[key], dtype=np.float64)
        if key == "wind_to_deg":
            bad_w = np.isfinite(arr) & ((arr < 0.0) | (arr >= 360.0))
            clipped_counts[key] = int(np.sum(bad_w))
            arr = np.where(np.isfinite(arr), np.mod(arr, 360.0), np.nan)
        else:
            bad = np.isfinite(arr) & ((arr < lo) | (arr > hi))
            clipped_counts[key] = int(np.sum(bad))
            arr = np.where(np.isfinite(arr), np.clip(arr, lo, hi), np.nan)
        resolved_cols[key] = arr.tolist()

    # 6. Align onto uniform dt_min grid
    t_arr = np.asarray(resolved_cols["t_min"], dtype=np.float64)
    if t_arr.size == 0:
        raise ValueError("Weather data contains zero valid finite 't_min' timestamps after sentinel cleaning")
    t_start = float(t_arr[0])
    t_end = float(t_arr[-1])
    span_steps = (t_end - t_start) / float(dt_min)
    if not np.isfinite(span_steps) or span_steps < 0.0 or span_steps > 1_000_000.0:
        raise ValueError(
            f"Unreasonable weather time span ({t_start}..{t_end} at dt_min={dt_min} -> {span_steps} steps); check for corrupt timestamps."
        )
    n_steps = int(round(span_steps)) + 1
    t_grid = t_start + np.arange(n_steps, dtype=np.float64) * float(dt_min)

    aligned: dict[str, np.ndarray] = {k: np.full(n_steps, np.nan, dtype=np.float64) for k in WEATHER_SPEC.keys()}
    aligned["t_min"] = t_grid
    present_row = np.zeros(n_steps, dtype=bool)
    off_grid_dropped: list[float] = []
    grid_collision_count = 0
    for row_i, tv in enumerate(t_arr):
        g_idx = int(round((tv - t_start) / float(dt_min)))
        if 0 <= g_idx < n_steps and abs((t_start + g_idx * dt_min) - tv) <= max(1e-3, dt_min * 0.1):
            if present_row[g_idx]:
                # Resolve bin collision rather than silently overwriting
                grid_collision_count += 1
                for key in WEATHER_SPEC.keys():
                    if key == "t_min":
                        continue
                    prev_v = aligned[key][g_idx]
                    new_v = resolved_cols[key][row_i]
                    if not np.isfinite(prev_v):
                        aligned[key][g_idx] = new_v
                    elif np.isfinite(new_v) and not np.isclose(prev_v, new_v, atol=1e-6):
                        if key == "wind_to_deg":
                            r1, r2 = np.deg2rad(prev_v), np.deg2rad(new_v)
                            chosen = float(np.mod(np.rad2deg(np.arctan2(np.sin(r1) + np.sin(r2), np.cos(r1) + np.cos(r2))), 360.0))
                            aligned[key][g_idx] = 0.0 if chosen >= 360.0 else chosen
                        else:
                            chosen = float(0.5 * (prev_v + new_v))
                            aligned[key][g_idx] = chosen
                        conflict_log.append(
                            {"t_min": float(t_grid[g_idx]), "field": key, "candidates": [float(prev_v), float(new_v)], "chosen": float(aligned[key][g_idx]), "strategy": "grid_slot_collision_merge"}
                        )
            else:
                present_row[g_idx] = True
                for key in WEATHER_SPEC.keys():
                    if key == "t_min":
                        continue
                    aligned[key][g_idx] = resolved_cols[key][row_i]
        else:
            off_grid_dropped.append(float(tv))

    # 7. Gap rules (<=1h linear, 1-6h diurnal, >6h imputed_long) + precip spread
    row_gap_methods, imputed_long = _compute_gap_methods(t_grid, present_row, float(dt_min))
    severity_rank = {"observed": 0, "linear": 1, "diurnal": 2, "imputed_long": 3}
    merged_gap_methods = list(row_gap_methods)
    per_field_gap_methods: dict[str, list[str]] = {}
    interpolated_cells = 0
    total_data_cells = 0
    for key in ("wind_speed_ms", "wind_to_deg", "temp_c", "rh_pct"):
        total_data_cells += n_steps
        per_field_methods, per_field_long = _compute_gap_methods(t_grid, np.isfinite(aligned[key]), float(dt_min))
        per_field_gap_methods[key] = per_field_methods
        for idx in range(n_steps):
            if severity_rank.get(per_field_methods[idx], 0) > severity_rank.get(merged_gap_methods[idx], 0):
                merged_gap_methods[idx] = per_field_methods[idx]
        # Merge per-field long-gap flag
        imputed_long |= per_field_long
        filled, n_imp = _fill_series_with_rules(
            t_grid,
            aligned[key],
            per_field_methods,
            circular=(key == "wind_to_deg"),
        )
        aligned[key] = filled
        interpolated_cells += n_imp

    # Precipitation is SPREAD across missing intervals, NEVER interpolated; flag long precip gaps separately
    _p_methods, precip_long_mask = _compute_gap_methods(t_grid, np.isfinite(aligned["precip_mm"]), float(dt_min))
    aligned["precip_mm"] = spread_precipitation(aligned["precip_mm"])

    # Final physical bounds enforcement and dtype cast
    out: dict[str, np.ndarray] = {
        "t_min": np.ascontiguousarray(aligned["t_min"], dtype=np.float64),
        "wind_speed_ms": np.ascontiguousarray(np.clip(aligned["wind_speed_ms"], 0.0, 50.0), dtype=np.float32),
        "wind_to_deg": np.ascontiguousarray(np.mod(aligned["wind_to_deg"], 360.0), dtype=np.float32),
        "temp_c": np.ascontiguousarray(aligned["temp_c"], dtype=np.float32),
        "rh_pct": np.ascontiguousarray(np.clip(aligned["rh_pct"], 0.0, 100.0), dtype=np.float32),
        "precip_mm": np.ascontiguousarray(np.maximum(aligned["precip_mm"], 0.0), dtype=np.float32),
    }
    # Guard floating wraparound 360.0
    out["wind_to_deg"] = np.where(out["wind_to_deg"] >= 360.0, 0.0, out["wind_to_deg"]).astype(np.float32)

    log = {
        "raw_row_count": len(rows),
        "clean_step_count": int(n_steps),
        "exact_duplicates_dropped": int(exact_dropped),
        "keyed_conflicts_resolved": len(conflict_log),
        "conflict_log": conflict_log,
        "sentinels_replaced": int(sentinels_replaced),
        "unit_fixes": unit_fixes,
        "unit_ambiguities": unit_ambiguities,
        "wind_convention_converted": wind_converted,
        "clipped_counts": clipped_counts,
        "interpolated_cells": int(interpolated_cells),
        "interpolated_fraction": float(interpolated_cells / max(total_data_cells, 1)),
        "long_gap_steps": int(np.sum(imputed_long)),
        "precip_long_gap_steps": int(np.sum(precip_long_mask)),
        "off_grid_rows_dropped": len(off_grid_dropped),
        "off_grid_timestamps": off_grid_dropped,
        "grid_slot_collisions": int(grid_collision_count),
        "schema_matches": {k: {"canonical": v.canonical, "confidence": v.confidence, "unit_hint": v.unit_hint} for k, v in col_matches.items()},
    }
    flags = {
        "gap_method": merged_gap_methods,
        "per_field_gap_method": per_field_gap_methods,
        "imputed_long": imputed_long,
        "precip_spread_long": precip_long_mask,
        "observed_row": present_row,
    }
    return out, log, flags


def _overlap_weights_1d(
    src_n: int,
    src_res: float,
    dst_n: int,
    dst_res: float,
    src_offset: float = 0.0,
    dst_offset: float = 0.0,
) -> np.ndarray:
    """Exact 1D overlap-length weight matrix W of shape (dst_n, src_n) mapping src -> dst."""
    w = np.zeros((dst_n, src_n), dtype=np.float64)
    src_edges0 = float(src_offset) + np.arange(src_n, dtype=np.float64) * src_res
    src_edges1 = src_edges0 + src_res
    for i in range(dst_n):
        d0 = float(dst_offset) + i * dst_res
        d1 = d0 + dst_res
        ov = np.maximum(0.0, np.minimum(d1, src_edges1) - np.maximum(d0, src_edges0))
        s = float(ov.sum())
        if s > 0.0:
            w[i, :] = ov / s
        else:
            nearest = int(np.clip(round((0.5 * (d0 + d1) - float(src_offset)) / src_res - 0.5), 0, src_n - 1))
            w[i, nearest] = 1.0
    return w


def regrid_area_weighted(
    src: np.ndarray,
    src_res_m: float,
    dst_shape: tuple[int, int],
    dst_res_m: float,
    src_origin_xy: tuple[float, float] = (0.0, 0.0),
    dst_origin_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Area-weighted continuous 2D regridding respecting grid origins (north-up top-left)."""
    a = np.asarray(src, dtype=np.float64)
    sr, sc = a.shape
    dr, dc = int(dst_shape[0]), int(dst_shape[1])
    if not np.isfinite(float(src_res_m)) or float(src_res_m) <= 0.0:
        raise ValueError(f"src_res_m must be finite and > 0, got {src_res_m}")
    if not np.isfinite(float(dst_res_m)) or float(dst_res_m) <= 0.0:
        raise ValueError(f"dst_res_m must be finite and > 0, got {dst_res_m}")
    if dr <= 0 or dc <= 0 or sr <= 0 or sc <= 0:
        raise ValueError(f"regrid shapes must be positive, got src={a.shape}, dst={dst_shape}")
    if (
        (sr, sc) == (dr, dc)
        and abs(float(src_res_m) - float(dst_res_m)) < 1e-6
        and abs(float(src_origin_xy[0]) - float(dst_origin_xy[0])) < 1e-6
        and abs(float(src_origin_xy[1]) - float(dst_origin_xy[1])) < 1e-6
    ):
        return a.copy()
    # Row 0 is north (origin_y = ymax), so row offset grows southward from origin_y
    wy = _overlap_weights_1d(sr, float(src_res_m), dr, float(dst_res_m), src_offset=-float(src_origin_xy[1]), dst_offset=-float(dst_origin_xy[1]))
    wx = _overlap_weights_1d(sc, float(src_res_m), dc, float(dst_res_m), src_offset=float(src_origin_xy[0]), dst_offset=float(dst_origin_xy[0]))
    valid = np.isfinite(a).astype(np.float64)
    vals = np.where(np.isfinite(a), a, 0.0)
    num = wy @ vals @ wx.T
    den = wy @ valid @ wx.T
    out = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
    return out


def regrid_land_cover_fractional(
    src_cls: np.ndarray,
    src_res_m: float,
    dst_shape: tuple[int, int],
    dst_res_m: float,
    src_origin_xy: tuple[float, float] = (0.0, 0.0),
    dst_origin_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Compute fractional coverage per land-cover class and return (dominant_id, fractions_dict)."""
    c = np.asarray(src_cls, dtype=np.int16)
    if c.size == 0:
        raise ValueError("Cannot regrid empty land-cover array")
    classes = sorted(int(v) for v in np.unique(c))
    fractions: dict[int, np.ndarray] = {}
    stack = []
    for cid in classes:
        ind = (c == cid).astype(np.float64)
        frac = regrid_area_weighted(
            ind, src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
        )
        frac = np.clip(np.nan_to_num(frac, nan=0.0), 0.0, 1.0)
        fractions[cid] = frac
        stack.append(frac)
    stacked = np.stack(stack, axis=0)
    # Re-normalize defensively so fractions sum to 1.0
    denom = np.maximum(stacked.sum(axis=0, keepdims=True), 1e-12)
    stacked = stacked / denom
    for idx, cid in enumerate(classes):
        fractions[cid] = np.ascontiguousarray(stacked[idx], dtype=np.float32)
    dom_idx = np.argmax(stacked, axis=0)
    cls_arr = np.asarray(classes, dtype=np.int16)
    dominant = np.ascontiguousarray(cls_arr[dom_idx], dtype=np.int16)
    return dominant, fractions


def regrid_aspect_circular(
    aspect_rad: np.ndarray,
    src_res_m: float,
    dst_shape: tuple[int, int],
    dst_res_m: float,
    src_origin_xy: tuple[float, float] = (0.0, 0.0),
    dst_origin_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate fine aspect_rad via circular statistics: returns (circular_mean_rad, resultant_length)."""
    ang = np.asarray(aspect_rad, dtype=np.float64)
    sin_avg = regrid_area_weighted(
        np.sin(ang), src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
    )
    cos_avg = regrid_area_weighted(
        np.cos(ang), src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
    )
    sin_avg = np.nan_to_num(sin_avg, nan=0.0)
    cos_avg = np.nan_to_num(cos_avg, nan=0.0)
    mean_rad = np.mod(np.arctan2(sin_avg, cos_avg), 2.0 * np.pi)
    res_len = np.clip(np.hypot(sin_avg, cos_avg), 0.0, 1.0)
    return np.ascontiguousarray(mean_rad, dtype=np.float32), np.ascontiguousarray(res_len, dtype=np.float32)


def clean_landscape(
    raw_layers: dict[str, np.ndarray],
    src_res_m: float,
    dst_shape: tuple[int, int],
    dst_res_m: float,
    fuel_table: dict[int, dict[str, Any]] | None = None,
    src_origin_xy: tuple[float, float] = (0.0, 0.0),
    dst_origin_xy: tuple[float, float] = (0.0, 0.0),
    unit_hints: dict[str, str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Clean, fill missing layers, regrid to target grid, and recompute Horn 3x3 slope/aspect."""
    ft = fuel_table if fuel_table is not None else load_fuel_table()
    hints = dict(unit_hints or {})
    sentinels_replaced = 0
    missing_filled: list[str] = []
    unit_fixes: list[str] = []

    work: dict[str, np.ndarray] = {}
    for k, arr in raw_layers.items():
        if k == "fuel_id":
            raw_fi = np.asarray(arr, dtype=np.float64)
            bad_fi = ~np.isfinite(raw_fi)
            for sv in SENTINEL_VALUES:
                bad_fi |= np.isclose(raw_fi, float(sv), rtol=0.0, atol=1e-3)
            bad_fi |= raw_fi < 0
            if np.any(bad_fi):
                sentinels_replaced += int(np.sum(bad_fi))
                raw_fi = np.where(bad_fi, 0.0, raw_fi)
            work[k] = raw_fi.astype(np.int16)
        elif k in ("road_mask", "water_mask", "valid_mask"):
            raw_m = np.asarray(arr, dtype=np.float64)
            bad_m = (~np.isfinite(raw_m)) | (~((raw_m == 0) | (raw_m == 1)))
            if np.any(bad_m):
                sentinels_replaced += int(np.sum(bad_m))
                default_bit = 1.0 if k == "valid_mask" else 0.0
                raw_m = np.where(bad_m, default_bit, raw_m)
            work[k] = raw_m.astype(np.uint8)
        else:
            cleaned, cnt = replace_sentinels_with_nan(arr)
            sentinels_replaced += cnt
            if k in hints:
                cleaned, fx = _convert_unit(k, cleaned, hints[k])
                if fx:
                    unit_fixes.append(f"{k}:{fx}")
            work[k] = cleaned

    # Check missing continuous terrain layers and fill defaults cleanly from fuel table [ASSUMPTION]
    if "elevation_m" not in work:
        raise ValueError("Cannot build Landscape without 'elevation_m'")
    elev_filled = fill_nan_nearest(work["elevation_m"], fallback=0.0)
    elev_dst = regrid_area_weighted(
        elev_filled, src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
    )
    elev_dst = fill_nan_nearest(elev_dst, fallback=0.0)

    # Regrid categorical fuel_id with fractional land-cover composition
    if "fuel_id" in work:
        fuel_dst, lc_fracs = regrid_land_cover_fractional(
            work["fuel_id"], src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
        )
    else:
        missing_filled.append("fuel_id")
        fuel_dst = np.full(dst_shape, 1, dtype=np.int16)
        lc_fracs = {1: np.ones(dst_shape, dtype=np.float32)}

    # Circular aspect statistics from input (if provided) before recomputing Horn on target DEM
    if "aspect_rad" in work:
        asp_in = fill_nan_nearest(work["aspect_rad"], fallback=0.0)
        asp_circ_mean, asp_r = regrid_aspect_circular(
            asp_in, src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
        )
    else:
        asp_circ_mean, asp_r = np.zeros(dst_shape, dtype=np.float32), np.ones(dst_shape, dtype=np.float32)

    # Recompute slope/aspect AFTER regridding with Horn 3x3 (clip slope to [0, 85 deg])
    slope_dst, aspect_dst = horn_slope_aspect(elev_dst, dst_res_m)
    if "slope_rad" in work:
        slope_raw = work["slope_rad"]
        slope_fin = slope_raw[np.isfinite(slope_raw)]
        if slope_fin.size > 0 and float(np.max(slope_fin)) > 85.0:
            unit_fixes.append("slope_rad:recomputed_horn_replaced_suspected_percent")
        else:
            unit_fixes.append("slope_rad:recomputed_horn_post_regrid")
    slope_dst = np.clip(slope_dst, 0.0, MAX_SLOPE_RAD).astype(np.float32)

    def _regrid_or_fuel_default(key: str, default_val: float) -> np.ndarray:
        if key in work:
            filled = fill_nan_nearest(work[key], fallback=default_val)
            rg = regrid_area_weighted(
                filled, src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
            )
            return fill_nan_nearest(rg, fallback=default_val)
        missing_filled.append(key)
        out_arr = np.full(dst_shape, default_val, dtype=np.float64)
        for fid, info in ft.items():
            if key in info:
                out_arr[fuel_dst == fid] = float(info[key])
        return out_arr

    fuel_load = np.maximum(_regrid_or_fuel_default("fuel_load_kgm2", 0.5), 0.0)
    canopy = np.clip(_regrid_or_fuel_default("canopy_cover", 0.2), 0.0, 1.0)
    m_dead = np.clip(_regrid_or_fuel_default("m_dead", 0.12), 0.0, 1.5)
    asset = np.maximum(_regrid_or_fuel_default("asset_value", 0.0), 0.0)
    trust = np.clip(_regrid_or_fuel_default("trust", 0.8), 0.0, 1.0)

    def _regrid_mask(key: str, default_bit: int) -> np.ndarray:
        if key in work:
            rg = regrid_area_weighted(
                work[key].astype(np.float64), src_res_m, dst_shape, dst_res_m, src_origin_xy=src_origin_xy, dst_origin_xy=dst_origin_xy
            )
            return (np.nan_to_num(rg, nan=float(default_bit)) >= 0.5).astype(np.uint8)
        missing_filled.append(key)
        return np.full(dst_shape, default_bit, dtype=np.uint8)

    road_mask = _regrid_mask("road_mask", 0)
    water_mask = _regrid_mask("water_mask", 0)
    # Bridges keep road distinct from water after independent mask regridding
    water_mask = np.where(road_mask == 1, 0, water_mask).astype(np.uint8)
    valid_mask = _regrid_mask("valid_mask", 1)

    cleaned: dict[str, np.ndarray] = {
        "elevation_m": np.ascontiguousarray(elev_dst, dtype=np.float32),
        "slope_rad": np.ascontiguousarray(slope_dst, dtype=np.float32),
        "aspect_rad": np.ascontiguousarray(aspect_dst, dtype=np.float32),
        "fuel_id": np.ascontiguousarray(fuel_dst, dtype=np.int16),
        "fuel_load_kgm2": np.ascontiguousarray(fuel_load, dtype=np.float32),
        "canopy_cover": np.ascontiguousarray(canopy, dtype=np.float32),
        "m_dead": np.ascontiguousarray(m_dead, dtype=np.float32),
        "road_mask": np.ascontiguousarray(road_mask, dtype=np.uint8),
        "water_mask": np.ascontiguousarray(water_mask, dtype=np.uint8),
        "valid_mask": np.ascontiguousarray(valid_mask, dtype=np.uint8),
        "asset_value": np.ascontiguousarray(asset, dtype=np.float32),
        "trust": np.ascontiguousarray(trust, dtype=np.float32),
    }
    assert set(cleaned.keys()) == set(LANDSCAPE_SPEC.keys())

    aspect_stats = {
        "circular_mean_rad": asp_circ_mean,
        "resultant_length": asp_r,
    }
    log = {
        "sentinels_replaced": int(sentinels_replaced),
        "missing_layers_filled": sorted(missing_filled),
        "unit_fixes": unit_fixes,
        "slope_clipped_max_deg": float(np.rad2deg(MAX_SLOPE_RAD)),
        "src_res_m": float(src_res_m),
        "dst_res_m": float(dst_res_m),
        "dst_shape": [int(dst_shape[0]), int(dst_shape[1])],
    }
    return cleaned, lc_fracs, aspect_stats, log
