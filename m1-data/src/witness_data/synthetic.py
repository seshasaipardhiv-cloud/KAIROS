"""Deterministic synthetic landscape, weather, scenario, and defect generator (S1)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .config import GridConfig, load_fuel_table
from .contract import (
    LANDSCAPE_SPEC,
    WEATHER_SPEC,
    assert_valid,
    save_npz_deterministic,
    validate_landscape,
    validate_meta,
    validate_scenario,
    validate_weather,
)
from .hashing import write_json_canonical
from .terrain import horn_slope_aspect

SYNTHETIC_TIMESTAMP = "2026-06-01T00:00:00Z"


def wind_from_to_deg(wind_from_deg: np.ndarray | float) -> np.ndarray | float:
    """Convert meteorological wind 'from' degrees to contract wind_to_deg (0=N clockwise)."""
    return np.mod(np.asarray(wind_from_deg, dtype=np.float64) + 180.0, 360.0)


def _generate_elevation(rng: np.random.Generator, rows: int, cols: int, cell_m: float) -> np.ndarray:
    """Create terrain with ridges, valleys, and multi-scale micro-relief."""
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, rows), np.linspace(0.0, 1.0, cols), indexing="ij")
    angle = rng.uniform(0.0, np.pi)
    rot_u = xx * np.cos(angle) + yy * np.sin(angle)
    rot_v = -xx * np.sin(angle) + yy * np.cos(angle)

    # [ASSUMPTION] Illustrative synthetic relief heights in meters (base ~400 m, ridges ~200-350 m)
    base = 400.0 + 180.0 * np.exp(-((rot_u - 0.35) ** 2) / 0.045)
    ridge2 = 140.0 * np.exp(-((rot_u - 0.72) ** 2) / 0.035) * (0.7 + 0.3 * np.sin(2.5 * np.pi * rot_v))
    valley = -75.0 * np.exp(-((rot_u - 0.54) ** 2) / 0.025)
    wave = 35.0 * np.sin(2.0 * np.pi * (xx * rng.uniform(1.0, 2.2) + rng.uniform())) * np.cos(
        2.0 * np.pi * (yy * rng.uniform(1.0, 2.0) + rng.uniform())
    )
    sigma = max(1.0, min(rows, cols) * 0.04)
    noise = gaussian_filter(rng.normal(0.0, 28.0, size=(rows, cols)), sigma=sigma)
    # Slight scaling with physical extent so slope angles remain realistic across cell_m values
    extent_scale = float(np.clip((rows * cols) ** 0.5 * cell_m / 3000.0, 0.35, 2.0))
    elev = 300.0 + (base - 300.0 + ridge2 + valley + wave + noise) * extent_scale
    return np.ascontiguousarray(elev, dtype=np.float32)


def _generate_road_and_water(
    rng: np.random.Generator, rows: int, cols: int
) -> tuple[np.ndarray, np.ndarray]:
    road = np.zeros((rows, cols), dtype=np.uint8)
    water = np.zeros((rows, cols), dtype=np.uint8)

    # Winding road roughly west-east
    r_base = rng.uniform(0.28, 0.72) * (rows - 1)
    r_amp = rng.uniform(0.05, 0.14) * rows
    r_phase = rng.uniform(0.0, 2.0 * np.pi)
    for c in range(cols):
        t = c / max(cols - 1, 1)
        rr = int(np.clip(round(r_base + r_amp * np.sin(2.0 * np.pi * t + r_phase)), 0, rows - 1))
        road[rr, c] = 1

    # Winding river roughly north-south
    c_base = rng.uniform(0.22, 0.78) * (cols - 1)
    c_amp = rng.uniform(0.06, 0.16) * cols
    c_phase = rng.uniform(0.0, 2.0 * np.pi)
    for r in range(rows):
        t = r / max(rows - 1, 1)
        cc = int(np.clip(round(c_base + c_amp * np.cos(1.8 * np.pi * t + c_phase)), 0, cols - 1))
        water[r, cc] = 1
        if cc + 1 < cols and rows >= 16 and cols >= 16 and (r % 3 == 0):
            water[r, cc + 1] = 1
    # Road bridges over water keep road distinct
    water = np.where(road == 1, 0, water).astype(np.uint8)
    return np.ascontiguousarray(road), np.ascontiguousarray(water)


def _generate_landscape_arrays(
    rng: np.random.Generator,
    rows: int,
    cols: int,
    cell_m: float,
    fuel_table: dict[int, dict[str, Any]],
) -> dict[str, np.ndarray]:
    elev = _generate_elevation(rng, rows, cols, cell_m)
    slope_rad, aspect_rad = horn_slope_aspect(elev, cell_m)
    road_mask, water_mask = _generate_road_and_water(rng, rows, cols)

    # Patchy fuel field via smoothed random noise + elevation hint
    patch_raw = gaussian_filter(rng.normal(0.0, 1.0, size=(rows, cols)), sigma=max(1.2, min(rows, cols) * 0.08))
    patch_norm = (patch_raw - patch_raw.mean()) / max(patch_raw.std(), 1e-6)
    elev_norm = (elev - elev.mean()) / max(elev.std(), 1e-6)
    score = 0.75 * patch_norm + 0.35 * elev_norm

    fuel_id = np.full((rows, cols), 2, dtype=np.int16)  # default shrub
    fuel_id[score < -0.55] = 1  # grass
    fuel_id[(score >= -0.55) & (score < 0.25)] = 2  # shrub
    fuel_id[(score >= 0.25) & (score < 0.95)] = 4  # litter
    fuel_id[score >= 0.95] = 3  # timber
    fuel_id[road_mask == 1] = 5  # road
    fuel_id[water_mask == 1] = 6  # water

    fuel_load = np.zeros((rows, cols), dtype=np.float32)
    canopy = np.zeros((rows, cols), dtype=np.float32)
    m_dead = np.zeros((rows, cols), dtype=np.float32)
    for fid, info in fuel_table.items():
        mask = fuel_id == fid
        if not np.any(mask):
            continue
        jitter = rng.uniform(0.85, 1.15, size=int(mask.sum()))
        fuel_load[mask] = np.clip(float(info["fuel_load_kgm2"]) * jitter, 0.0, 20.0)
        canopy[mask] = np.clip(float(info["canopy_cover"]) + rng.normal(0.0, 0.04, size=int(mask.sum())), 0.0, 1.0)
        m_dead[mask] = np.clip(float(info["m_dead"]) + rng.normal(0.0, 0.015, size=int(mask.sum())), 0.01, 1.5)

    # Asset values concentrate near the road corridor (synthetic WUI exposure)
    dist_road = distance_transform_edt(road_mask == 0) * float(cell_m)
    scale_m = max(float(cell_m) * 4.0, 100.0)
    asset_value = np.clip(
        10.0 * np.exp(-dist_road / scale_m) * rng.uniform(0.4, 1.2, size=(rows, cols)),
        0.0,
        100.0,
    ).astype(np.float32)
    asset_value[water_mask == 1] = 0.0
    asset_value[road_mask == 1] = 0.5

    valid_mask = np.ones((rows, cols), dtype=np.uint8)
    # Clean synthetic trust is high but slightly lower on very steep slopes [ASSUMPTION]
    trust = np.clip(0.96 - 0.18 * (slope_rad / (np.pi / 2.0)), 0.5, 1.0).astype(np.float32)

    return {
        "elevation_m": np.ascontiguousarray(elev, dtype=np.float32),
        "slope_rad": np.ascontiguousarray(slope_rad, dtype=np.float32),
        "aspect_rad": np.ascontiguousarray(aspect_rad, dtype=np.float32),
        "fuel_id": np.ascontiguousarray(fuel_id, dtype=np.int16),
        "fuel_load_kgm2": np.ascontiguousarray(fuel_load, dtype=np.float32),
        "canopy_cover": np.ascontiguousarray(canopy, dtype=np.float32),
        "m_dead": np.ascontiguousarray(m_dead, dtype=np.float32),
        "road_mask": np.ascontiguousarray(road_mask, dtype=np.uint8),
        "water_mask": np.ascontiguousarray(water_mask, dtype=np.uint8),
        "valid_mask": np.ascontiguousarray(valid_mask, dtype=np.uint8),
        "asset_value": np.ascontiguousarray(asset_value, dtype=np.float32),
        "trust": np.ascontiguousarray(trust, dtype=np.float32),
    }


def _generate_weather_arrays(
    rng: np.random.Generator,
    duration_steps: int,
    dt_min: float,
    base_temp_c: float = 24.0,
    diurnal_temp_amp_c: float = 8.5,
    base_rh_pct: float = 38.0,
    diurnal_rh_amp_pct: float = 18.0,
    base_wind_ms: float = 5.5,
    wind_shift_step: int | None = None,
    wind_from_deg_before: float = 225.0,
    wind_from_deg_after: float = 315.0,
) -> dict[str, np.ndarray]:
    t_min = np.arange(duration_steps, dtype=np.float64) * float(dt_min)
    hours = t_min / 60.0
    diurnal = np.sin(2.0 * np.pi * (hours - 8.0) / 24.0)

    temp_c = base_temp_c + diurnal_temp_amp_c * diurnal + rng.normal(0.0, 0.4, size=duration_steps)
    rh_pct = np.clip(base_rh_pct - diurnal_rh_amp_pct * diurnal + rng.normal(0.0, 1.2, size=duration_steps), 5.0, 98.0)

    if wind_shift_step is None:
        wind_shift_step = max(1, duration_steps // 2)
    step_idx = np.arange(duration_steps)
    blend = 1.0 / (1.0 + np.exp(-0.5 * (step_idx - wind_shift_step)))
    # Interpolate via (u, v) vector components to avoid wraparound jump across 0/360
    rad_a = np.deg2rad(wind_from_deg_before)
    rad_b = np.deg2rad(wind_from_deg_after)
    u = (1.0 - blend) * np.sin(rad_a) + blend * np.sin(rad_b)
    v = (1.0 - blend) * np.cos(rad_a) + blend * np.cos(rad_b)
    wind_from = np.mod(np.rad2deg(np.arctan2(u, v)) + rng.normal(0.0, 3.0, size=duration_steps), 360.0)
    wind_to = np.mod(wind_from_to_deg(wind_from), 360.0)

    wind_speed = np.clip(
        base_wind_ms + 2.0 * np.maximum(diurnal, 0.0) + 1.5 * blend + rng.normal(0.0, 0.3, size=duration_steps),
        0.2,
        40.0,
    )
    precip_mm = np.zeros(duration_steps, dtype=np.float32)
    if duration_steps >= 10:
        pulse_start = int(duration_steps * 0.75)
        pulse_end = min(duration_steps, pulse_start + max(2, duration_steps // 16))
        precip_mm[pulse_start:pulse_end] = rng.uniform(0.4, 2.5, size=pulse_end - pulse_start).astype(np.float32)

    return {
        "t_min": np.ascontiguousarray(t_min, dtype=np.float64),
        "wind_speed_ms": np.ascontiguousarray(wind_speed, dtype=np.float32),
        "wind_to_deg": np.ascontiguousarray(wind_to, dtype=np.float32),
        "temp_c": np.ascontiguousarray(temp_c, dtype=np.float32),
        "rh_pct": np.ascontiguousarray(rh_pct, dtype=np.float32),
        "precip_mm": np.ascontiguousarray(precip_mm, dtype=np.float32),
    }


def _build_meta(keys: list[str] | tuple[str, ...], source: str, native_res_m: float, quality: str = "synthetic_clean") -> dict[str, dict[str, Any]]:
    return {
        k: {
            "source": source,
            "native_res_m": float(native_res_m),
            "timestamp": SYNTHETIC_TIMESTAMP,
            "quality": quality,
            "tag": "simulated",
        }
        for k in keys
    }


def _inject_defects(
    rng: np.random.Generator,
    out_dir: Path,
    grid: GridConfig,
    land: dict[str, np.ndarray],
    wea: dict[str, np.ndarray],
    defects: dict[str, bool],
) -> Path:
    """Write defect-injected raw heterogeneous files alongside clean reference."""
    enabled = sorted([k for k, v in defects.items() if v])
    n = int(wea["t_min"].size)

    # Start from a copy of weather values in dict rows for CSV injection
    rows_out: list[dict[str, Any]] = []
    use_unit_errors = bool(defects.get("unit_errors", False))
    use_wind_from = bool(defects.get("wind_from", False))
    use_sentinels = bool(defects.get("sentinels", False))
    use_duplicates = bool(defects.get("duplicates", False))
    use_time_gaps = bool(defects.get("time_gaps", False))
    use_mixed_crs = bool(defects.get("mixed_crs_res", False))
    use_missing_layers = bool(defects.get("missing_layers", False))

    wind_col = "wind_from_deg" if use_wind_from else "wind_to_deg"
    spd_col = "wind_kmh" if use_unit_errors else "wind_speed_ms"
    temp_col = "temp_f" if use_unit_errors else "temp_c"
    rh_col = "rh_frac" if use_unit_errors else "rh_pct"

    # Decide gap indices covering <=1h, 1-6h, and >6h if time_gaps enabled and series long enough
    gap_indices: set[int] = set()
    gap_spans: list[dict[str, Any]] = []
    if use_time_gaps and n >= 12:
        # Short gap (<=1h): 1-2 steps
        s1_start = min(3, n - 2)
        s1_len = max(1, min(2, int(60.0 / grid.dt_min)))
        for idx in range(s1_start, min(s1_start + s1_len, n)):
            gap_indices.add(idx)
        gap_spans.append({"kind": "short_le_1h", "start": s1_start, "count": s1_len})
        # Medium gap (1-6h)
        if n >= 24:
            s2_start = n // 3
            s2_len = max(2, min(int(180.0 / grid.dt_min), max(2, n // 6)))
            for idx in range(s2_start, min(s2_start + s2_len, n)):
                gap_indices.add(idx)
            gap_spans.append({"kind": "medium_1_to_6h", "start": s2_start, "count": s2_len})
        # Long gap (>6h)
        if n >= 48:
            s3_start = (2 * n) // 3
            s3_len = max(3, min(int(420.0 / grid.dt_min), max(3, n // 4)))
            for idx in range(s3_start, min(s3_start + s3_len, n)):
                gap_indices.add(idx)
            gap_spans.append({"kind": "long_gt_6h", "start": s3_start, "count": s3_len})

    sentinel_cells = 0
    for i in range(n):
        if i in gap_indices:
            continue
        spd_val = float(wea["wind_speed_ms"][i])
        if use_unit_errors:
            spd_val = spd_val * 3.6  # km/h
        wdir_val = float(wea["wind_to_deg"][i])
        if use_wind_from:
            wdir_val = float(np.mod(wdir_val + 180.0, 360.0))  # meteorological 'from'
        temp_val = float(wea["temp_c"][i])
        if use_unit_errors:
            temp_val = temp_val * 9.0 / 5.0 + 32.0  # Fahrenheit
        rh_val = float(wea["rh_pct"][i])
        if use_unit_errors:
            rh_val = rh_val / 100.0  # 0-1 fraction

        row = {
            "t_min": round(float(wea["t_min"][i]), 4),
            spd_col: round(spd_val, 5),
            wind_col: round(wdir_val, 4),
            temp_col: round(temp_val, 4),
            rh_col: round(rh_val, 5),
            "precip_mm": round(float(wea["precip_mm"][i]), 4),
        }
        rows_out.append(row)

    if use_sentinels and len(rows_out) >= 4:
        for idx in (1, min(2, len(rows_out) - 1)):
            rows_out[idx][temp_col] = -9999.0
            sentinel_cells += 1
        rows_out[len(rows_out) // 2][rh_col] = -9999.0
        sentinel_cells += 1

    exact_dup_count = 0
    keyed_dup_count = 0
    if use_duplicates and len(rows_out) >= 6:
        # Exact duplicate of clean row 0 (never duplicates a sentinel-injected row)
        rows_out.insert(1, dict(rows_out[0]))
        exact_dup_count += 1
        # Keyed conflicting duplicate (same t_min, out-of-range vs plausible reading; avoid sentinel row index 5)
        base_idx = min(len(rows_out) - 1, 5 if len(rows_out) >= 12 else 3)
        if use_sentinels and rows_out[base_idx].get(rh_col) == -9999.0 and base_idx + 1 < len(rows_out):
            base_idx += 1
        conflict = dict(rows_out[base_idx])
        conflict[rh_col] = 999.0 if not use_unit_errors else 9.99  # implausible so cleaning keeps plausible row
        rows_out.insert(base_idx + 1, conflict)
        keyed_dup_count += 1

    # Write raw_weather.csv
    fieldnames = ["t_min", spd_col, wind_col, temp_col, rh_col, "precip_mm"]
    raw_csv_path = out_dir / "raw_weather.csv"
    with raw_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    # Also write raw raster defect artifacts
    raw_land: dict[str, np.ndarray] = {k: v.copy() for k, v in land.items()}
    missing_layers: list[str] = []
    if use_sentinels:
        raw_land["elevation_m"] = raw_land["elevation_m"].copy()
        raw_land["elevation_m"][0, 0] = -9999.0
        raw_land["elevation_m"][min(1, grid.rows - 1), min(2, grid.cols - 1)] = -9999.0
        sentinel_cells += 2
    if use_unit_errors:
        # Slope stored as percent (rise/run * 100) in a separate file
        slope_pct = (np.tan(land["slope_rad"].astype(np.float64)) * 100.0).astype(np.float32)
        np.save(out_dir / "raw_slope_pct.npy", slope_pct, allow_pickle=False)
        # Also write temperature in Kelvin JSON sidecar for multi-unit test coverage
        temp_k = (wea["temp_c"].astype(np.float64) + 273.15).tolist()
        write_json_canonical(out_dir / "raw_temp_kelvin.json", {"t_min": wea["t_min"].tolist(), "temp_k": temp_k})
    if use_missing_layers:
        missing_layers = ["m_dead", "canopy_cover"]
        for ml in missing_layers:
            raw_land.pop(ml, None)
    if use_mixed_crs:
        # Area-averaged 2x coarser DEM (cropped to even dims so coarse extent never overhangs)
        er = (grid.rows // 2) * 2
        ec = (grid.cols // 2) * 2
        if er >= 2 and ec >= 2:
            coarse = land["elevation_m"][:er, :ec].reshape(er // 2, 2, ec // 2, 2).mean(axis=(1, 3)).astype(np.float32)
        else:
            coarse = land["elevation_m"].copy()
        if use_sentinels and coarse.size > 0:
            coarse[0, 0] = -9999.0
        np.save(out_dir / "raw_elevation_coarse.npy", coarse, allow_pickle=False)
        write_json_canonical(
            out_dir / "raw_elevation_coarse.meta.json",
            {
                "layer": "elevation_m",
                "crs": "EPSG:32611",
                "res_m": float(grid.cell_m * 2.0),
                "origin_x": float(grid.origin_x),
                "origin_y": float(grid.origin_y),
                "shape": list(coarse.shape),
                "timestamp": SYNTHETIC_TIMESTAMP,
                "nodata": -9999.0 if use_sentinels else None,
                "tag": "simulated",
            },
        )
    save_npz_deterministic(out_dir / "raw_landscape_defects.npz", raw_land)

    defects_payload = {
        "enabled_defects": enabled,
        "sentinel_value": -9999.0 if use_sentinels else None,
        "sentinel_cells_injected": sentinel_cells,
        "exact_duplicates_injected": exact_dup_count,
        "keyed_duplicates_injected": keyed_dup_count,
        "unit_overrides": (
            {"wind_speed": "km/h", "temperature": "F (csv) / K (json)", "rh": "0-1 fraction", "slope": "percent"}
            if use_unit_errors
            else {}
        ),
        "wind_convention": "from" if use_wind_from else "to",
        "time_gaps": gap_spans,
        "mixed_crs_file": "raw_elevation_coarse.npy" if use_mixed_crs else None,
        "mixed_crs_value": "EPSG:32611" if use_mixed_crs else None,
        "mixed_res_m": float(grid.cell_m * 2.0) if use_mixed_crs else None,
        "missing_layers": missing_layers,
        "tag": "simulated",
    }
    return write_json_canonical(out_dir / "defects_injected.json", defects_payload)


def make_synthetic(
    seed: int,
    rows: int,
    cols: int,
    cell_m: float,
    dt_min: float = 15.0,
    duration_steps: int = 96,
    crs: str = "EPSG:32610",
    origin_x: float = 500000.0,
    origin_y: float = 4200000.0,
    scenario_id: str | None = None,
    out_dir: str | Path = ".",
    ignitions: list[dict[str, Any]] | None = None,
    units: list[dict[str, Any]] | None = None,
    weather_params: dict[str, Any] | None = None,
    defects: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Generate deterministic contract-conformant Landscape/Weather/Scenario files.

    Optionally injects defects into companion raw_* files for S2-S4 testing.
    """
    grid = GridConfig(
        rows=int(rows),
        cols=int(cols),
        cell_m=float(cell_m),
        dt_min=float(dt_min),
        crs=crs,
        origin_x=float(origin_x),
        origin_y=float(origin_y),
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if isinstance(seed, bool) or int(seed) < 0 or int(seed) >= (1 << 64):
        raise ValueError(f"seed must be a uint64 integer, got {seed!r}")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    fuel_table = load_fuel_table()

    land = _generate_landscape_arrays(rng, grid.rows, grid.cols, grid.cell_m, fuel_table)
    w_kw = dict(weather_params or {})
    wea = _generate_weather_arrays(rng, int(duration_steps), grid.dt_min, **w_kw)

    l_meta = _build_meta(list(LANDSCAPE_SPEC.keys()), source="witness_m1.make_synthetic", native_res_m=grid.cell_m)
    w_meta = _build_meta(list(WEATHER_SPEC.keys()), source="witness_m1.make_synthetic", native_res_m=grid.cell_m)

    if ignitions is None:
        # Pick deterministic burnable ignition cells near center
        burnable = np.argwhere((land["road_mask"] == 0) & (land["water_mask"] == 0))
        if burnable.size == 0:
            ignitions = [{"row": grid.rows // 2, "col": grid.cols // 2, "t_min": 0.0}]
        else:
            pick1 = burnable[len(burnable) // 2]
            ignitions = [{"row": int(pick1[0]), "col": int(pick1[1]), "t_min": 0.0}]
            if len(burnable) > 10 and duration_steps > 4:
                pick2 = burnable[len(burnable) // 3]
                ignitions.append({"row": int(pick2[0]), "col": int(pick2[1]), "t_min": float(grid.dt_min * 2)})

    else:
        seen_ig: set[tuple[int, int, float]] = set()
        for idx, ig in enumerate(ignitions):
            if isinstance(ig["row"], bool) or isinstance(ig["col"], bool):
                raise TypeError(f"Ignition[{idx}] row/col cannot be bool")
            ir, ic = int(ig["row"]), int(ig["col"])
            tm = float(ig["t_min"])
            if not (0 <= ir < grid.rows and 0 <= ic < grid.cols):
                raise ValueError(f"Ignition[{idx}] ({ir},{ic}) out of bounds for grid ({grid.rows},{grid.cols})")
            if not np.isfinite(tm) or tm < 0.0:
                raise ValueError(f"Ignition[{idx}] t_min must be finite >= 0, got {tm}")
            key = (ir, ic, tm)
            if key in seen_ig:
                raise ValueError(f"Duplicate ignition at {key}")
            seen_ig.add(key)

    if units is None:
        passable = np.argwhere(land["water_mask"] == 0)
        if passable.size > 0:
            u0 = passable[len(passable) - 1]
            u1 = passable[max(0, len(passable) - max(2, grid.cols))]
            units = [
                {"type": "crew", "count": 2, "start_rc": [int(u0[0]), int(u0[1])]},
                {"type": "engine", "count": 1, "start_rc": [int(u1[0]), int(u1[1])]},
            ]
        else:
            units = [
                {"type": "crew", "count": 2, "start_rc": [max(0, grid.rows - 2), min(2, grid.cols - 1)]},
                {"type": "engine", "count": 1, "start_rc": [max(0, grid.rows - 3), max(0, grid.cols - 3)]},
            ]

    scen_id = scenario_id or f"syn_s{int(seed)}_{grid.rows}x{grid.cols}"
    scenario = {
        "id": scen_id,
        "seed": int(seed),
        "config": {
            "grid": grid.to_dict(),
            "fire": {"model_placeholder": "see_m2_physics [ASSUMPTION]"},
            "spotting": {"enabled": False, "note": "placeholder [ASSUMPTION]"},
            "noise": {"rng": "splitmix64_counter", "note": "see CONTRACT_v0.1 §12"},
            "objective": {"note": "placeholder [ASSUMPTION]"},
        },
        "ignitions": ignitions,
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": units,
    }

    assert_valid(validate_landscape(land, expected_shape=grid.shape), "Landscape.npz")
    assert_valid(validate_meta(l_meta, list(LANDSCAPE_SPEC.keys())), "landscape_meta.json")
    assert_valid(validate_weather(wea, expected_dt_min=grid.dt_min), "Weather.npz")
    assert_valid(validate_meta(w_meta, list(WEATHER_SPEC.keys())), "weather_meta.json")
    assert_valid(validate_scenario(scenario), "Scenario.json")

    land_path = save_npz_deterministic(out / "Landscape.npz", land)
    l_meta_path = write_json_canonical(out / "landscape_meta.json", l_meta)
    wea_path = save_npz_deterministic(out / "Weather.npz", wea)
    w_meta_path = write_json_canonical(out / "weather_meta.json", w_meta)
    scen_path = write_json_canonical(out / "Scenario.json", scenario)

    result: dict[str, Any] = {
        "landscape_path": land_path,
        "landscape_meta_path": l_meta_path,
        "weather_path": wea_path,
        "weather_meta_path": w_meta_path,
        "scenario_path": scen_path,
    }

    if defects and any(defects.values()):
        result["defects_manifest"] = _inject_defects(rng, out, grid, land, wea, defects)

    return result
