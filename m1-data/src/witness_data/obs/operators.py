"""Sensor observation operators: geostationary, VIIRS-like, and perimeter products (S7).

Strict contract rule (CONTRACT_v0.1.md §9):
An unobserved or cloud-masked cell (mask == 0) is NEVER a no-fire label (values == NaN).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .. import VALID_TAGS
from ..config import DEFAULT_CONFIG_DIR, load_yaml
from ..contract import Observation, validate_observation
from ..hashing import uniform01


def load_sensor_configs(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_DIR / "sensors.yaml"
    raw = load_yaml(cfg_path)
    return {str(k): dict(v) for k, v in raw.get("sensors", {}).items()}


def _box_muller(seed: int, cell_id: int, step: int) -> float:
    u1 = max(uniform01(seed, cell_id, step, stream_id=101), 1e-12)
    u2 = uniform01(seed, cell_id, step, stream_id=102)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def aggregate_footprint(
    fine_active_mask: np.ndarray,
    cell_m: float,
    footprint_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Area-conserving block aggregation of fine boolean/float active mask onto coarse sensor grid.

    Returns (coarse_fraction_f32, block_cell_counts_i32).
    """
    fine = np.asarray(fine_active_mask, dtype=np.float64)
    if fine.ndim != 2:
        raise ValueError(f"Expected 2D fine_active_mask, got {fine.ndim}D")
    if not np.all(np.isfinite(fine)):
        raise ValueError("fine_active_mask must contain finite values (no NaN/Inf)")
    if fine.size > 0 and (float(fine.min()) < 0.0 or float(fine.max()) > 1.0):
        raise ValueError(f"fine_active_mask values must be in [0, 1], got [{float(fine.min())}, {float(fine.max())}]")
    if not np.isfinite(float(cell_m)) or float(cell_m) <= 0.0 or not np.isfinite(float(footprint_m)) or float(footprint_m) <= 0.0:
        raise ValueError("cell_m and footprint_m must be finite and positive")
    rows_f, cols_f = fine.shape
    factor = max(1, int(round(float(footprint_m) / float(cell_m))))
    rows_c = int(math.ceil(rows_f / factor))
    cols_c = int(math.ceil(cols_f / factor))

    coarse = np.zeros((rows_c, cols_c), dtype=np.float64)
    counts = np.zeros((rows_c, cols_c), dtype=np.int32)
    for rc in range(rows_c):
        r0 = rc * factor
        r1 = min(r0 + factor, rows_f)
        for cc in range(cols_c):
            c0 = cc * factor
            c1 = min(c0 + factor, cols_f)
            block = fine[r0:r1, c0:c1]
            counts[rc, cc] = int(block.size)
            coarse[rc, cc] = float(np.mean(block)) if block.size > 0 else 0.0
    return np.ascontiguousarray(coarse, dtype=np.float32), np.ascontiguousarray(counts, dtype=np.int32)


def observe(
    fine_active_mask: np.ndarray,
    t_min: float,
    sensor_cfg: dict[str, Any],
    cell_m: float | None = None,
    seed: int = 0,
    external_cloud_mask: np.ndarray | None = None,
) -> Observation:
    """Apply sensor observation operator to a fine active-fire mask -> Observation.

    Parameters
    ----------
    fine_active_mask : np.ndarray
        2D boolean (or [0,1] float) array of shape (rows, cols).
    t_min : float
        Simulation/event time in minutes.
    sensor_cfg : dict
        Sensor parameters (name, footprint_m, cadence_min, latency_min, cloud_fraction,
        noise_std, detection_threshold, min_quality, tag).
    cell_m : float
        Fine grid cell size in meters (always supplied from grid config).
    seed : int
        Deterministic seed for counter-based cloud/quality/noise sampling.
    external_cloud_mask : np.ndarray | None
        Optional coarse boolean array where True means clouded/unobserved.
    """
    sensor_name = str(sensor_cfg.get("name", "unknown_sensor"))
    footprint_m = float(sensor_cfg["footprint_m"])
    cadence_min = float(sensor_cfg.get("cadence_min", 0.0))
    latency_min = float(sensor_cfg.get("latency_min", 0.0))
    cloud_fraction = float(sensor_cfg.get("cloud_fraction", 0.0))
    noise_std = float(sensor_cfg.get("noise_std", 0.0))
    det_thresh = float(sensor_cfg.get("detection_threshold", 0.0))
    min_quality = float(sensor_cfg.get("min_quality", 0.0))
    tag = str(sensor_cfg.get("tag", "simulated"))

    if not np.isfinite(float(t_min)):
        raise ValueError(f"t_min must be finite, got {t_min}")
    if tag not in VALID_TAGS:
        raise ValueError(f"Invalid tag '{tag}'; must be one of {VALID_TAGS}")
    for nm, val in (
        ("footprint_m", footprint_m),
        ("cadence_min", cadence_min),
        ("latency_min", latency_min),
        ("cloud_fraction", cloud_fraction),
        ("noise_std", noise_std),
        ("detection_threshold", det_thresh),
        ("min_quality", min_quality),
    ):
        if not np.isfinite(val):
            raise ValueError(f"{nm} must be finite, got {val}")
    if footprint_m <= 0.0:
        raise ValueError(f"footprint_m must be positive, got {footprint_m}")
    if cadence_min < 0.0:
        raise ValueError(f"cadence_min must be >= 0, got {cadence_min}")
    if latency_min < 0.0:
        raise ValueError(f"latency_min must be >= 0, got {latency_min}")
    if not (0.0 <= cloud_fraction <= 1.0):
        raise ValueError(f"cloud_fraction must be in [0, 1], got {cloud_fraction}")
    if noise_std < 0.0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")
    if not (0.0 <= det_thresh <= 1.0):
        raise ValueError(f"detection_threshold must be in [0, 1], got {det_thresh}")
    if not (0.0 <= min_quality <= 1.0):
        raise ValueError(f"min_quality must be in [0, 1], got {min_quality}")

    if cadence_min > 0.0:
        t_acquired = math.floor(float(t_min) / cadence_min) * cadence_min
        step_id = int(round(t_acquired / cadence_min))
    else:
        t_acquired = float(t_min)
        step_id = int(round(float(t_min)))

    # Caller cell_m takes priority; fall back to sensor_cfg only when caller omitted cell_m
    eff_cell_m = float(cell_m if cell_m is not None else sensor_cfg.get("cell_m", 1.0))
    if not np.isfinite(eff_cell_m) or eff_cell_m <= 0.0:
        raise ValueError(f"cell_m must be finite and positive, got {eff_cell_m}")
    coarse, _counts = aggregate_footprint(fine_active_mask, cell_m=eff_cell_m, footprint_m=footprint_m)
    rows_c, cols_c = coarse.shape

    mask = np.ones((rows_c, cols_c), dtype=np.uint8)
    quality = np.ones((rows_c, cols_c), dtype=np.float32)
    values = coarse.astype(np.float32).copy()

    if external_cloud_mask is not None:
        ext_cm = np.asarray(external_cloud_mask)
        if ext_cm.shape != (rows_c, cols_c):
            raise ValueError(
                f"external_cloud_mask shape {ext_cm.shape} != expected coarse observation shape {(rows_c, cols_c)}"
            )
    else:
        ext_cm = None

    for rc in range(rows_c):
        for cc in range(cols_c):
            cell_id = rc * cols_c + cc
            # [ASSUMPTION] Quality degrades deterministically with cloud_fraction and noise_std rather than pure noise
            q_rand = uniform01(seed, cell_id, step_id, stream_id=103)
            if cloud_fraction > 0.0 or noise_std > 0.0:
                base_q = max(0.35, 1.0 - 0.35 * cloud_fraction - min(0.30, 1.5 * noise_std))
                q_val = min(1.0, max(0.0, base_q + 0.15 * (q_rand - 0.5)))
            else:
                q_val = 1.0

            is_cloud = False
            if ext_cm is not None:
                is_cloud = bool(ext_cm[rc, cc])
            elif cloud_fraction > 0.0:
                is_cloud = uniform01(seed, cell_id, step_id, stream_id=104) < cloud_fraction

            if is_cloud:
                mask[rc, cc] = 0
                quality[rc, cc] = 0.0
                values[rc, cc] = np.nan
                continue

            if q_val < min_quality:
                mask[rc, cc] = 0
                quality[rc, cc] = np.float32(q_val)
                values[rc, cc] = np.nan
                continue

            quality[rc, cc] = np.float32(np.clip(q_val, 0.0, 1.0))
            val = float(values[rc, cc])
            if noise_std > 0.0:
                val = val + noise_std * _box_muller(seed, cell_id, step_id)
            val = float(np.clip(val, 0.0, 1.0))
            if det_thresh > 0.0 and val < det_thresh:
                val = 0.0
            values[rc, cc] = np.float32(val)

    obs = Observation(
        sensor=sensor_name,
        t_min_acquired=float(t_acquired),
        latency_min=float(latency_min),
        footprint_m=float(footprint_m),
        mask=np.ascontiguousarray(mask, dtype=np.uint8),
        values=np.ascontiguousarray(values, dtype=np.float32),
        quality=np.ascontiguousarray(quality, dtype=np.float32),
        tag=tag,
    )
    validate_observation(obs)
    return obs
