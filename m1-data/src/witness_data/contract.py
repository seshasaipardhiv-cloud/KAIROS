"""Contract v0.1 schemas and strict validators for m1-data outputs.

Directly mirrors contracts/CONTRACT_v0.1.md (FROZEN v0.1).
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import VALID_TAGS

LANDSCAPE_SPEC: dict[str, str] = {
    "elevation_m": "float32",
    "slope_rad": "float32",
    "aspect_rad": "float32",
    "fuel_id": "int16",
    "fuel_load_kgm2": "float32",
    "canopy_cover": "float32",
    "m_dead": "float32",
    "road_mask": "uint8",
    "water_mask": "uint8",
    "valid_mask": "uint8",
    "asset_value": "float32",
    "trust": "float32",
}

WEATHER_SPEC: dict[str, str] = {
    "t_min": "float64",
    "wind_speed_ms": "float32",
    "wind_to_deg": "float32",
    "temp_c": "float32",
    "rh_pct": "float32",
    "precip_mm": "float32",
}

ARRIVAL_FIELDS_REQUIRED: dict[str, str] = {
    "p20_min": "float32",
    "p50_min": "float32",
    "p80_min": "float32",
    "burn_prob": "float32",
}

META_REQUIRED_KEYS = ("source", "native_res_m", "timestamp", "quality", "tag")
SCENARIO_CONFIG_SECTIONS = ("grid", "fire", "spotting", "noise", "objective")


class ContractViolationError(ValueError):
    """Raised when an artifact violates CONTRACT_v0.1.md."""


@dataclass
class Observation:
    sensor: str
    t_min_acquired: float
    latency_min: float
    footprint_m: float
    mask: np.ndarray       # uint8 (rows_c, cols_c), 1=observed
    values: np.ndarray     # float32 (rows_c, cols_c), NaN where mask==0
    quality: np.ndarray    # float32 (rows_c, cols_c) in [0, 1]
    tag: str = "simulated"

    def to_dict(self) -> dict[str, Any]:
        validate_observation(self)
        return {
            "sensor": str(self.sensor),
            "t_min_acquired": float(self.t_min_acquired),
            "latency_min": float(self.latency_min),
            "footprint_m": float(self.footprint_m),
            "shape": [int(self.mask.shape[0]), int(self.mask.shape[1])],
            "dtypes": {"mask": "u8", "values": "f32", "quality": "f32"},
            "tag": str(self.tag),
            "mask": self.mask.astype(np.uint8).tolist(),
            "values": [
                [None if np.isnan(v) else float(v) for v in row]
                for row in self.values.astype(np.float32)
            ],
            "quality": self.quality.astype(np.float32).tolist(),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), sort_keys=True, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return out


def save_npz_deterministic(path: str | Path, arrays: dict[str, np.ndarray]) -> Path:
    """Write an uncompressed .npz with fixed zip timestamps for byte-identical determinism."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fixed_dt = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.ascontiguousarray(arrays[key])
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=fixed_dt)
            info.compress_type = zipfile.ZIP_STORED
            import io

            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            zf.writestr(info, buf.getvalue())
    return out


def load_npz_dict(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: np.ascontiguousarray(data[k]) for k in data.files}


def _check_finite_range(
    name: str,
    arr: np.ndarray,
    low: float | None = None,
    high: float | None = None,
    allow_nan: bool = False,
    allow_inf: bool = False,
) -> list[str]:
    errs: list[str] = []
    if not allow_nan and np.isnan(arr).any():
        errs.append(f"{name}: contains NaN values ({int(np.isnan(arr).sum())})")
    if not allow_inf and np.isinf(arr).any():
        errs.append(f"{name}: contains Inf values ({int(np.isinf(arr).sum())})")
    finite = arr[np.isfinite(arr)]
    if finite.size > 0:
        if low is not None and float(finite.min()) < low:
            errs.append(f"{name}: min {float(finite.min())} < {low}")
        if high is not None and float(finite.max()) > high:
            errs.append(f"{name}: max {float(finite.max())} > {high}")
    return errs


def validate_landscape(
    arrays: dict[str, np.ndarray],
    expected_shape: tuple[int, int] | None = None,
    allow_nan: bool = False,
) -> list[str]:
    errs: list[str] = []
    missing = sorted(set(LANDSCAPE_SPEC) - set(arrays))
    if missing:
        errs.append(f"Landscape missing required keys: {missing}")
    extra = sorted(set(arrays) - set(LANDSCAPE_SPEC))
    if extra:
        errs.append(f"Landscape has unexpected extra keys: {extra}")

    ref_shape = expected_shape
    for key, expected_dtype in LANDSCAPE_SPEC.items():
        if key not in arrays:
            continue
        arr = arrays[key]
        if arr.ndim != 2:
            errs.append(f"Landscape.{key}: expected 2D array, got {arr.ndim}D")
            continue
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            errs.append(f"Landscape.{key}: shape {arr.shape} != expected {ref_shape}")
        if str(arr.dtype) != expected_dtype:
            errs.append(f"Landscape.{key}: dtype {arr.dtype} != expected {expected_dtype}")
        if not arr.flags["C_CONTIGUOUS"]:
            errs.append(f"Landscape.{key}: array is not C-contiguous")
        if key in ("road_mask", "water_mask", "valid_mask"):
            if not np.all((arr == 0) | (arr == 1)):
                errs.append(f"Landscape.{key}: mask values must be binary {{0, 1}}")
        elif key == "fuel_id":
            if np.any(arr < 0):
                errs.append(f"Landscape.fuel_id: negative fuel class IDs found ({int(arr.min())})")
        if np.issubdtype(arr.dtype, np.floating):
            if key == "canopy_cover":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, 1.0, allow_nan=allow_nan))
            elif key == "trust":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, 1.0, allow_nan=allow_nan))
            elif key == "slope_rad":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, np.pi / 2.0, allow_nan=allow_nan))
            elif key == "aspect_rad":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, 2.0 * np.pi, allow_nan=allow_nan))
            elif key == "fuel_load_kgm2":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, None, allow_nan=allow_nan))
            elif key == "m_dead":
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, 0.0, 5.0, allow_nan=allow_nan))
            else:
                errs.extend(_check_finite_range(f"Landscape.{key}", arr, None, None, allow_nan=allow_nan))
    return errs


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_meta(meta: dict[str, Any], required_layers: list[str] | tuple[str, ...]) -> list[str]:
    errs: list[str] = []
    for layer in required_layers:
        if layer not in meta:
            errs.append(f"meta missing layer '{layer}'")
            continue
        entry = meta[layer]
        if not isinstance(entry, dict):
            errs.append(f"meta['{layer}'] must be a dict")
            continue
        for req_k in META_REQUIRED_KEYS:
            if req_k not in entry:
                errs.append(f"meta['{layer}'] missing '{req_k}'")
        for sk in ("source", "timestamp", "quality"):
            if sk in entry and (not isinstance(entry[sk], str) or not entry[sk].strip()):
                errs.append(f"meta['{layer}'].{sk} must be a non-empty string")
        if "tag" in entry and entry["tag"] not in VALID_TAGS:
            errs.append(f"meta['{layer}'].tag '{entry['tag']}' not in {VALID_TAGS}")
        if "native_res_m" in entry:
            nr = entry["native_res_m"]
            if not _is_strict_num(nr) or not np.isfinite(float(nr)) or float(nr) <= 0.0:
                errs.append(f"meta['{layer}'].native_res_m must be finite positive number, got {nr!r}")
    return errs


def validate_weather(
    arrays: dict[str, np.ndarray],
    expected_dt_min: float | None = None,
    allow_nan: bool = False,
) -> list[str]:
    errs: list[str] = []
    missing = sorted(set(WEATHER_SPEC) - set(arrays))
    if missing:
        errs.append(f"Weather missing required keys: {missing}")
    extra = sorted(set(arrays) - set(WEATHER_SPEC))
    if extra:
        errs.append(f"Weather has unexpected extra keys: {extra}")

    length: int | None = None
    for key, expected_dtype in WEATHER_SPEC.items():
        if key not in arrays:
            continue
        arr = arrays[key]
        if arr.ndim != 1:
            errs.append(f"Weather.{key}: expected 1D array, got {arr.ndim}D")
            continue
        if length is None:
            length = arr.shape[0]
        elif arr.shape[0] != length:
            errs.append(f"Weather.{key}: length {arr.shape[0]} != expected {length}")
        if str(arr.dtype) != expected_dtype:
            errs.append(f"Weather.{key}: dtype {arr.dtype} != expected {expected_dtype}")
        if not arr.flags["C_CONTIGUOUS"]:
            errs.append(f"Weather.{key}: array is not C-contiguous")
        if key == "wind_speed_ms":
            errs.extend(_check_finite_range(f"Weather.{key}", arr, 0.0, 50.0, allow_nan=allow_nan))
        elif key == "wind_to_deg":
            errs.extend(_check_finite_range(f"Weather.{key}", arr, 0.0, 360.0, allow_nan=allow_nan))
            finite_wd = arr[np.isfinite(arr)]
            if finite_wd.size > 0 and float(finite_wd.max()) >= 360.0:
                errs.append(f"Weather.{key}: max {float(finite_wd.max())} must be strictly < 360.0")
        elif key == "rh_pct":
            errs.extend(_check_finite_range(f"Weather.{key}", arr, 0.0, 100.0, allow_nan=allow_nan))
        elif key == "precip_mm":
            errs.extend(_check_finite_range(f"Weather.{key}", arr, 0.0, None, allow_nan=allow_nan))
        else:
            errs.extend(_check_finite_range(f"Weather.{key}", arr, None, None, allow_nan=allow_nan))

    if "t_min" in arrays:
        if arrays["t_min"].size == 0:
            errs.append("Weather.t_min must be non-empty")
        elif arrays["t_min"].size >= 2 and expected_dt_min is not None:
            diffs = np.diff(arrays["t_min"])
            if not np.allclose(diffs, expected_dt_min, rtol=0.0, atol=1e-4):
                errs.append(f"Weather.t_min step mismatch: expected {expected_dt_min}, got diffs min={diffs.min()} max={diffs.max()}")
    return errs


def validate_scenario(scenario: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("id", "seed", "config", "ignitions", "landscape_path", "weather_path", "units"):
        if key not in scenario:
            errs.append(f"Scenario missing '{key}'")
    for sk in ("id", "landscape_path", "weather_path"):
        if sk in scenario and (not isinstance(scenario[sk], str) or not scenario[sk].strip()):
            errs.append(f"Scenario.{sk} must be non-empty string")
    seed = scenario.get("seed")
    if not _is_strict_int(seed) or seed < 0 or seed >= (1 << 64):
        errs.append(f"Scenario.seed must be uint64 integer, got {seed!r}")
    rows, cols = 0, 0
    cfg = scenario.get("config")
    if not isinstance(cfg, dict):
        errs.append("Scenario.config must be a dict")
    else:
        for sec in SCENARIO_CONFIG_SECTIONS:
            if sec not in cfg or not isinstance(cfg[sec], dict):
                errs.append(f"Scenario.config.{sec} must be a dict")
        g = cfg.get("grid")
        if isinstance(g, dict):
            rr, cc = g.get("rows"), g.get("cols")
            cm, dt = g.get("cell_m"), g.get("dt_min")
            rows = rr if _is_strict_int(rr) else 0
            cols = cc if _is_strict_int(cc) else 0
            if rows <= 0 or cols <= 0:
                errs.append(f"Scenario.config.grid rows/cols must be positive ints, got ({rr!r}, {cc!r})")
            if not _is_strict_num(cm) or not np.isfinite(float(cm)) or float(cm) <= 0.0:
                errs.append(f"Scenario.config.grid.cell_m must be finite > 0, got {cm!r}")
            if not _is_strict_num(dt) or not np.isfinite(float(dt)) or float(dt) <= 0.0:
                errs.append(f"Scenario.config.grid.dt_min must be finite > 0, got {dt!r}")
            for ok in ("origin_x", "origin_y"):
                if ok in g and (not _is_strict_num(g[ok]) or not np.isfinite(float(g[ok]))):
                    errs.append(f"Scenario.config.grid.{ok} must be finite number, got {g[ok]!r}")
            if "crs" in g and (not isinstance(g["crs"], str) or not g["crs"].strip()):
                errs.append(f"Scenario.config.grid.crs must be non-empty string, got {g['crs']!r}")
    ignitions = scenario.get("ignitions")
    if not isinstance(ignitions, list) or not ignitions:
        errs.append("Scenario.ignitions must be a non-empty list")
    else:
        for idx, ig in enumerate(ignitions):
            if not isinstance(ig, dict) or not {"row", "col", "t_min"}.issubset(ig):
                errs.append(f"Scenario.ignitions[{idx}] missing row/col/t_min")
                continue
            r, c, tm = ig["row"], ig["col"], ig["t_min"]
            if not _is_strict_int(r) or not _is_strict_int(c):
                errs.append(f"Scenario.ignitions[{idx}] row/col must be ints")
            elif rows > 0 and cols > 0 and not (0 <= r < rows and 0 <= c < cols):
                errs.append(f"Scenario.ignitions[{idx}] ({r},{c}) out of bounds ({rows},{cols})")
            if not _is_strict_num(tm) or not np.isfinite(float(tm)) or float(tm) < 0.0:
                errs.append(f"Scenario.ignitions[{idx}] t_min must be finite >= 0")
    units = scenario.get("units")
    if not isinstance(units, list) or not units:
        errs.append("Scenario.units must be a non-empty list")
    else:
        for idx, u in enumerate(units):
            if not isinstance(u, dict) or not {"type", "count", "start_rc"}.issubset(u):
                errs.append(f"Scenario.units[{idx}] missing type/count/start_rc")
                continue
            if not isinstance(u["type"], str) or not u["type"].strip():
                errs.append(f"Scenario.units[{idx}].type must be non-empty string")
            if not _is_strict_int(u["count"]) or u["count"] <= 0:
                errs.append(f"Scenario.units[{idx}].count must be positive int")
            src = u["start_rc"]
            if not isinstance(src, (list, tuple)) or len(src) != 2 or not _is_strict_int(src[0]) or not _is_strict_int(src[1]):
                errs.append(f"Scenario.units[{idx}].start_rc must be [row, col] ints")
            elif rows > 0 and cols > 0 and not (0 <= src[0] < rows and 0 <= src[1] < cols):
                errs.append(f"Scenario.units[{idx}].start_rc out of bounds ({rows},{cols})")
    return errs


def validate_observation(obs: Observation) -> list[str]:
    errs: list[str] = []
    if not isinstance(obs.sensor, str) or not obs.sensor:
        errs.append("Observation.sensor must be a non-empty string")
    if not np.isfinite(obs.t_min_acquired):
        errs.append(f"Observation.t_min_acquired must be finite, got {obs.t_min_acquired}")
    if not np.isfinite(obs.latency_min) or float(obs.latency_min) < 0.0:
        errs.append(f"Observation.latency_min must be finite and >= 0, got {obs.latency_min}")
    if not np.isfinite(obs.footprint_m) or float(obs.footprint_m) <= 0.0:
        errs.append(f"Observation.footprint_m must be finite and > 0, got {obs.footprint_m}")
    if obs.mask.ndim != 2:
        errs.append("Observation.mask must be 2D")
    if obs.mask.shape != obs.values.shape or obs.mask.shape != obs.quality.shape:
        errs.append("Observation mask/values/quality shapes must match")
    if str(obs.mask.dtype) != "uint8":
        errs.append(f"Observation.mask dtype must be uint8, got {obs.mask.dtype}")
    elif not np.all((obs.mask == 0) | (obs.mask == 1)):
        errs.append("Observation.mask values must be binary {0, 1}")
    if str(obs.values.dtype) != "float32":
        errs.append(f"Observation.values dtype must be float32, got {obs.values.dtype}")
    if str(obs.quality.dtype) != "float32":
        errs.append(f"Observation.quality dtype must be float32, got {obs.quality.dtype}")
    else:
        errs.extend(_check_finite_range("Observation.quality", obs.quality, 0.0, 1.0, allow_nan=False))
    if obs.mask.shape == obs.values.shape:
        unobserved = obs.mask == 0
        observed = obs.mask == 1
        if np.any(unobserved):
            # Rule: an unobserved or cloud-masked cell is NEVER a no-fire label (must be NaN, not 0).
            if not np.all(np.isnan(obs.values[unobserved])):
                errs.append("Observation.values must be NaN wherever mask == 0 (never emit no-fire for unobserved)")
        if np.any(observed):
            ov = obs.values[observed]
            if not np.all(np.isfinite(ov)):
                errs.append("Observation.values must be finite wherever mask == 1")
            elif float(ov.min()) < 0.0 or float(ov.max()) > 1.0:
                errs.append("Observation.values must be in [0, 1] wherever mask == 1")
    if obs.tag not in VALID_TAGS:
        errs.append(f"Observation.tag '{obs.tag}' not in {VALID_TAGS}")
    if errs:
        raise ContractViolationError("; ".join(errs))
    return errs


def validate_arrival_fields(
    arrays: dict[str, np.ndarray],
    expected_shape: tuple[int, int] | None = None,
) -> list[str]:
    errs: list[str] = []
    missing = sorted(set(ARRIVAL_FIELDS_REQUIRED) - set(arrays))
    if missing:
        errs.append(f"ArrivalFields missing required keys: {missing}")
    allowed = set(ARRIVAL_FIELDS_REQUIRED) | {"path_betweenness"}
    extra = sorted(set(arrays) - allowed)
    if extra:
        errs.append(f"ArrivalFields has unexpected keys: {extra}")
    ref_shape = expected_shape
    for key in allowed:
        if key not in arrays:
            continue
        arr = arrays[key]
        if arr.ndim != 2:
            errs.append(f"ArrivalFields.{key}: expected 2D array")
            continue
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            errs.append(f"ArrivalFields.{key}: shape {arr.shape} != {ref_shape}")
        if str(arr.dtype) != "float32":
            errs.append(f"ArrivalFields.{key}: dtype {arr.dtype} != float32")
        if not arr.flags["C_CONTIGUOUS"]:
            errs.append(f"ArrivalFields.{key}: array is not C-contiguous")
        if key == "burn_prob":
            errs.extend(_check_finite_range("ArrivalFields.burn_prob", arr, 0.0, 1.0, allow_nan=False))
        elif key in ("p20_min", "p50_min", "p80_min"):
            if np.any(np.isnan(arr)) or np.any(np.isneginf(arr)) or np.any(arr < -1e-6):
                errs.append(f"ArrivalFields.{key}: must have no NaN/-inf/negative values")
    if all(k in arrays for k in ("p20_min", "p50_min", "p80_min")):
        p20, p50, p80 = arrays["p20_min"], arrays["p50_min"], arrays["p80_min"]
        if p20.shape == p50.shape == p80.shape:
            if np.any(p20 > p50 + 1e-5) or np.any(p50 > p80 + 1e-5):
                errs.append("ArrivalFields quantiles must satisfy p20_min <= p50_min <= p80_min")
    return errs


def assert_valid(errors: list[str], context: str = "artifact") -> None:
    if errors:
        raise ContractViolationError(f"{context} failed CONTRACT_v0.1 validation: " + "; ".join(errors))
