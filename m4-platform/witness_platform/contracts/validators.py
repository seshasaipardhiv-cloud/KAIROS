"""Strict offline validators for WITNESS Contract v0.1 objects (JSON, NPZ, Arrow/Parquet)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from jsonschema import Draft202012Validator
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from .spec import (
    ARRIVAL_OPTIONAL_FIELDS,
    ARRIVAL_REQUIRED_FIELDS,
    JSON_SCHEMAS,
    LANDSCAPE_FIELDS,
    METRICS_FIELDS,
    PROVENANCE_TAGS,
    SIM_STATE_ENUM,
    SIM_STATE_FIELDS,
    WEATHER_FIELDS,
)


def met_from_to_deg(from_deg: float) -> float:
    """Convert meteorological wind-FROM direction to CONTRACT wind_to_deg: (from + 180) mod 360."""
    return float((from_deg + 180.0) % 360.0)


def compute_run_hash(state_t: np.ndarray, arrival_min: np.ndarray) -> str:
    """sha256 of little-endian C-contiguous bytes of state_t then arrival_min."""
    s = np.ascontiguousarray(state_t, dtype="<i1")
    a = np.ascontiguousarray(arrival_min, dtype="<f4")
    h = hashlib.sha256()
    h.update(s.tobytes(order="C"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _schema_errors(kind: str, payload: Any) -> list[str]:
    validator = Draft202012Validator(JSON_SCHEMAS[kind])
    errs = []
    for err in sorted(validator.iter_errors(payload), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errs.append(f"{kind} schema error at {loc}: {err.message}")
    return errs


def _check_array(
    arrays: Mapping[str, np.ndarray],
    key: str,
    expected_dtype: str,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> list[str]:
    errs: list[str] = []
    if key not in arrays:
        return [f"missing key '{key}'"]
    arr = arrays[key]
    if not isinstance(arr, np.ndarray):
        return [f"'{key}' is not a numpy ndarray"]
    if str(arr.dtype) != expected_dtype:
        errs.append(f"'{key}' dtype mismatch: got {arr.dtype}, expected {expected_dtype}")
    if not arr.flags["C_CONTIGUOUS"]:
        errs.append(f"'{key}' must be C-contiguous")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        errs.append(f"'{key}' ndim mismatch: got {arr.ndim}, expected {expected_ndim}")
    if expected_shape is not None and tuple(arr.shape) != expected_shape:
        errs.append(f"'{key}' shape mismatch: got {arr.shape}, expected {expected_shape}")
    return errs


def validate_landscape_npz(
    arrays: Mapping[str, np.ndarray],
    expected_shape: tuple[int, int] | None = None,
) -> list[str]:
    errs: list[str] = []
    ref_shape = expected_shape
    for key, (dtype, _) in LANDSCAPE_FIELDS.items():
        if ref_shape is None and key in arrays and arrays[key].ndim == 2:
            ref_shape = (int(arrays[key].shape[0]), int(arrays[key].shape[1]))
        errs.extend(_check_array(arrays, key, dtype, expected_ndim=2, expected_shape=ref_shape))

    for bounded in ("canopy_cover", "trust"):
        if bounded in arrays:
            a = arrays[bounded]
            if a.size and (np.nanmin(a) < 0.0 or np.nanmax(a) > 1.0):
                errs.append(f"'{bounded}' values must lie in [0, 1]")
            if np.isnan(a).any():
                errs.append(f"'{bounded}' must not contain NaN")
    if "m_dead" in arrays and arrays["m_dead"].size and np.nanmin(arrays["m_dead"]) < 0.0:
        errs.append("'m_dead' must be >= 0")
    return errs


def validate_weather_npz(arrays: Mapping[str, np.ndarray]) -> list[str]:
    errs: list[str] = []
    t_len: tuple[int, ...] | None = None
    for key, (dtype, _) in WEATHER_FIELDS.items():
        if t_len is None and key in arrays and arrays[key].ndim == 1:
            t_len = (int(arrays[key].shape[0]),)
        errs.extend(_check_array(arrays, key, dtype, expected_ndim=1, expected_shape=t_len))
    if "t_min" in arrays and arrays["t_min"].size > 1:
        if not np.all(np.diff(arrays["t_min"]) > 0):
            errs.append("'t_min' must be strictly increasing")
    if "wind_to_deg" in arrays and arrays["wind_to_deg"].size:
        w = arrays["wind_to_deg"]
        if np.any(w < 0.0) or np.any(w >= 360.0) or not np.all(np.isfinite(w)):
            errs.append("'wind_to_deg' must be finite and in [0, 360)")
    if "rh_pct" in arrays and arrays["rh_pct"].size:
        r = arrays["rh_pct"]
        if np.any(r < 0.0) or np.any(r > 100.0):
            errs.append("'rh_pct' must be in [0, 100]")
    return errs


def validate_sim_state(
    arrays: Mapping[str, np.ndarray],
    expected_shape: tuple[int, int] | None = None,
) -> list[str]:
    errs: list[str] = []
    ref_shape = expected_shape
    for key, (dtype, _) in SIM_STATE_FIELDS.items():
        if ref_shape is None and key in arrays and arrays[key].ndim == 2:
            ref_shape = (int(arrays[key].shape[0]), int(arrays[key].shape[1]))
        errs.extend(_check_array(arrays, key, dtype, expected_ndim=2, expected_shape=ref_shape))
    if "state" in arrays and arrays["state"].size:
        bad = set(np.unique(arrays["state"]).tolist()) - set(SIM_STATE_ENUM.keys())
        if bad:
            errs.append(f"'state' contains invalid enum values: {sorted(bad)}")
    return errs


def validate_trace_npz(
    arrays: Mapping[str, np.ndarray],
    meta: Mapping[str, Any] | None = None,
) -> list[str]:
    errs: list[str] = []
    errs.extend(_check_array(arrays, "state_t", "int8", expected_ndim=3))
    state_t = arrays.get("state_t")
    t_steps = rows = cols = None
    if state_t is not None and state_t.ndim == 3:
        t_steps, rows, cols = (int(x) for x in state_t.shape)
        bad = set(np.unique(state_t).tolist()) - set(SIM_STATE_ENUM.keys())
        if bad:
            errs.append(f"'state_t' contains invalid enum values: {sorted(bad)}")

    arr_shape = (rows, cols) if rows is not None and cols is not None else None
    errs.extend(_check_array(arrays, "arrival_min", "float32", expected_ndim=2, expected_shape=arr_shape))
    errs.extend(_check_array(arrays, "units", "float32", expected_ndim=3))
    if "units" in arrays and arrays["units"].ndim == 3:
        u = arrays["units"]
        if t_steps is not None and u.shape[0] != t_steps:
            errs.append(f"'units' T dimension mismatch: got {u.shape[0]}, expected {t_steps}")
        if u.shape[2] != 5:
            errs.append(f"'units' last dimension must be 5 [r,c,state_id,water,cooldown], got {u.shape[2]}")

    if meta is not None:
        errs.extend(_schema_errors("trace_meta", dict(meta)))
        if (
            state_t is not None
            and "arrival_min" in arrays
            and state_t.ndim == 3
            and arrays["arrival_min"].ndim == 2
            and isinstance(meta.get("run_hash"), str)
        ):
            expected_hash = compute_run_hash(state_t, arrays["arrival_min"])
            if meta["run_hash"] != expected_hash:
                errs.append(f"run_hash mismatch: meta={meta['run_hash']} computed={expected_hash}")
    else:
        errs.append("missing trace meta.json (neither embedded meta_json/meta.json nor sidecar file found)")
    return errs


def validate_arrival_fields_npz(arrays: Mapping[str, np.ndarray]) -> list[str]:
    errs: list[str] = []
    ref_shape: tuple[int, ...] | None = None
    for key, (dtype, _) in ARRIVAL_REQUIRED_FIELDS.items():
        if ref_shape is None and key in arrays and arrays[key].ndim == 2:
            ref_shape = (int(arrays[key].shape[0]), int(arrays[key].shape[1]))
        errs.extend(_check_array(arrays, key, dtype, expected_ndim=2, expected_shape=ref_shape))
    for key, (dtype, _) in ARRIVAL_OPTIONAL_FIELDS.items():
        if key in arrays:
            errs.extend(_check_array(arrays, key, dtype, expected_ndim=2, expected_shape=ref_shape))
    if "burn_prob" in arrays and arrays["burn_prob"].size:
        bp = arrays["burn_prob"]
        if np.nanmin(bp) < 0.0 or np.nanmax(bp) > 1.0:
            errs.append("'burn_prob' values must lie in [0, 1]")
    return errs


def validate_observation(payload: Mapping[str, Any]) -> list[str]:
    errs = _schema_errors("observation", dict(payload))
    if errs:
        return errs
    m = np.asarray(payload["mask"])
    v = np.asarray(payload["values"])
    q = np.asarray(payload["quality"])
    if not (m.shape == v.shape == q.shape and m.ndim == 2):
        errs.append(f"mask/values/quality shapes must match and be 2D: {m.shape}, {v.shape}, {q.shape}")
    if not set(np.unique(m).tolist()).issubset({0, 1}):
        errs.append("'mask' must contain only 0 (unobserved) or 1 (observed)")
    return errs


def validate_arrow_metrics(path: Path) -> list[str]:
    errs: list[str] = []
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        table = pq.read_table(path)
    else:
        with pa_ipc.open_file(path) as reader:
            table = reader.read_all()
    cols = set(table.column_names)
    missing = set(METRICS_FIELDS.keys()) - cols
    if missing:
        errs.append(f"arrow metrics missing columns: {sorted(missing)}")
    return errs


def infer_kind(path: Path, payload: Any | None = None) -> str:
    name = path.name.lower()
    if name.endswith(".parquet") or name.endswith(".arrow") or name.endswith(".ipc") or name.endswith(".feather"):
        return "metrics_arrow"
    if "landscape_meta" in name:
        return "landscape_meta"
    if "landscape" in name and name.endswith(".npz"):
        return "landscape"
    if "weather" in name and name.endswith(".npz"):
        return "weather"
    if "trace" in name and name.endswith(".npz"):
        return "trace"
    if "arrival" in name and name.endswith(".npz"):
        return "arrival_fields"
    if "simstate" in name or "sim_state" in name:
        return "sim_state"
    if "scenario" in name:
        return "scenario"
    if "action" in name:
        return "actions"
    if "observation" in name or name.startswith("obs"):
        return "observation"
    if "metrics" in name:
        return "metrics"
    if "meta" in name and name.endswith(".json"):
        return "trace_meta"
    if isinstance(payload, list):
        return "actions"
    if isinstance(payload, dict):
        if "ignitions" in payload:
            return "scenario"
        if "burned_ha" in payload:
            return "metrics"
        if "sensor" in payload and "mask" in payload:
            return "observation"
        if "run_hash" in payload and "config_hash" in payload:
            return "trace_meta"
        if payload and all(isinstance(v, dict) and "tag" in v for v in payload.values()):
            return "landscape_meta"
    raise ValueError(f"Cannot infer contract kind for {path}")


def _decode_trace_meta_entry(entry: Any, key: str, path: Path) -> Mapping[str, Any]:
    if isinstance(entry, memoryview):
        raw: Any = entry.tobytes()
    elif isinstance(entry, np.ndarray):
        if entry.ndim == 0:
            raw = entry.item()
        elif entry.dtype == np.uint8 and entry.ndim == 1:
            raw = entry.tobytes()
        elif entry.size == 1:
            raw = entry.reshape(-1)[0].item()
        else:
            raise ValueError(
                f"trace metadata '{key}' in {path.name} has unsupported array shape {entry.shape} and dtype {entry.dtype}"
            )
    elif isinstance(entry, np.generic):
        raw = entry.item()
    else:
        raw = entry

    if isinstance(raw, (bytes, bytearray)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"trace metadata '{key}' in {path.name} is not valid UTF-8: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError(f"trace metadata '{key}' in {path.name} has unsupported type {type(raw).__name__}")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"trace metadata '{key}' in {path.name} is malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"trace metadata '{key}' in {path.name} must decode to a JSON object, got {type(parsed).__name__}"
        )
    return parsed


def _load_trace_meta(npz_data: np.lib.npyio.NpzFile, path: Path) -> Mapping[str, Any] | None:
    for key in ("meta_json", "meta.json"):
        if key in npz_data.files:
            return _decode_trace_meta_entry(npz_data[key], key, path)
    candidates = [
        path.with_suffix(".meta.json"),
        path.with_name(f"{path.stem}_meta.json"),
        path.with_name("meta.json"),
    ]
    for c in candidates:
        if c.is_file():
            try:
                parsed = json.loads(c.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"trace metadata sidecar '{c.name}' is malformed: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"trace metadata sidecar '{c.name}' must be a JSON object, got {type(parsed).__name__}"
                )
            return parsed
    return None


def validate_file(path: str | Path, kind: str | None = None) -> list[str]:
    p = Path(path)
    if not p.is_file():
        return [f"file not found: {p}"]
    suffix = p.suffix.lower()

    if suffix in (".arrow", ".ipc", ".feather", ".parquet"):
        resolved = kind or infer_kind(p)
        if resolved == "metrics_arrow":
            return validate_arrow_metrics(p)
        return [f"unsupported arrow kind: {resolved}"]

    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files if k not in ("meta_json", "meta.json")}
            resolved = kind or infer_kind(p)
            if resolved == "landscape":
                return validate_landscape_npz(arrays)
            if resolved == "weather":
                return validate_weather_npz(arrays)
            if resolved == "sim_state":
                return validate_sim_state(arrays)
            if resolved == "trace":
                try:
                    meta = _load_trace_meta(data, p)
                except ValueError as exc:
                    return [str(exc)]
                return validate_trace_npz(arrays, meta)
            if resolved == "arrival_fields":
                return validate_arrival_fields_npz(arrays)
            return [f"unsupported npz kind: {resolved}"]

    if suffix == ".json":
        payload = json.loads(p.read_text(encoding="utf-8"))
        resolved = kind or infer_kind(p, payload)
        if resolved == "observation":
            return validate_observation(payload)
        if resolved in JSON_SCHEMAS:
            return _schema_errors(resolved, payload)
        return [f"unsupported json kind: {resolved}"]

    return [f"unsupported file extension: {suffix}"]


def write_schemas(out_dir: str | Path) -> list[Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, schema in JSON_SCHEMAS.items():
        path = dest / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written
