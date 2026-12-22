from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.contracts.codegen import generate_all
from witness_platform.contracts.validators import (
    compute_run_hash,
    met_from_to_deg,
    validate_file,
    validate_landscape_npz,
    validate_observation,
    validate_trace_npz,
    validate_weather_npz,
)


def _make_landscape(rows: int, cols: int) -> dict[str, np.ndarray]:
    return {
        "elevation_m": np.zeros((rows, cols), dtype=np.float32),
        "slope_rad": np.zeros((rows, cols), dtype=np.float32),
        "aspect_rad": np.zeros((rows, cols), dtype=np.float32),
        "fuel_id": np.ones((rows, cols), dtype=np.int16),
        "fuel_load_kgm2": np.full((rows, cols), 1.5, dtype=np.float32),
        "canopy_cover": np.full((rows, cols), 0.4, dtype=np.float32),
        "m_dead": np.full((rows, cols), 0.12, dtype=np.float32),
        "road_mask": np.zeros((rows, cols), dtype=np.uint8),
        "water_mask": np.zeros((rows, cols), dtype=np.uint8),
        "valid_mask": np.ones((rows, cols), dtype=np.uint8),
        "asset_value": np.full((rows, cols), 10.0, dtype=np.float32),
        "trust": np.full((rows, cols), 0.9, dtype=np.float32),
    }


def _make_weather(t_steps: int, dt_min: float) -> dict[str, np.ndarray]:
    return {
        "t_min": np.arange(t_steps, dtype=np.float64) * dt_min,
        "wind_speed_ms": np.full((t_steps,), 5.0, dtype=np.float32),
        "wind_to_deg": np.full((t_steps,), met_from_to_deg(270.0), dtype=np.float32),
        "temp_c": np.full((t_steps,), 28.0, dtype=np.float32),
        "rh_pct": np.full((t_steps,), 30.0, dtype=np.float32),
        "precip_mm": np.zeros((t_steps,), dtype=np.float32),
    }


def test_met_wind_conversion() -> None:
    assert met_from_to_deg(0.0) == pytest.approx(180.0)
    assert met_from_to_deg(180.0) == pytest.approx(0.0)
    assert met_from_to_deg(270.0) == pytest.approx(90.0)
    assert met_from_to_deg(350.0) == pytest.approx(170.0)


def test_landscape_npz_roundtrip_and_negatives(tmp_path: Path) -> None:
    # Non-hardcoded grid size
    rows, cols = 11, 15
    arrays = _make_landscape(rows, cols)
    path = tmp_path / "Landscape.npz"
    np.savez(path, **arrays)
    assert validate_file(path) == []

    # Wrong dtype rejected
    bad_dtype = dict(arrays)
    bad_dtype["elevation_m"] = bad_dtype["elevation_m"].astype(np.float64)
    assert any("dtype" in e for e in validate_landscape_npz(bad_dtype))

    # Out-of-bounds trust rejected
    bad_trust = dict(arrays)
    bad_trust["trust"] = np.full((rows, cols), 1.5, dtype=np.float32)
    assert any("trust" in e for e in validate_landscape_npz(bad_trust))

    # Non-C-contiguous rejected
    bad_order = dict(arrays)
    bad_order["elevation_m"] = np.asfortranarray(bad_order["elevation_m"])
    assert any("C-contiguous" in e for e in validate_landscape_npz(bad_order))


def test_weather_npz_roundtrip_and_wind_bounds(tmp_path: Path) -> None:
    arrays = _make_weather(t_steps=7, dt_min=3.0)
    path = tmp_path / "Weather.npz"
    np.savez(path, **arrays)
    assert validate_file(path) == []

    bad = dict(arrays)
    bad["wind_to_deg"] = np.full((7,), 365.0, dtype=np.float32)
    assert any("wind_to_deg" in e for e in validate_weather_npz(bad))


def test_trace_npz_run_hash_validation(tmp_path: Path) -> None:
    t_steps, rows, cols, n_units = 4, 9, 13, 2
    state_t = np.zeros((t_steps, rows, cols), dtype=np.int8)
    state_t[1:, 2, 3] = 1
    arrival_min = np.full((rows, cols), np.inf, dtype=np.float32)
    arrival_min[2, 3] = 5.0
    units = np.zeros((t_steps, n_units, 5), dtype=np.float32)
    run_hash = compute_run_hash(state_t, arrival_min)
    meta = {"seed": 42, "config_hash": "a" * 64, "run_hash": run_hash}

    path = tmp_path / "Trace.npz"
    np.savez(
        path,
        state_t=state_t,
        arrival_min=arrival_min,
        units=units,
        meta_json=np.array(json.dumps(meta)),
    )
    assert validate_file(path) == []

    # Corrupted run_hash rejected
    bad_meta = dict(meta, run_hash="0" * 64)
    assert any("run_hash" in e for e in validate_trace_npz(
        {"state_t": state_t, "arrival_min": arrival_min, "units": units}, bad_meta
    ))

    # Invalid state enum rejected
    bad_state = state_t.copy()
    bad_state[0, 0, 0] = 9
    assert any("state_t" in e for e in validate_trace_npz(
        {"state_t": bad_state, "arrival_min": arrival_min, "units": units},
        {"seed": 42, "config_hash": "a" * 64, "run_hash": compute_run_hash(bad_state, arrival_min)},
    ))


def test_trace_meta_parsing_representations_and_malformed(tmp_path: Path) -> None:
    import zipfile

    from witness_platform.contracts.validators import _decode_trace_meta_entry

    t_steps, rows, cols, n_units = 2, 4, 5, 1
    state_t = np.zeros((t_steps, rows, cols), dtype=np.int8)
    arrival_min = np.full((rows, cols), np.inf, dtype=np.float32)
    units = np.zeros((t_steps, n_units, 5), dtype=np.float32)
    meta = {"seed": 7, "config_hash": "c" * 64, "run_hash": compute_run_hash(state_t, arrival_min)}
    meta_str = json.dumps(meta)
    meta_bytes = meta_str.encode("utf-8")

    # Direct decoder coverage for every supported representation
    assert _decode_trace_meta_entry(meta_bytes, "meta.json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(bytearray(meta_bytes), "meta.json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(meta_str, "meta.json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(np.str_(meta_str), "meta_json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(np.bytes_(meta_bytes), "meta_json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(np.array(meta_str), "meta_json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(np.array([meta_str]), "meta_json", tmp_path / "t.npz") == meta
    assert _decode_trace_meta_entry(
        np.frombuffer(meta_bytes, dtype=np.uint8), "meta_json", tmp_path / "t.npz"
    ) == meta

    # Malformed metadata raises clear ValueError
    with pytest.raises(ValueError, match="not valid UTF-8"):
        _decode_trace_meta_entry(b"\xff\xfe", "meta.json", tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="malformed JSON"):
        _decode_trace_meta_entry(b"{bad json", "meta.json", tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="JSON object"):
        _decode_trace_meta_entry(b"[1, 2, 3]", "meta.json", tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="unsupported array shape"):
        _decode_trace_meta_entry(np.array([meta_str, meta_str]), "meta_json", tmp_path / "bad.npz")

    # M2-style raw UTF-8 meta.json inside NPZ archive validates cleanly
    raw_trace = tmp_path / "Trace_raw_bytes.npz"
    base_trace = tmp_path / "Trace_base.npz"
    np.savez(base_trace, state_t=state_t, arrival_min=arrival_min, units=units)
    with zipfile.ZipFile(base_trace, "r") as zin, zipfile.ZipFile(raw_trace, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("meta.json", meta_bytes)
    assert validate_file(raw_trace) == []

    # 1-element NumPy string array & uint8 byte array also validate via validate_file
    arr1_trace = tmp_path / "Trace_arr1.npz"
    np.savez(arr1_trace, state_t=state_t, arrival_min=arrival_min, units=units, meta_json=np.array([meta_str]))
    assert validate_file(arr1_trace) == []

    u8_trace = tmp_path / "Trace_u8.npz"
    np.savez(
        u8_trace,
        state_t=state_t,
        arrival_min=arrival_min,
        units=units,
        meta_json=np.frombuffer(meta_bytes, dtype=np.uint8),
    )
    assert validate_file(u8_trace) == []

    # Malformed raw bytes meta.json returns error list instead of crashing
    bad_trace = tmp_path / "Trace_bad_meta.npz"
    with zipfile.ZipFile(base_trace, "r") as zin, zipfile.ZipFile(bad_trace, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("meta.json", b"{not valid json")
    errs = validate_file(bad_trace)
    assert any("malformed JSON" in e for e in errs)


def test_json_contracts_and_observation_mask(tmp_path: Path) -> None:
    obs_ok = {
        "sensor": "mock_sat",
        "t_min_acquired": 10.0,
        "latency_min": 2.0,
        "footprint_m": 250.0,
        "mask": [[1, 0], [1, 1]],
        "values": [[0.8, None], [0.1, 0.0]],
        "quality": [[0.9, 0.0], [0.7, 0.8]],
    }
    assert validate_observation(obs_ok) == []

    # Unobserved cell encoded as numeric 0.0 must be rejected (never no-fire)
    obs_bad_unobs = dict(obs_ok, values=[[0.8, 0.0], [0.1, 0.0]])
    assert any("mask=0" in e for e in validate_observation(obs_bad_unobs))

    # Observed cell with null or out-of-[0,1] value rejected
    obs_bad_obs = dict(obs_ok, values=[[None, None], [0.1, 0.0]])
    assert any("mask=1" in e for e in validate_observation(obs_bad_obs))

    obs_bad_mask = dict(obs_ok, mask=[[2, 0], [1, 1]])
    assert any("mask" in e for e in validate_observation(obs_bad_mask))

    # infer_kind must not misclassify weather_meta.json or obstacle_map.json
    from witness_platform.contracts.validators import infer_kind
    with pytest.raises(ValueError):
        infer_kind(Path("weather_meta.json"))
    with pytest.raises(ValueError):
        infer_kind(Path("obstacle_map.json"))
    assert infer_kind(Path("obs_001.json")) == "observation"

    # Landscape/Weather/ArrivalFields NaN/Inf/ordering edge cases
    from witness_platform.contracts.validators import validate_arrival_fields_npz
    bad_land = _make_landscape(6, 7)
    bad_land["elevation_m"][0, 0] = np.nan
    assert any("elevation_m" in e for e in validate_landscape_npz(bad_land))
    bad_w = _make_weather(4, 5.0)
    bad_w["wind_speed_ms"][0] = -1.0
    assert any("wind_speed_ms" in e for e in validate_weather_npz(bad_w))
    base_af = {
        "p20_min": np.full((4, 4), 10.0, dtype=np.float32),
        "p50_min": np.full((4, 4), 5.0, dtype=np.float32),
        "p80_min": np.full((4, 4), 20.0, dtype=np.float32),
        "burn_prob": np.full((4, 4), 0.5, dtype=np.float32),
    }
    assert any("p20_min <= p50_min <= p80_min" in e for e in validate_arrival_fields_npz(base_af))

    meta_bad = {
        "elevation_m": {
            "source": "mock",
            "native_res_m": 50,
            "timestamp": "2026-01-01T00:00:00Z",
            "quality": "ok",
            "tag": "invented",
        }
    }
    meta_path = tmp_path / "landscape_meta.json"
    meta_path.write_text(json.dumps(meta_bad), encoding="utf-8")
    assert validate_file(meta_path)


def test_arrow_metrics_validation(tmp_path: Path) -> None:
    table = pa.table(
        {
            "burned_ha": [12.5],
            "t_contain_min": pa.array([45.0], type=pa.float64()),
            "water_units": [3.0],
            "line_cells": [10],
            "travel_km": [1.8],
            "assets_lost": [0.5],
            "J": [15.2],
            "run_hash": ["a" * 64],
        }
    )
    path = tmp_path / "metrics.arrow"
    with pa_ipc.new_file(path, table.schema) as writer:
        writer.write_table(table)
    assert validate_file(path, kind="metrics_arrow") == []

    # Reject nulls and bad run_hash in arrow metrics
    bad_table = pa.table(
        {
            "burned_ha": pa.array([None], type=pa.float64()),
            "t_contain_min": pa.array([45.0], type=pa.float64()),
            "water_units": [3.0],
            "line_cells": [10],
            "travel_km": [1.8],
            "assets_lost": [0.5],
            "J": [15.2],
            "run_hash": ["bad"],
        }
    )
    bad_path = tmp_path / "bad_metrics.arrow"
    with pa_ipc.new_file(bad_path, bad_table.schema) as writer:
        writer.write_table(bad_table)
    bad_errs = validate_file(bad_path, kind="metrics_arrow")
    assert any("null" in e for e in bad_errs)
    assert any("run_hash" in e for e in bad_errs)


def test_codegen_and_cli_roundtrip(tmp_path: Path) -> None:
    generated = generate_all(tmp_path / "gen")
    assert set(generated.keys()) == {"python", "rust", "julia", "typescript"}
    for lang, out_path in generated.items():
        text = out_path.read_text(encoding="utf-8")
        assert len(text) > 200, f"{lang} output unexpectedly short"
        assert "Landscape" in text and "SimState" in text and "Metrics" in text and "Observation" in text

    # Also verify CLI works on a fixture
    metrics = {
        "burned_ha": 4.2,
        "t_contain_min": None,
        "water_units": 1.0,
        "line_cells": 6,
        "travel_km": 0.9,
        "assets_lost": 0.0,
        "J": 7.1,
        "run_hash": "b" * 64,
    }
    mpath = tmp_path / "Metrics.json"
    mpath.write_text(json.dumps(metrics), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(M4_ROOT / "tools" / "witness_validate.py"), str(mpath)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
