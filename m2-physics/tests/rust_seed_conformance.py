#!/usr/bin/env python3
"""Compare the Rust engine CLI with the Python reference over seeded cases."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from engine import run_files
from npz import NpyArray, read_npz, write_npz


def assert_traces_match(rust_trace: Path, python_trace: Path, case_name: str) -> None:
    rust_arrays = read_npz(rust_trace)
    python_arrays = read_npz(python_trace)
    if rust_arrays.keys() != python_arrays.keys():
        raise AssertionError(f"{case_name}: Rust/Python trace keys differ")
    for name in sorted(rust_arrays):
        rust_array = rust_arrays[name]
        python_array = python_arrays[name]
        if (
            rust_array.dtype,
            rust_array.shape,
            rust_array.data,
        ) != (python_array.dtype, python_array.shape, python_array.data):
            raise AssertionError(f"{case_name}: Rust/Python {name} arrays differ")
    with zipfile.ZipFile(rust_trace) as rust_zip, zipfile.ZipFile(
        python_trace
    ) as python_zip:
        rust_meta = json.loads(rust_zip.read("meta.json"))
        python_meta = json.loads(python_zip.read("meta.json"))
    for key in ("seed", "config_hash", "run_hash"):
        if rust_meta[key] != python_meta[key]:
            raise AssertionError(f"{case_name}: Rust/Python {key} differs")


def compress_npz(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(source) as input_archive, zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED
    ) as output_archive:
        for member in input_archive.namelist():
            output_archive.writestr(
                member,
                input_archive.read(member),
                compress_type=zipfile.ZIP_DEFLATED,
            )


def build_inputs(directory: Path, seed: int, rng: random.Random) -> Path:
    rows = cols = 15
    ticks = 5
    dt = 10.0
    size = rows * cols
    landscape = {
        "fuel_id": NpyArray.from_values("<i2", (rows, cols), [1] * size),
        "fuel_load_kgm2": NpyArray.from_values("<f4", (rows, cols), [0.4] * size),
        "slope_rad": NpyArray.from_values("<f4", (rows, cols), [0.0] * size),
        "aspect_rad": NpyArray.from_values("<f4", (rows, cols), [0.0] * size),
        "m_dead": NpyArray.from_values("<f4", (rows, cols), [0.05] * size),
        "valid_mask": NpyArray.from_values("|u1", (rows, cols), [1] * size),
        "water_mask": NpyArray.from_values("|u1", (rows, cols), [0] * size),
    }
    wind_speed = [rng.uniform(0.1, 5.0) for _ in range(ticks)]
    wind_to = [rng.uniform(0.0, 360.0) for _ in range(ticks)]
    weather = {
        "t_min": NpyArray.from_values("<f8", (ticks,), [tick * dt for tick in range(ticks)]),
        "wind_speed_ms": NpyArray.from_values("<f4", (ticks,), wind_speed),
        "wind_to_deg": NpyArray.from_values("<f4", (ticks,), wind_to),
    }
    write_npz(directory / "Landscape.npz", landscape)
    write_npz(directory / "Weather.npz", weather)
    scenario = {
        "id": f"seed-{seed}",
        "seed": seed,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": 10.0, "dt_min": dt},
            "fire": {"ellipse_lbr": 2.0, "burn_duration_min": 60.0},
            "spotting": {
                "enabled": True,
                "probability_per_cell_tick": 0.3,
                "max_distance_m": 30.0,
            },
            "noise": {},
            "objective": {},
        },
        "ignitions": [{"row": rows // 2, "col": cols // 2, "t_min": 0.0}],
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": [],
    }
    path = directory / "Scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    output_root = ROOT / "rust" / "engine" / "target" / "seed-conformance"
    output_root.mkdir(parents=True, exist_ok=True)
    fixture_scenarios = sorted((ROOT / "fixtures").glob("*/Scenario.json"))
    if not fixture_scenarios:
        raise AssertionError("No tracked fixture scenarios found")
    for index, scenario in enumerate(fixture_scenarios):
        case_dir = output_root / f"fixture-{index:02}"
        case_dir.mkdir(parents=True, exist_ok=True)
        rust_trace = case_dir / "rust.npz"
        python_trace = case_dir / "python.npz"
        subprocess.run(
            [
                str(args.engine.resolve()),
                "run",
                "--scenario",
                str(scenario),
                "--out",
                str(rust_trace),
            ],
            check=True,
        )
        run_files(scenario, python_trace)
        assert_traces_match(rust_trace, python_trace, scenario.parent.name)
    print(f"Rust/Python traces matched for {len(fixture_scenarios)} tracked fixtures.")
    seed_rng = random.Random(0x4D325F53454544)
    seeds = [seed_rng.getrandbits(64) for _ in range(100)]
    for index, seed in enumerate(seeds):
        case_dir = output_root / f"case-{index:03}"
        case_dir.mkdir(parents=True, exist_ok=True)
        scenario = build_inputs(case_dir, seed, random.Random(seed))
        rust_trace = case_dir / "rust.npz"
        python_trace = case_dir / "python.npz"
        subprocess.run(
            [
                str(args.engine.resolve()),
                "run",
                "--scenario",
                str(scenario),
                "--out",
                str(rust_trace),
            ],
            check=True,
        )
        run_files(scenario, python_trace)
        assert_traces_match(rust_trace, python_trace, f"seed {seed}")
        if index == 0:
            compressed_scenario_data = json.loads(scenario.read_text(encoding="utf-8"))
            for name in ("Landscape", "Weather"):
                compressed_name = f"{name}Compressed.npz"
                compress_npz(case_dir / f"{name}.npz", case_dir / compressed_name)
                compressed_scenario_data[f"{name.lower()}_path"] = compressed_name
            compressed_scenario = case_dir / "ScenarioCompressed.json"
            compressed_scenario.write_text(json.dumps(compressed_scenario_data), encoding="utf-8")
            compressed_rust = case_dir / "rust-compressed.npz"
            compressed_python = case_dir / "python-compressed.npz"
            subprocess.run(
                [
                    str(args.engine.resolve()),
                    "run",
                    "--scenario",
                    str(compressed_scenario),
                    "--out",
                    str(compressed_rust),
                ],
                check=True,
            )
            run_files(compressed_scenario, compressed_python)
            assert_traces_match(compressed_rust, compressed_python, "DEFLATE NPZ input")
    print("Rust/Python traces matched exactly for 100 random uint64 seeds.")
    print("Rust CLI also read DEFLATE-compressed NPZ inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
