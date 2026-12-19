"""Generate three small, deterministic contract fixtures and their traces."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from engine import run_files
from npz import NpyArray, write_npz


def _landscape(
    rows: int,
    cols: int,
    slope: list[float],
    aspect: list[float],
    water: list[int],
    fuel_ids: list[int],
) -> dict[str, NpyArray]:
    size = rows * cols
    return {
        "elevation_m": NpyArray.from_values("<f4", (rows, cols), [100.0] * size),
        "slope_rad": NpyArray.from_values("<f4", (rows, cols), slope),
        "aspect_rad": NpyArray.from_values("<f4", (rows, cols), aspect),
        "fuel_id": NpyArray.from_values("<i2", (rows, cols), fuel_ids),
        "fuel_load_kgm2": NpyArray.from_values("<f4", (rows, cols), [0.4] * size),
        "canopy_cover": NpyArray.from_values("<f4", (rows, cols), [0.1] * size),
        "m_dead": NpyArray.from_values("<f4", (rows, cols), [0.05] * size),
        "road_mask": NpyArray.from_values("|u1", (rows, cols), [0] * size),
        "water_mask": NpyArray.from_values("|u1", (rows, cols), water),
        "valid_mask": NpyArray.from_values("|u1", (rows, cols), [1] * size),
        "asset_value": NpyArray.from_values("<f4", (rows, cols), [0.0] * size),
        "trust": NpyArray.from_values("<f4", (rows, cols), [1.0] * size),
    }


def _weather(
    speeds: list[float], bearings: list[float]
) -> dict[str, NpyArray]:
    ticks = len(speeds)
    return {
        "t_min": NpyArray.from_values("<f8", (ticks,), [10.0 * i for i in range(ticks)]),
        "wind_speed_ms": NpyArray.from_values("<f4", (ticks,), speeds),
        "wind_to_deg": NpyArray.from_values("<f4", (ticks,), bearings),
        "temp_c": NpyArray.from_values("<f4", (ticks,), [22.0] * ticks),
        "rh_pct": NpyArray.from_values("<f4", (ticks,), [35.0] * ticks),
        "precip_mm": NpyArray.from_values("<f4", (ticks,), [0.0] * ticks),
    }


def _write_scenario(
    name: str,
    rows: int,
    cols: int,
    speeds: list[float],
    bearings: list[float],
    ignition: tuple[int, int],
    water: list[int] | None = None,
    slope_rad: float = 0.0,
    aspect_rad: float = 0.0,
    spotting: bool = False,
) -> None:
    directory = ROOT / "fixtures" / name
    directory.mkdir(parents=True, exist_ok=True)
    size = rows * cols
    landscape = _landscape(
        rows,
        cols,
        [slope_rad] * size,
        [aspect_rad] * size,
        water or [0] * size,
        [1 if i % 3 else 2 for i in range(size)],
    )
    weather = _weather(speeds, bearings)
    write_npz(directory / "Landscape.npz", landscape)
    write_npz(directory / "Weather.npz", weather)
    metadata = {
        key: {
            "source": "synthetic M2 fixture",
            "native_res_m": 30,
            "timestamp": "2026-01-01T00:00:00Z",
            "quality": "illustrative",
            "tag": "simulated",
        }
        for key in landscape
    }
    (directory / "landscape_meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    fire = {"ellipse_lbr": 2.0, "burn_duration_min": 30.0}
    spotting_config = {"enabled": False}
    if spotting:
        spotting_config = {
            "enabled": True,
            "probability_per_cell_tick": 0.15,
            "max_distance_m": 60.0,
        }
    scenario = {
        "id": name,
        "seed": 2026,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": 30.0, "dt_min": 10.0},
            "fire": fire,
            "spotting": spotting_config,
            "noise": {},
            "objective": {},
        },
        "ignitions": [{"row": ignition[0], "col": ignition[1], "t_min": 0.0}],
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": [{"type": "fixture-unit", "count": 1, "start_rc": [0, 0]}],
    }
    scenario_path = directory / "Scenario.json"
    scenario_path.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
    run_files(scenario_path, directory / "Trace.npz")


def main() -> None:
    _write_scenario("calm-circle", 5, 5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], (2, 2))
    _write_scenario(
        "north-wind",
        7,
        7,
        [3.0, 4.0, 4.0],
        [180.0, 180.0, 180.0],
        (3, 3),
        slope_rad=0.1,
        aspect_rad=0.0,
    )
    water = [0] * 49
    for row in range(7):
        if row != 3:
            water[row * 7 + 3] = 1
    _write_scenario(
        "barrier-spotting",
        7,
        7,
        [2.0, 3.0, 3.0],
        [90.0, 90.0, 90.0],
        (3, 1),
        water=water,
        spotting=True,
    )


if __name__ == "__main__":
    main()
