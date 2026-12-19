import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from engine import run, run_files
from npz import NpyArray, read_npz, write_npz


def _landscape(rows: int, cols: int) -> dict[str, NpyArray]:
    size = rows * cols
    return {
        "fuel_id": NpyArray.from_values("<i2", (rows, cols), [1] * size),
        "fuel_load_kgm2": NpyArray.from_values("<f4", (rows, cols), [0.4] * size),
        "slope_rad": NpyArray.from_values("<f4", (rows, cols), [0.0] * size),
        "aspect_rad": NpyArray.from_values("<f4", (rows, cols), [0.0] * size),
        "m_dead": NpyArray.from_values("<f4", (rows, cols), [0.05] * size),
        "valid_mask": NpyArray.from_values("|u1", (rows, cols), [1] * size),
        "water_mask": NpyArray.from_values("|u1", (rows, cols), [0] * size),
    }


def _weather(ticks: int) -> dict[str, NpyArray]:
    return {
        "t_min": NpyArray.from_values("<f8", (ticks,), [10.0 * i for i in range(ticks)]),
        "wind_speed_ms": NpyArray.from_values("<f4", (ticks,), [0.0] * ticks),
        "wind_to_deg": NpyArray.from_values("<f4", (ticks,), [0.0] * ticks),
    }


def _scenario(rows: int, cols: int, ticks: int) -> dict[str, object]:
    return {
        "id": "test-fire",
        "seed": 0,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": 10.0, "dt_min": 10.0},
            "fire": {"burn_duration_min": 20.0, "ellipse_lbr": 2.0},
        },
        "ignitions": [{"row": rows // 2, "col": cols // 2, "t_min": 0.0}],
        "landscape_path": "landscape.npz",
        "weather_path": "weather.npz",
        "units": [],
    }


class TestReferenceEngine(unittest.TestCase):
    def test_spreads_and_preserves_no_reburn_state(self) -> None:
        scenario = _scenario(5, 5, 3)
        state, _ = run(_landscape(5, 5), _weather(3), scenario)
        center = 2 * 5 + 2
        self.assertEqual(state.arrival_min[center], 0.0)
        self.assertGreater(sum(math_is_finite(value) for value in state.arrival_min), 1)
        for cell, arrival in enumerate(state.arrival_min):
            if arrival < float("inf"):
                self.assertGreaterEqual(arrival, 0.0)
                self.assertNotEqual(state.state[cell], 0)

    def test_build_line_blocks_spread(self) -> None:
        scenario = _scenario(3, 3, 1)
        state, _ = run(
            _landscape(3, 3),
            _weather(1),
            scenario,
            [[{"unit_id": 0, "kind": "build_line", "cells": [[1, 2]], "amount": 0.0}]],
        )
        self.assertEqual(state.state[1 * 3 + 2], 3)
        self.assertEqual(state.arrival_min[1 * 3 + 2], float("inf"))

    def test_full_drop_suppression_is_a_firebreak(self) -> None:
        scenario = _scenario(3, 3, 1)
        state, _ = run(
            _landscape(3, 3),
            _weather(1),
            scenario,
            [[{"unit_id": 0, "kind": "drop", "cells": [[1, 2]], "amount": 1.0}]],
        )
        target = 1 * 3 + 2
        self.assertEqual(state.suppression[target], 1.0)
        self.assertEqual(state.arrival_min[target], float("inf"))

    def test_cli_writes_contract_trace_and_run_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            write_npz(root / "landscape.npz", _landscape(3, 3))
            write_npz(root / "weather.npz", _weather(2))
            (root / "scenario.json").write_text(json.dumps(_scenario(3, 3, 2)))
            trace = root / "trace.npz"
            run_files(root / "scenario.json", trace)

            arrays = read_npz(trace)
            self.assertEqual(arrays["state_t"].shape, (2, 3, 3))
            self.assertEqual(arrays["state_t"].dtype, "|i1")
            self.assertEqual(arrays["arrival_min"].shape, (3, 3))
            self.assertEqual(arrays["arrival_min"].dtype, "<f4")
            with zipfile.ZipFile(trace) as archive:
                metadata = json.loads(archive.read("meta.json"))
            expected_hash = hashlib.sha256(
                arrays["state_t"].data + arrays["arrival_min"].data
            ).hexdigest()
            self.assertEqual(metadata["run_hash"], expected_hash)


def math_is_finite(value: float) -> bool:
    return value != float("inf") and value == value


if __name__ == "__main__":
    unittest.main()
