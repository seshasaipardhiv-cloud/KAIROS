import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))

from engine import BURNED, BURNING, CONTAINED, NON_BURNABLE, _neighbors, init, run, _trace_arrays
from npz import NpyArray
from physics import directional_spread_m_min, head_spread
from test_engine import _landscape, _scenario, _weather


def _run_case(
    rows: int = 21,
    cols: int = 21,
    ticks: int = 4,
    dt_min: float = 10.0,
    cell_m: float = 10.0,
    wind_speed: float = 0.0,
    wind_to: float = 0.0,
    slope: float = 0.0,
    aspect: float = 0.0,
):
    scenario = _scenario(rows, cols, ticks)
    scenario["config"]["grid"]["dt_min"] = dt_min
    scenario["config"]["grid"]["cell_m"] = cell_m
    scenario["config"]["fire"]["burn_duration_min"] = 120.0
    landscape = _landscape(rows, cols)
    landscape["slope_rad"] = NpyArray.from_values(
        "<f4", (rows, cols), [slope] * (rows * cols)
    )
    landscape["aspect_rad"] = NpyArray.from_values(
        "<f4", (rows, cols), [aspect] * (rows * cols)
    )
    weather = {
        "t_min": NpyArray.from_values(
            "<f8", (ticks,), [dt_min * i for i in range(ticks)]
        ),
        "wind_speed_ms": NpyArray.from_values(
            "<f4", (ticks,), [wind_speed] * ticks
        ),
        "wind_to_deg": NpyArray.from_values("<f4", (ticks,), [wind_to] * ticks),
    }
    return run(landscape, weather, scenario)[0]


class TestPhysicsAudit(unittest.TestCase):
    def test_zero_wind_circle_within_sector_tolerance(self) -> None:
        state = _run_case(ticks=8)
        center = state.rows // 2
        radii = [0.0] * 8
        time_limit = 60.0
        for row in range(state.rows):
            for col in range(state.cols):
                dr, dc = row - center, col - center
                if (dr or dc) and state.arrival_min[row * state.cols + col] <= time_limit:
                    bearing = math.degrees(math.atan2(dc, -dr)) % 360.0
                    sector = int((bearing + 22.5) // 45.0) % 8
                    radii[sector] = max(radii[sector], state.cell_m * math.hypot(dr, dc))
        self.assertTrue(all(radius > 0.0 for radius in radii), radii)
        self.assertLessEqual(max(radii) / min(radii), 1.20)

    def test_directional_rate_matches_ellipse_formula(self) -> None:
        params = (1, 0.4, 0.05, 4.0, 180.0, 0.0, 0.0)
        head, heading = head_spread(*params)
        self.assertIsNotNone(heading)
        lbr = 2.0
        eccentricity = math.sqrt(1.0 - 1.0 / lbr**2)
        for bearing in range(0, 360, 22):
            angle = math.radians(bearing - float(heading))
            expected = head * (1.0 - eccentricity) / (
                1.0 - eccentricity * math.cos(angle)
            )
            actual = directional_spread_m_min(*params, bearing, lbr)
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12))

    def test_uphill_is_faster_than_downhill(self) -> None:
        uphill, _ = head_spread(1, 0.4, 0.05, 0.0, 0.0, math.radians(30.0), 0.0)
        downhill = directional_spread_m_min(
            1, 0.4, 0.05, 0.0, 0.0, math.radians(30.0), 0.0, 0.0, 2.0
        )
        self.assertGreaterEqual(uphill, downhill * 1.05)

    def test_burned_or_contained_cells_never_reburn(self) -> None:
        state = _run_case(rows=11, cols=11, ticks=15, dt_min=10.0, cell_m=5.0)
        for cell, arrival in enumerate(state.arrival_min):
            observed = [frame[cell] for frame in state.state_history]
            if math.isfinite(arrival):
                terminal_positions = [
                    i for i, code in enumerate(observed) if code in (BURNED, CONTAINED)
                ]
                if terminal_positions:
                    self.assertNotIn(BURNING, observed[terminal_positions[0] + 1 :])
                self.assertEqual(state.arrival_min[cell], arrival)
        for earlier, later in zip(state.arrival_history, state.arrival_history[1:]):
            for old, new in zip(earlier, later):
                if math.isfinite(old):
                    self.assertEqual(old, new)
        self.assertTrue(any(code == BURNED for code in state.state))

    def test_timestep_refinement_footprint_iou(self) -> None:
        coarse = _run_case(rows=21, cols=21, ticks=4, dt_min=10.0, cell_m=10.0)
        fine = _run_case(rows=21, cols=21, ticks=7, dt_min=5.0, cell_m=10.0)
        coarse_burned = {
            i for i, value in enumerate(coarse.arrival_min) if value <= 30.0
        }
        fine_burned = {
            i for i, value in enumerate(fine.arrival_min) if value <= 30.0
        }
        union = coarse_burned | fine_burned
        iou = len(coarse_burned & fine_burned) / len(union)
        self.assertGreaterEqual(iou, 0.85)

    def test_identical_input_has_bit_identical_trace_and_hash(self) -> None:
        first = _run_case(rows=9, cols=9, ticks=4)
        second = _run_case(rows=9, cols=9, ticks=4)
        self.assertEqual(first.state_history, second.state_history)
        self.assertEqual(first.arrival_min, second.arrival_min)
        first_arrays, _ = _trace_arrays(first)
        second_arrays, _ = _trace_arrays(second)
        self.assertEqual(first_arrays["state_t"].data, second_arrays["state_t"].data)
        self.assertEqual(first_arrays["arrival_min"].data, second_arrays["arrival_min"].data)

    def test_moisture_monotonicity_and_extinction(self) -> None:
        rates = [
            head_spread(1, 0.4, moisture, 0.0, 0.0, 0.0, 0.0)[0]
            for moisture in (0.0, 0.05, 0.10, 0.20, 0.30)
        ]
        self.assertTrue(all(left >= right for left, right in zip(rates, rates[1:])))
        self.assertEqual(rates[-1], 0.0)

    def test_wind_to_south_matches_from_north_convention(self) -> None:
        state = _run_case(
            rows=13, cols=13, ticks=8, dt_min=10.0, cell_m=10.0,
            wind_speed=4.0, wind_to=180.0,
        )
        center = 6 * state.cols + 6
        south = 7 * state.cols + 6
        north = 5 * state.cols + 6
        self.assertLess(state.arrival_min[south], state.arrival_min[north])

    def test_barrier_blocks_knight_move_supercover(self) -> None:
        landscape = _landscape(5, 5)
        water = [0] * 25
        water[1 * 5 + 0] = 1
        landscape["water_mask"] = NpyArray.from_values("|u1", (5, 5), water)
        scenario = _scenario(5, 5, 1)
        sim = init(landscape, _weather(1), scenario)
        source = 0
        sim.state[source] = BURNING
        sim.arrival_min[source] = 0.0
        sim.burnout_min[source] = 100.0
        target = 2 * 5 + 1
        reachable = {cell for cell, _, _, _ in _neighbors(sim, source)}
        self.assertNotIn(target, reachable)
        self.assertEqual(sim.state[1 * 5], NON_BURNABLE)

    def test_rotation_and_reflection_symmetry(self) -> None:
        east = _run_case(rows=13, cols=13, ticks=5, wind_speed=3.0, wind_to=90.0)
        south = _run_case(rows=13, cols=13, ticks=5, wind_speed=3.0, wind_to=180.0)
        west = _run_case(rows=13, cols=13, ticks=5, wind_speed=3.0, wind_to=270.0)
        size = east.rows
        for row in range(size):
            for col in range(size):
                clockwise_source = (size - 1 - col) * size + row
                target = row * size + col
                self.assertEqual(
                    math.isfinite(east.arrival_min[clockwise_source]),
                    math.isfinite(south.arrival_min[target]),
                )
                if math.isfinite(east.arrival_min[clockwise_source]):
                    self.assertAlmostEqual(
                        east.arrival_min[clockwise_source],
                        south.arrival_min[target],
                        delta=1e-5,
                    )
                reflected_source = row * size + (size - 1 - col)
                self.assertEqual(
                    math.isfinite(east.arrival_min[reflected_source]),
                    math.isfinite(west.arrival_min[target]),
                )
                if math.isfinite(east.arrival_min[reflected_source]):
                    self.assertAlmostEqual(
                        east.arrival_min[reflected_source],
                        west.arrival_min[target],
                        delta=1e-5,
                    )


if __name__ == "__main__":
    unittest.main()
