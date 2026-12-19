import unittest

import numpy as np

from witness_m3.config import CONFIGS_DIR, build_slope_raster, load_scenario
from witness_m3.contract import CellState
from witness_m3.pathing import (
    ReservationTable,
    build_cost_raster,
    dijkstra_shortest_path,
    next_step_toward,
)
from witness_m3.stubs import StubEngine
from witness_m3.units import Unit, UnitState, load_unit_specs


class TestS2UnitsAndPathing(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        self.specs = load_unit_specs()

    def test_unit_capacity_cooldown_and_refill(self) -> None:
        spec = self.specs["hand_crew"]
        u = Unit(unit_id="u1", spec=spec, cell=(0, 0))
        u.capacity = 2.0
        dt_s = 60.0

        # Suppress consumes 1 capacity and sets cooldown
        u.suppress((0, 1), "test_suppress", dt_s)
        self.assertAlmostEqual(u.capacity, 1.0)
        self.assertEqual(u.cooldown_remaining, spec.cooldown_steps)

        # Attempting to suppress during cooldown fails
        with self.assertRaises(ValueError):
            u.suppress((0, 1), "illegal_during_cooldown", dt_s)

        # Cooldown ticks down cleanly
        act = u.tick_status(CellState.UNBURNED, dt_s)
        self.assertIsNotNone(act)
        self.assertEqual(act["action"], "COOLDOWN")
        self.assertEqual(u.state, UnitState.COOLDOWN)

        # Drain remaining capacity
        u.suppress((0, 1), "second_suppress", dt_s)
        self.assertAlmostEqual(u.capacity, 0.0)
        with self.assertRaises(ValueError):
            u.suppress((0, 1), "illegal_empty", dt_s)

        # Refill restores full capacity after refill_steps
        u.tick_status(CellState.UNBURNED, dt_s)  # cooldown
        u.start_refill(dt_s)
        self.assertEqual(u.state, UnitState.REFILLING)
        while u.refill_remaining > 0:
            u.tick_status(CellState.UNBURNED, dt_s)
        self.assertAlmostEqual(u.capacity, spec.capacity)
        self.assertEqual(u.state, UnitState.IDLE)

    def test_impassable_slopes_and_burning_cells_avoided(self) -> None:
        h, w = 8, 8
        state = np.full((h, w), CellState.UNBURNED, dtype=np.uint8)
        slope = np.zeros((h, w), dtype=np.float32)
        # Steep wall across middle except row 7
        slope[0:7, 4] = 50.0
        # Put a burning cell on row 3, col 2
        state[3, 2] = CellState.BURNING

        dozer_spec = self.specs["dozer"]
        cost = build_cost_raster(state, slope, dozer_spec, avoid_burning=True)
        path, total = dijkstra_shortest_path(cost, (3, 1), (3, 6))
        self.assertTrue(np.isfinite(total))
        self.assertNotIn((3, 2), path)
        for r, c in path:
            self.assertLessEqual(float(slope[r, c]), dozer_spec.max_slope_deg)

    def test_reservation_table_prevents_overlap(self) -> None:
        res = ReservationTable()
        h, w = 5, 5
        cost = np.ones((h, w), dtype=np.float64)
        p1, _ = next_step_toward(cost, (2, 0), (2, 2), 1, 1, "u1", res)
        p2, _ = next_step_toward(cost, (1, 1), (2, 2), 1, 1, "u2", res)
        self.assertNotEqual(p1, p2)
        self.assertFalse(res.reserve(1, p1, "u2"))
        self.assertTrue(res.reserve(1, p1, "u1"))

    def test_replayable_logs_with_stub_engine(self) -> None:
        engine = StubEngine()
        u = Unit(unit_id="crew_1", spec=self.specs["hand_crew"], cell=(12, 8))
        slope = build_slope_raster(self.cfg)
        st = engine.init(self.cfg, seed=101)
        actions_by_step = {}
        for step in range(3):
            cost = build_cost_raster(st.state, slope, u.spec)
            res = ReservationTable()
            cell, _ = next_step_toward(cost, u.cell, (11, 9), u.spec.speed_cells_per_step, step, u.unit_id, res)
            act = u.move_to(cell, "test_move", float(self.cfg["time"]["dt_s"]))
            actions_by_step[step] = [act]
            st = engine.step(st, actions_by_step[step])

        # Replay exact action log onto a fresh engine instance
        t1 = engine.run_trace(self.cfg, seed=101, actions_by_step=actions_by_step)
        t2 = engine.run_trace(self.cfg, seed=101, actions_by_step=actions_by_step)
        np.testing.assert_array_equal(t1.state, t2.state)
        np.testing.assert_array_equal(t1.fuel, t2.fuel)

    def test_ground_units_cannot_traverse_barriers_and_episode_actions_replay_exact(self) -> None:
        from witness_m3.baselines import B3HumanHeuristicPolicy
        from witness_m3.simulator import run_episode

        h, w = 5, 5
        state = np.full((h, w), CellState.UNBURNED, dtype=np.uint8)
        slope = np.zeros((h, w), dtype=np.float32)
        state[0:4, 2] = CellState.BARRIER
        cost_ground = build_cost_raster(state, slope, self.specs["hand_crew"])
        path_g, _ = dijkstra_shortest_path(cost_ground, (1, 0), (1, 4))
        for r, c in path_g:
            self.assertNotEqual(state[r, c], CellState.BARRIER)
        cost_uav = build_cost_raster(state, slope, self.specs["scout_uav"])
        self.assertTrue(np.isfinite(cost_uav[1, 2]))

        # Replay full Actions log emitted by run_episode onto a fresh StubEngine
        ep = run_episode(self.cfg, seed=101, policy=B3HumanHeuristicPolicy())
        actions_by_step = {s["step"]: s["actions"] for s in ep.actions_log["steps"]}
        replayed = StubEngine().run_trace(self.cfg, seed=101, actions_by_step=actions_by_step)
        np.testing.assert_array_equal(ep.trace.state, replayed.state)
        np.testing.assert_array_equal(ep.trace.fuel, replayed.fuel)
        np.testing.assert_array_equal(ep.trace.arrival_time_s, replayed.arrival_time_s)


if __name__ == "__main__":
    unittest.main()
