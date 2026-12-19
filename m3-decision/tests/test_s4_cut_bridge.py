import unittest

from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.cut_bridge import (
    RUST_BIN,
    build_cut_instance,
    extract_line_target_cells,
    solve_cut_with_rust,
)
from witness_m3.stubs import StubArrivalFields, StubEngine


class TestS4CutBridge(unittest.TestCase):
    def test_rust_cut_bridge_on_scenario(self) -> None:
        if not RUST_BIN.is_file():
            self.skipTest(f"Rust binary not built at {RUST_BIN}")
        cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        st = StubEngine().init(cfg, seed=101)
        af = StubArrivalFields(ensemble_size=6).generate(cfg, seed=101)
        inst = build_cut_instance(
            instance_id="small_s4_bridge",
            state=st.state,
            arrival=af,
            assets=cfg["assets"],
            cell_build_time_s=30.0,
            travel_s=30.0,
            egress_s=30.0,
            boundary_is_anchor=False,
        )
        sol = solve_cut_with_rust(inst)
        self.assertIn("feasible", sol)
        self.assertIn("is_partial", sol)
        self.assertIn("cut_edges", sol)
        self.assertGreater(len(sol["cut_edges"]), 0)
        targets = extract_line_target_cells(sol, st.state)
        self.assertIsInstance(targets, list)

    def test_rust_cut_exact_3x3_via_bridge(self) -> None:
        if not RUST_BIN.is_file():
            self.skipTest(f"Rust binary not built at {RUST_BIN}")
        inst = {
            "instance_id": "py_3x3_exact",
            "rows": 3,
            "cols": 3,
            "fires": [[1, 1]],
            "assets": [[0, 0]],
            "barriers": [],
            "cell_build_time_s": [10.0] * 9,
            "p20_s": [100.0] * 9,
            "travel_s": 5.0,
            "egress_s": 5.0,
            "boundary_is_anchor": False,
            "safety_margin_fraction": 0.0,
        }
        sol = solve_cut_with_rust(inst)
        self.assertTrue(sol["feasible"])
        self.assertAlmostEqual(sol["total_cost_s"], 40.0, places=5)
        self.assertEqual(len(sol["cut_edges"]), 4)


if __name__ == "__main__":
    unittest.main()
