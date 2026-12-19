import tempfile
import unittest
from pathlib import Path

import numpy as np

from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import CellState, Trace
from witness_m3.stubs import StubArrivalFields, StubEngine


class TestS1Stubs(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")

    def test_stub_engine_trace_contract_and_determinism(self) -> None:
        engine = StubEngine()
        t1 = engine.run_trace(self.cfg, seed=101)
        t2 = engine.run_trace(self.cfg, seed=101)
        t1.validate()
        t2.validate()
        np.testing.assert_array_equal(t1.state, t2.state)
        np.testing.assert_array_equal(t1.fuel, t2.fuel)
        np.testing.assert_array_equal(t1.arrival_time_s, t2.arrival_time_s)
        self.assertEqual(t1.metadata["provenance"]["data_tag"], "simulated")
        self.assertNotEqual(t1.metadata["provenance"]["data_tag"], "observed")
        # Non-hardcoded grid size respected
        self.assertEqual(t1.state.shape, (25, 20, 20))
        # At least ignition cells burned / burning
        self.assertGreater(int(np.sum(np.isfinite(t1.arrival_time_s))), 1)
        # Barrier remains barrier
        for r, c in self.cfg["barriers"]:
            self.assertTrue(np.all(t1.state[:, r, c] == CellState.BARRIER))

    def test_stub_engine_npz_roundtrip(self) -> None:
        engine = StubEngine()
        trace = engine.run_trace(self.cfg, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Trace.npz"
            trace.save_npz(path)
            loaded = Trace.load_npz(path)
            loaded.validate()
            np.testing.assert_array_equal(trace.state, loaded.state)
            np.testing.assert_array_equal(trace.arrival_time_s, loaded.arrival_time_s)

    def test_stub_engine_respects_custom_grid_and_dt(self) -> None:
        custom = {
            "scenario_id": "tiny_12x9",
            "grid": {"rows": 12, "cols": 9, "cell_size_m": 15.0},
            "time": {"dt_s": 30.0, "horizon_steps": 8},
            "seed": 5,
            "weather": {"wind_speed_mps": 2.0, "wind_dir_deg": 0.0},
            "ignitions": [[6, 4]],
            "assets": [],
            "barriers": [],
            "units": [],
        }
        trace = StubEngine().run_trace(custom, seed=5)
        self.assertEqual(trace.state.shape, (9, 12, 9))
        np.testing.assert_allclose(trace.time_s[-1], 240.0)

    def test_stub_arrival_fields_contract_and_determinism(self) -> None:
        gen = StubArrivalFields(ensemble_size=8)
        af1 = gen.generate(self.cfg, seed=42)
        af2 = gen.generate(self.cfg, seed=42)
        af1.validate()
        af2.validate()
        np.testing.assert_array_equal(af1.p20, af2.p20)
        np.testing.assert_array_equal(af1.p50, af2.p50)
        np.testing.assert_array_equal(af1.p80, af2.p80)
        np.testing.assert_array_equal(af1.burn_prob, af2.burn_prob)
        self.assertEqual(af1.metadata["provenance"]["data_tag"], "simulated")
        self.assertTrue(np.all(af1.p20 <= af1.p50))
        self.assertTrue(np.all(af1.p50 <= af1.p80))
        self.assertTrue(np.all((af1.burn_prob >= 0.0) & (af1.burn_prob <= 1.0)))


if __name__ == "__main__":
    unittest.main()
