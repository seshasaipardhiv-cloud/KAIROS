from pathlib import Path
import unittest

from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import Trace
from witness_m3.stubs import StubEngine


class TestSmoke(unittest.TestCase):
    def test_end_to_end_stub_smoke(self) -> None:
        cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        trace = StubEngine().run_trace(cfg, seed=101)
        trace.validate()
        self.assertEqual(trace.metadata["provenance"]["data_tag"], "simulated")
        self.assertTrue((Path(__file__).resolve().parents[1] / "INTERFACE.md").is_file())


if __name__ == "__main__":
    unittest.main()
