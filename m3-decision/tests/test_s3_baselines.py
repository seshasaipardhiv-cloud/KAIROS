import json
import tempfile
import unittest
from pathlib import Path

from witness_m3.baselines import (
    B0NonePolicy,
    B1NearestBurningPolicy,
    B2PerimeterPolicy,
    B3HumanHeuristicPolicy,
)
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import validate_against_schema
from witness_m3.metrics import write_metrics_json
from witness_m3.simulator import run_episode


class TestS3Baselines(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")

    def _policies(self):
        return [
            B0NonePolicy(),
            B1NearestBurningPolicy(),
            B2PerimeterPolicy(random_mode=False, ring_radius=3),
            B2PerimeterPolicy(random_mode=True, ring_radius=3),
            B3HumanHeuristicPolicy(),
        ]

    def test_all_baselines_run_validate_and_are_deterministic(self) -> None:
        for policy_a, policy_b in zip(self._policies(), self._policies()):
            r1 = run_episode(self.cfg, seed=101, policy=policy_a)
            r2 = run_episode(self.cfg, seed=101, policy=policy_b)

            # Schema conformance
            validate_against_schema(r1.metrics, "metrics.schema.json")
            validate_against_schema(r1.actions_log, "actions.schema.json")
            self.assertEqual(r1.metrics["provenance"]["data_tag"], "simulated")

            # Strict determinism (excluding wall-clock runtime_ms)
            m1 = dict(r1.metrics["metrics"])
            m2 = dict(r2.metrics["metrics"])
            m1.pop("runtime_ms")
            m2.pop("runtime_ms")
            self.assertEqual(m1, m2, f"Non-deterministic metrics for {policy_a.name}")
            self.assertEqual(r1.actions_log["steps"], r2.actions_log["steps"])

    def test_metrics_json_write_roundtrip(self) -> None:
        res = run_episode(self.cfg, seed=101, policy=B3HumanHeuristicPolicy())
        with tempfile.TemporaryDirectory() as tmp:
            p = write_metrics_json(res.metrics, Path(tmp) / "Metrics.json")
            loaded = json.loads(p.read_text(encoding="utf-8"))
            validate_against_schema(loaded, "metrics.schema.json")


if __name__ == "__main__":
    unittest.main()
