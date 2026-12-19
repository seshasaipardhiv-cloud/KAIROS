import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from witness_m3.baselines import B3HumanHeuristicPolicy
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract_v01 import (
    CONTRACT_STATE_BURNED,
    CONTRACT_STATE_CONTAINED,
    apply_observation_mask,
    build_contract_landscape,
    build_contract_scenario,
    build_contract_weather,
    compute_run_hash,
    convert_actions_to_contract,
    export_contract_arrival_fields,
    export_contract_metrics,
    export_contract_trace,
    splitmix64_noise_stub,
    validate_contract_actions,
    validate_contract_arrival_fields,
    validate_contract_landscape,
    validate_contract_metrics,
    validate_contract_scenario,
    validate_contract_trace,
    validate_contract_weather,
    wind_from_to_deg,
)
from witness_m3.policy import WitnessPolicy
from witness_m3.simulator import run_episode
from witness_m3.stubs import StubArrivalFields
from witness_m3.stubs.contract_engine import init as c_init, step as c_step


class TestContractV01Conformance(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_scenario(CONFIGS_DIR / "scenario_containable.yaml")

    def test_wind_conversion(self) -> None:
        self.assertAlmostEqual(wind_from_to_deg(0.0), 180.0)
        self.assertAlmostEqual(wind_from_to_deg(270.0), 90.0)
        self.assertAlmostEqual(wind_from_to_deg(180.0), 0.0)

    def test_landscape_weather_scenario_roundtrip(self) -> None:
        land, meta = build_contract_landscape(self.cfg)
        weather = build_contract_weather(self.cfg)
        scenario = build_contract_scenario(self.cfg)
        validate_contract_landscape(land, meta)
        validate_contract_weather(weather)
        validate_contract_scenario(scenario)
        self.assertEqual(meta["elevation_m"]["tag"], "simulated")

    def test_contract_engine_init_step_and_action_semantics(self) -> None:
        land, _ = build_contract_landscape(self.cfg)
        weather = build_contract_weather(self.cfg)
        scenario = build_contract_scenario(self.cfg)
        st = c_init(land, weather, scenario)
        for k in ("state", "arrival_min", "burnout_min", "suppression", "ros_mult", "moist_boost", "fuel_remaining"):
            self.assertIn(k, st)

        # build_line sets suppression = 1 and state = CONTAINED (3)
        acts = [
            {"unit_id": 0, "kind": "build_line", "cells": [[8, 5]], "amount": 1.0},
            {"unit_id": 1, "kind": "drop", "cells": [[8, 6]], "amount": 0.4},
            {"unit_id": 2, "kind": "direct_attack", "cells": [[8, 4]], "amount": 1.0},
        ]
        validate_contract_actions(acts)
        st2, events = c_step(st, acts, 0)
        self.assertEqual(int(st2["state"][8, 5]), CONTRACT_STATE_CONTAINED)
        self.assertAlmostEqual(float(st2["suppression"][8, 5]), 1.0)
        self.assertAlmostEqual(float(st2["moist_boost"][8, 6]), 0.4, places=5)
        self.assertEqual(int(st2["state"][8, 4]), CONTRACT_STATE_BURNED)
        self.assertTrue(len(events) >= 3)
        self.assertEqual(
            splitmix64_noise_stub(42, 1, 2, 3),
            splitmix64_noise_stub(42, 1, 2, 3),
        )
        self.assertEqual(splitmix64_noise_stub(42, 1, 2, 3), 7251016025068861108)

    def test_rng_matches_m2_golden_vectors(self) -> None:
        vectors_path = Path(__file__).resolve().parents[2] / "m2-physics" / "spec" / "rng_vectors.json"
        if not vectors_path.is_file():
            self.skipTest("m2-physics/spec/rng_vectors.json not present in standalone checkout")
        vectors = json.loads(vectors_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(vectors), 1000)
        for row in vectors:
            got = splitmix64_noise_stub(row["seed"], row["cell_id"], row["step"], row["stream_id"])
            self.assertEqual(
                got,
                int(row["uint64"]),
                f"mismatch for ({row['seed']}, {row['cell_id']}, {row['step']}, {row['stream_id']})",
            )

    def test_trace_arrival_actions_metrics_export_exact_contract(self) -> None:
        ep = run_episode(self.cfg, seed=self.cfg["seed"], policy=WitnessPolicy(name="W_c01", ensemble_size=4))
        ticks = convert_actions_to_contract(ep.actions_log)
        self.assertEqual(len(ticks), self.cfg["time"]["horizon_steps"])

        with tempfile.TemporaryDirectory() as tmp:
            t_path = Path(tmp) / "Trace.npz"
            t_arrays, t_meta = export_contract_trace(ep, t_path)
            validate_contract_trace(t_arrays, t_meta)
            with np.load(t_path, allow_pickle=False) as loaded:
                self.assertEqual(
                    compute_run_hash(loaded["state_t"], loaded["arrival_min"]),
                    json.loads(str(loaded["meta.json"].item()))["run_hash"],
                )

            af = StubArrivalFields(ensemble_size=6).generate(self.cfg, seed=self.cfg["seed"])
            af_path = Path(tmp) / "ArrivalFields.npz"
            af_arrays = export_contract_arrival_fields(af, af_path)
            validate_contract_arrival_fields(af_arrays)

            c_metrics = export_contract_metrics(ep)
            validate_contract_metrics(c_metrics)
            self.assertEqual(c_metrics["run_hash"], t_meta["run_hash"])
            self.assertEqual(c_metrics["assets_lost"], 0.0)

    def test_observation_rule_unobserved_never_no_fire(self) -> None:
        active = np.zeros((4, 4), dtype=bool)
        active[1, 1] = True
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1, 1] = 1
        obs = apply_observation_mask(active, mask, t_min_acquired=1.0, latency_min=0.5, footprint_m=30.0)
        self.assertEqual(float(obs["values"][1, 1]), 1.0)
        self.assertTrue(np.isnan(obs["values"][0, 0]))
        self.assertEqual(float(obs["quality"][0, 0]), 0.0)

    def test_b3_trace_hash_deterministic(self) -> None:
        e1 = run_episode(self.cfg, seed=303, policy=B3HumanHeuristicPolicy())
        e2 = run_episode(self.cfg, seed=303, policy=B3HumanHeuristicPolicy())
        self.assertEqual(export_contract_metrics(e1)["run_hash"], export_contract_metrics(e2)["run_hash"])


if __name__ == "__main__":
    unittest.main()
