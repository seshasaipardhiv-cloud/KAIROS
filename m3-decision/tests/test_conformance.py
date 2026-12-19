import json
from pathlib import Path
import unittest

from witness_m3.baselines import B0NonePolicy, B3HumanHeuristicPolicy
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import validate_against_schema
from witness_m3.provenance import ALLOWED_DATA_TAGS
from witness_m3.simulator import run_episode

REPO_ROOT = Path(__file__).resolve().parents[2]
M3_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "CONTRACT_v0.1.md"
PROV_CONTRACT_PATH = M3_ROOT / "schemas" / "PROVISIONAL_CONTRACT_v0.1.md"


class TestContractConformance(unittest.TestCase):
    def test_contract_exists(self) -> None:
        self.assertTrue(CONTRACT_PATH.is_file(), f"Missing contract: {CONTRACT_PATH}")
        content = CONTRACT_PATH.read_text(encoding="utf-8")
        self.assertIn("KAIROS Contract v0.1", content)
        self.assertIn("m3-decision", content)
        self.assertTrue(PROV_CONTRACT_PATH.is_file(), f"Missing provisional contract: {PROV_CONTRACT_PATH}")

    def test_outputs_obey_schemas_and_never_tag_simulated_as_observed(self) -> None:
        cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        for policy in (B0NonePolicy(), B3HumanHeuristicPolicy()):
            ep = run_episode(cfg, seed=101, policy=policy)
            validate_against_schema(ep.actions_log, "actions.schema.json")
            validate_against_schema(ep.metrics, "metrics.schema.json")
            for payload in (ep.actions_log, ep.metrics, ep.trace.metadata):
                tag = payload["provenance"]["data_tag"]
                self.assertIn(tag, ALLOWED_DATA_TAGS)
                self.assertNotEqual(tag, "observed", "Stub/simulated output must never be tagged observed")

    def test_no_network_imports_in_runtime_package(self) -> None:
        forbidden = ("import urllib", "import requests", "import httpx", "import aiohttp", "import socket", "openai", "anthropic")
        for py_file in (M3_ROOT / "witness_m3").rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"Forbidden offline violation {token!r} in {py_file}")

    def test_results_and_fixtures_carry_provenance(self) -> None:
        for rel in (
            "results/baselines_small.json",
            "results/oracle_gap_summary.json",
            "fixtures/oracle_duals_sample.json",
            "fixtures/manifest.json",
        ):
            p = M3_ROOT / rel
            if not p.is_file():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            if rel.endswith("baselines_small.json"):
                for entry in data.values():
                    self.assertIn(entry["provenance"]["data_tag"], ALLOWED_DATA_TAGS)
                    self.assertNotEqual(entry["provenance"]["data_tag"], "observed")
            else:
                self.assertIn(data["provenance"]["data_tag"], ALLOWED_DATA_TAGS)
                self.assertNotEqual(data["provenance"]["data_tag"], "observed")

    def test_disjoint_eval_seeds_conformance(self) -> None:
        log_path = M3_ROOT / "results" / "tuning_log.json"
        if not log_path.is_file():
            self.skipTest("tuning_log.json not present")
        log = json.loads(log_path.read_text(encoding="utf-8"))
        reserved = set(log["eval_seeds_reserved"])
        self.assertEqual(set(log["tuning_seeds"]).intersection(reserved), set())
        for h in log["history"]:
            self.assertEqual(set(h["seeds_used"]).intersection(reserved), set())

    def test_required_docs_exist(self) -> None:
        for doc in ("INTERFACE.md", "REPORT.md", "QUESTIONS.md", "README.md"):
            self.assertTrue((M3_ROOT / doc).is_file(), f"Missing {doc}")

    def test_matches_ratified_contract_v01(self) -> None:
        from witness_m3.contract_v01 import (
            build_contract_landscape,
            build_contract_scenario,
            build_contract_weather,
            convert_actions_to_contract,
            export_contract_arrival_fields,
            export_contract_metrics,
            export_contract_trace,
            validate_contract_landscape,
            validate_contract_metrics,
            validate_contract_scenario,
            validate_contract_trace,
            validate_contract_weather,
            validate_contract_arrival_fields,
        )
        from witness_m3.stubs import StubArrivalFields

        contract_text = CONTRACT_PATH.read_text(encoding="utf-8")
        for section in ("Landscape.npz", "Weather.npz", "Scenario.json", "SimState", "Trace.npz", "ArrivalFields.npz", "Metrics.json"):
            self.assertIn(section, contract_text, f"Contract missing expected section: {section}")

        cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        land, lmeta = build_contract_landscape(cfg)
        weather = build_contract_weather(cfg)
        scenario = build_contract_scenario(cfg)
        validate_contract_landscape(land, lmeta)
        validate_contract_weather(weather)
        validate_contract_scenario(scenario)

        ep = run_episode(cfg, seed=101, policy=B3HumanHeuristicPolicy())
        convert_actions_to_contract(ep.actions_log)
        t_arrays, t_meta = export_contract_trace(ep)
        validate_contract_trace(t_arrays, t_meta)
        c_metrics = export_contract_metrics(ep)
        validate_contract_metrics(c_metrics)
        self.assertEqual(c_metrics["run_hash"], t_meta["run_hash"])

        af = StubArrivalFields(ensemble_size=4).generate(cfg, seed=101)
        validate_contract_arrival_fields(export_contract_arrival_fields(af))


if __name__ == "__main__":
    unittest.main()
