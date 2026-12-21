"""Unified cross-module integration tests for KAIROS (`kairos/full-project-integration`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "m2-physics" / "py"))
sys.path.insert(0, str(REPO / "m3-decision"))

from kairos_phase5.event_contract import ObservationPacket, UnifiedEventRecord, validate_event_record
from rigor.voi import evaluate_decision_voi
from rng import noise as m2_noise
from scripts.integration.run_e2e_operational_smoke import run_e2e_workflow
from witness_m3 import contract_v01 as m3c


def test_rng_parity_1024_golden_vectors() -> None:
    vectors = json.loads((REPO / "m2-physics" / "spec" / "rng_vectors.json").read_text(encoding="utf-8"))
    assert len(vectors) >= 1000
    for row in vectors:
        expected = int(row["uint64"])
        assert m2_noise(row["seed"], row["cell_id"], row["step"], row["stream_id"]) == expected
        assert m3c.splitmix64_noise_stub(row["seed"], row["cell_id"], row["step"], row["stream_id"]) == expected


def test_instruction_dataset_exclusion_and_segregation() -> None:
    ds_reg = json.loads((REPO / "KAIROS_UNIFIED_DATASET_REGISTRY_V2.json").read_text(encoding="utf-8"))
    ids = [d["id"] for d in ds_reg["datasets"]]
    assert not any("multimodal_instruct" in i.lower() for i in ids)
    inst_entries = [d for d in ds_reg["datasets"] if d.get("provenance_tag") == "instructional_text"]
    assert len(inst_entries) == 2
    for d in inst_entries:
        assert d["numeric_training_allowed"] is False
        assert d["scientific_ground_truth_allowed"] is False


def test_blind_event_cannot_expose_ground_truth() -> None:
    import numpy as np

    zeros = np.zeros((4, 4), dtype=np.float32)
    land = {"elevation_m": zeros, "slope_rad": zeros, "fuel_load_kgm2": zeros, "m_dead": zeros, "non_burnable": zeros.astype(np.uint8)}
    bad = UnifiedEventRecord(
        event_id="BLIND01_TEST", split="external_blind", regime="test", provenance_tag="simulated",
        rows=4, cols=4, cell_m=100.0, dt_min=10.0, n_steps=3, orientation="row0_north", seed=1,
        landscape=land, weather_forecast={"wind_speed_ms": np.zeros(3), "wind_to_deg": np.zeros(3)},
        weather_true=None, ignition_rc=(1, 1), checkpoints=[1],
        ground_truth_available=True, truth_state_t=np.zeros((3, 4, 4), dtype=np.int8),
    )
    errs = validate_event_record(bad)
    assert any("BLIND" in e for e in errs)


def test_future_observation_leakage_blocked() -> None:
    import numpy as np

    zeros = np.zeros((4, 4), dtype=np.float32)
    land = {"elevation_m": zeros, "slope_rad": zeros, "fuel_load_kgm2": zeros, "m_dead": zeros, "non_burnable": zeros.astype(np.uint8)}
    ev = UnifiedEventRecord(
        event_id="LEAK_TEST", split="eval", regime="test", provenance_tag="simulated",
        rows=4, cols=4, cell_m=100.0, dt_min=10.0, n_steps=3, orientation="row0_north", seed=2,
        landscape=land, weather_forecast={"wind_speed_ms": np.zeros(3), "wind_to_deg": np.zeros(3)},
        weather_true=None, ignition_rc=(1, 1), checkpoints=[1],
        packets=[ObservationPacket("p1", "LEAK_TEST", "s1", 1, 1, 0.5, True, 0.9, 10.0, 15.0, 12.0)],
    )
    errs = validate_event_record(ev)
    assert any("availability < arrival" in e for e in errs)

    with pytest.raises(ValueError, match="Future-data leakage"):
        evaluate_decision_voi(
            [1], decision_time_min=10.0, obs_available_time_fn=lambda _: 12.0,
            plan_eval_fn=lambda _s, _o: {"J": 1.0},
        )


def test_e2e_operational_smoke_deterministic() -> None:
    r1 = run_e2e_workflow(run_validators=False)
    r2 = run_e2e_workflow(run_validators=False)
    assert r1["steps_total"] == 18
    assert r1["steps_passed"] == 17  # step 17 skipped when run_validators=False, 17 PASS/READY
    assert r1["blind_data_accessed"] is False
    assert r1["real_world_validation"] is False
    assert r1["deterministic_digest"] == r2["deterministic_digest"]
