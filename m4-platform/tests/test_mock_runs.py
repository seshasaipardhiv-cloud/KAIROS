from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.contracts.validators import validate_file
from witness_platform.mocks.mock_runs import DEFAULT_STRATEGIES, generate_mock_dataset, simulate_mock_run


def test_mock_run_determinism_and_contract_validity(tmp_path: Path) -> None:
    cfg = {"rows": 14, "cols": 18, "cell_m": 60.0, "dt_min": 6.0, "t_steps": 12}
    r1 = simulate_mock_run("scn_det", "O-full", seed=99, grid=cfg, effect_size=0.35)
    r2 = simulate_mock_run("scn_det", "O-full", seed=99, grid=cfg, effect_size=0.35)
    assert r1["metrics"]["run_hash"] == r2["metrics"]["run_hash"]
    assert r1["metrics"] == r2["metrics"]

    # Null effect: B0 and O-null with identical effect_size=0 must produce identical run_hash
    b0 = simulate_mock_run("scn_null", "B0", seed=77, grid=cfg, effect_size=0.0)
    onull = simulate_mock_run("scn_null", "B0-null", seed=77, grid=cfg, effect_size=0.0)
    assert b0["metrics"]["run_hash"] == onull["metrics"]["run_hash"]

    out_dir = tmp_path / "mock_ds"
    manifest = generate_mock_dataset(
        out_dir=out_dir,
        n_scenarios=3,
        seeds=[11, 13],
        strategies=["B0", "O-full"],
        grid=cfg,
    )
    assert len(manifest["runs"]) == 12
    # Validate one full scenario bundle with witness-validate
    scn_dir = out_dir / "scenarios" / manifest["scenarios"][0]
    assert validate_file(scn_dir / "Landscape.npz") == []
    assert validate_file(scn_dir / "landscape_meta.json") == []
    assert validate_file(scn_dir / "Weather.npz") == []
    assert validate_file(scn_dir / "Scenario.json") == []
    assert validate_file(scn_dir / "Observation.json") == []
    assert validate_file(scn_dir / "ArrivalFields.npz") == []
    run_entry = manifest["runs"][0]
    assert validate_file(out_dir / run_entry["trace_path"]) == []
    assert validate_file(out_dir / run_entry["metrics_path"]) == []


def test_controllable_effect_size_direction() -> None:
    cfg = {"rows": 16, "cols": 16, "cell_m": 40.0, "dt_min": 5.0, "t_steps": 14}
    base = simulate_mock_run("scn_fx", "B0", seed=123, grid=cfg, effect_size=0.0)
    strong = simulate_mock_run("scn_fx", "O-full", seed=123, grid=cfg, effect_size=0.45)
    assert strong["metrics"]["J"] < base["metrics"]["J"]
    assert strong["metrics"]["burned_ha"] <= base["metrics"]["burned_ha"]
    assert len(DEFAULT_STRATEGIES) == 9
