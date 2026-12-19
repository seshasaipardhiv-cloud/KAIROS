from __future__ import annotations

import sys
from pathlib import Path

import pytest

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.eval.harness import (
    censoring_stats,
    evaluate_paired_runs,
    holm_correction,
    paired_runner,
    write_eval_outputs,
)
from witness_platform.mocks.mock_runs import simulate_mock_run


def test_paired_runner_identical_seed_identical_run_hash() -> None:
    cfg = {"rows": 12, "cols": 14, "cell_m": 40.0, "dt_min": 5.0, "t_steps": 10}
    m1 = paired_runner("O-full", "scn_a", 42, grid=cfg)
    m2 = paired_runner("O-full", "scn_a", 42, grid=cfg)
    assert m1["run_hash"] == m2["run_hash"]


def test_known_positive_effect_and_null_effect(tmp_path: Path) -> None:
    records = []
    # 12 scenarios, 2 seeds each.
    # O-good has a consistent -5.0 reduction in J vs B0.
    # O-null is identical to B0 (exact null effect).
    for s in range(12):
        scn = f"scn_{s:02d}"
        base_j = 20.0 + s * 1.5
        for sd in (1, 2):
            noise = 0.2 if sd == 1 else -0.2
            records.append(
                {
                    "scenario_id": scn,
                    "strategy": "B0",
                    "seed": sd,
                    "horizon_min": 100.0,
                    "metrics": {
                        "burned_ha": base_j * 0.5 + noise,
                        "t_contain_min": 60.0 if s % 3 != 0 else None,
                        "water_units": 1.0,
                        "line_cells": 2,
                        "travel_km": 0.5,
                        "assets_lost": 2.0,
                        "J": base_j + noise,
                        "run_hash": "a" * 64,
                    },
                }
            )
            records.append(
                {
                    "scenario_id": scn,
                    "strategy": "O-good",
                    "seed": sd,
                    "horizon_min": 100.0,
                    "metrics": {
                        "burned_ha": base_j * 0.5 - 2.5 + noise,
                        "t_contain_min": 40.0 if s % 4 != 0 else None,
                        "water_units": 2.0,
                        "line_cells": 6,
                        "travel_km": 1.1,
                        "assets_lost": 1.0,
                        "J": base_j - 5.0 + noise,
                        "run_hash": "b" * 64,
                    },
                }
            )
            records.append(
                {
                    "scenario_id": scn,
                    "strategy": "O-null",
                    "seed": sd,
                    "horizon_min": 100.0,
                    "metrics": {
                        "burned_ha": base_j * 0.5 + noise,
                        "t_contain_min": 60.0 if s % 3 != 0 else None,
                        "water_units": 1.0,
                        "line_cells": 2,
                        "travel_km": 0.5,
                        "assets_lost": 2.0,
                        "J": base_j + noise,
                        "run_hash": "a" * 64,
                    },
                }
            )

    report = evaluate_paired_runs(records, baseline="B0", metric="J", n_boot=1000, seed=7)
    deltas = {d["strategy"]: d for d in report["deltas"]}

    # Known effect: delta (strategy - baseline) = -5.0, CI tightly around -5.0, significant
    good = deltas["O-good"]
    assert good["mean_delta"] == pytest.approx(-5.0, abs=1e-6)
    assert good["ci95_low"] < 0.0 and good["ci95_high"] < 0.0
    assert good["p_holm"] < 0.05

    # Null effect: delta = 0, NOT significant
    null = deltas["O-null"]
    assert null["mean_delta"] == pytest.approx(0.0, abs=1e-6)
    assert null["p_holm"] >= 0.05
    assert null["ci95_low"] <= 0.0 <= null["ci95_high"]

    paths = write_eval_outputs(report, tmp_path / "eval_out")
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0


def test_holm_and_censoring_stats() -> None:
    adj = holm_correction([0.01, 0.04, 0.03, 0.5])
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.5)

    c = censoring_stats([20.0, None, 40.0, None], horizon_min=100.0)
    assert c["n"] == 4
    assert c["censoring_rate"] == pytest.approx(0.5)
    assert c["fraction_contained"] == pytest.approx(0.5)
    assert c["restricted_mean_min"] == pytest.approx((20.0 + 100.0 + 40.0 + 100.0) / 4.0)
