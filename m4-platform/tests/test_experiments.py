from __future__ import annotations

import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.experiments.suites import (
    ABLATION_LADDER,
    ROBUSTNESS_CONDITIONS,
    run_all_experiments,
)


def test_experiments_suite_structure_and_determinism() -> None:
    cfg = {"rows": 12, "cols": 14, "cell_m": 45.0, "dt_min": 5.0, "t_steps": 12}
    res = run_all_experiments(n_scenarios=4, seeds=(11, 13), grid=cfg, n_boot=300)

    assert len(ABLATION_LADDER) == 9
    assert len(res["ablation_ladder"]) == 9

    expected_conditions = {
        "wind_shift",
        "fewer_units",
        "multi_ignition",
        "drought",
        "blocked_roads",
        "night_moisture",
        "spotting_on",
        "spotting_off",
    }
    assert set(ROBUSTNESS_CONDITIONS.keys()) == expected_conditions
    assert set(res["robustness_suite"].keys()) == expected_conditions

    assert len(res["loo_unit_credit"]) >= 2
    for row in res["loo_unit_credit"]:
        assert row["ci95_low"] <= row["mean_credit"] <= row["ci95_high"]

    og = res["optimism_gap"]
    assert "mean_gap" in og and "ci95_low" in og and "ci95_high" in og
    assert og["ci95_low"] <= og["mean_gap"] <= og["ci95_high"]

    rm = res["robustness_map"]
    assert rm["n_scenarios"] == 3
    assert len(rm["cells"]) == (
        len(rm["axes"]["spread_bias"])
        * len(rm["axes"]["unit_effectiveness"])
        * len(rm["axes"]["obs_delay_min"])
    )
    for cell in rm["cells"]:
        assert cell["ci95_low"] <= cell["delta_J"] <= cell["ci95_high"]
