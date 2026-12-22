"""S9: Config-only twist drill runner comparing run_hash against golden hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from witness_platform.contracts.validators import validate_observation
from witness_platform.mocks.mock_runs import simulate_mock_run

TWIST_SCENARIOS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "new_schema": {"extra_field": "sensor_calibration_v2"},
    "fewer_units": {"n_units": 2},
    "blocked_roads": {"blocked_roads": True},
    "wind_shift": {"wind_from_deg": 325.0, "wind_speed_ms": 10.5},
    "partial_observability": {"obs_delay_min": 20.0},
    "new_objective_weights": {"objective_weights": {"w_burned_ha": 2.5, "w_assets_lost": 12.0}},
}


def run_twist_drills(
    grid: Mapping[str, Any] | None = None,
    seed: int = 2026,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    g = dict(grid or {"rows": 16, "cols": 20, "cell_m": 45.0, "dt_min": 5.0, "t_steps": 14})
    report: dict[str, Any] = {"provenance": "simulated", "grid": g, "seed": seed, "drills": {}}

    for name, cfg in TWIST_SCENARIOS.items():
        sim_kwargs = {
            k: v
            for k, v in cfg.items()
            if k in ("n_units", "blocked_roads", "wind_from_deg", "wind_speed_ms", "obs_delay_min")
        }
        # Shared scenario_id preserves true counterfactual CRN across all twists
        res = simulate_mock_run(scenario_id="twist_base", strategy="O-full", seed=seed, grid=g, **sim_kwargs)
        metrics = dict(res["metrics"])
        obs = json.loads(json.dumps(res["observation"]))

        if name == "new_schema":
            obs["extra_meta_v2"] = {"note": cfg["extra_field"]}
            assert validate_observation(obs) == [], "Observation schema must allow forward-compatible extra fields"
        if name == "partial_observability":
            # Mask half of cells strictly as unobserved (mask=0, values=null)
            for r in range(len(obs["mask"])):
                for c in range(0, len(obs["mask"][r]), 2):
                    obs["mask"][r][c] = 0
                    obs["values"][r][c] = None
                    obs["quality"][r][c] = 0.0
            assert validate_observation(obs) == []
        if name == "new_objective_weights":
            base_w = res["bundle"]["scenario"]["config"]["objective"]
            w = {**base_w, **cfg["objective_weights"]}
            metrics["J"] = round(
                w["w_burned_ha"] * metrics["burned_ha"]
                + w["w_assets_lost"] * metrics["assets_lost"]
                + w["w_water"] * metrics["water_units"]
                + w["w_line_cells"] * metrics["line_cells"]
                + w["w_travel_km"] * metrics["travel_km"],
                6,
            )

        digest = hashlib.sha256(
            json.dumps({"run_hash": metrics["run_hash"], "J": metrics["J"]}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        report["drills"][name] = {
            "config": cfg,
            "run_hash": metrics["run_hash"],
            "J": metrics["J"],
            "golden_digest": digest,
            "unobserved_cells": sum(1 for row in obs["mask"] for v in row if v == 0),
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "twist_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def compare_golden(report: Mapping[str, Any], golden_path: Path) -> list[str]:
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    diffs: list[str] = []
    golden_drills = golden.get("drills", {})
    report_drills = report.get("drills", {})
    for name, info in golden_drills.items():
        if name not in report_drills:
            diffs.append(f"missing drill '{name}'")
            continue
        got = report_drills[name]["golden_digest"]
        exp = info["golden_digest"]
        if got != exp:
            diffs.append(f"drill '{name}' digest mismatch: got={got} expected={exp}")
    for name in sorted(set(report_drills.keys()) - set(golden_drills.keys())):
        diffs.append(f"extra unexpected drill '{name}'")
    return diffs
