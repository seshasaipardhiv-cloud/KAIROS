"""S5 experiment engines: ablation, robustness, LOO credit, optimism gap, robustness map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from witness_platform.eval.harness import _bootstrap_mean_ci
from witness_platform.mocks.mock_runs import STRATEGY_EFFECT_DEFAULTS, simulate_mock_run

ABLATION_LADDER: list[dict[str, Any]] = [
    {"rung": 1, "strategy": "B0", "description": "Do-nothing / passive baseline"},
    {"rung": 2, "strategy": "B1", "description": "Static pre-positioned dispatch"},
    {"rung": 3, "strategy": "B2", "description": "Nearest-front heuristic"},
    {"rung": 4, "strategy": "O1", "description": "+ deterministic spread forecast"},
    {"rung": 5, "strategy": "O2", "description": "+ posterior arrival fields"},
    {"rung": 6, "strategy": "O3", "description": "+ risk-aware resource allocation"},
    {"rung": 7, "strategy": "O4", "description": "+ observation scheduling (VOI)"},
    {"rung": 8, "strategy": "O5", "description": "+ trust-weighted suppression"},
    {"rung": 9, "strategy": "O-full", "description": "Full closed-loop WITNESS policy"},
]

ROBUSTNESS_CONDITIONS: dict[str, dict[str, Any]] = {
    "wind_shift": {"wind_from_deg": 315.0, "wind_speed_ms": 9.5},
    "fewer_units": {"n_units": 2},
    "multi_ignition": {"n_ignitions": 3},
    "drought": {"m_dead_scale": 0.45},
    "blocked_roads": {"blocked_roads": True},
    "night_moisture": {"m_dead_scale": 1.65, "wind_speed_ms": 4.0},
    "spotting_on": {"spotting": True, "wind_speed_ms": 9.0},
    "spotting_off": {"spotting": False, "wind_speed_ms": 9.0},
}


def run_ablation_ladder(
    n_scenarios: int = 8,
    seeds: Sequence[int] = (101, 102),
    grid: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prev_mean: float | None = None
    for entry in ABLATION_LADDER:
        strat = entry["strategy"]
        scn_means = []
        for s in range(n_scenarios):
            scn_id = f"abl_{s + 1:03d}"
            vals = [simulate_mock_run(scn_id, strat, int(sd), grid=grid)["metrics"]["J"] for sd in seeds]
            scn_means.append(float(np.mean(vals)))
        mean_j = float(np.mean(scn_means))
        step_delta = 0.0 if prev_mean is None else mean_j - prev_mean
        prev_mean = mean_j
        rows.append(
            {
                "rung": entry["rung"],
                "strategy": strat,
                "description": entry["description"],
                "effect_size_mock": STRATEGY_EFFECT_DEFAULTS[strat],
                "mean_J": round(mean_j, 6),
                "step_delta_J": round(step_delta, 6),
            }
        )
    return rows


def run_robustness_suite(
    n_scenarios: int = 6,
    seeds: Sequence[int] = (101, 102),
    grid: Mapping[str, Any] | None = None,
    baseline: str = "B0",
    candidate: str = "O-full",
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for cond_name, params in ROBUSTNESS_CONDITIONS.items():
        base_scn = []
        cand_scn = []
        for s in range(n_scenarios):
            scn_id = f"rob_{cond_name}_{s + 1:03d}"
            b_vals = [simulate_mock_run(scn_id, baseline, int(sd), grid=grid, **params)["metrics"]["J"] for sd in seeds]
            c_vals = [simulate_mock_run(scn_id, candidate, int(sd), grid=grid, **params)["metrics"]["J"] for sd in seeds]
            base_scn.append(float(np.mean(b_vals)))
            cand_scn.append(float(np.mean(c_vals)))
        diffs = np.asarray(cand_scn) - np.asarray(base_scn)
        lo, hi = _bootstrap_mean_ci(diffs, n_boot=500, seed=19)
        results[cond_name] = {
            "params": params,
            "baseline_mean_J": round(float(np.mean(base_scn)), 6),
            "candidate_mean_J": round(float(np.mean(cand_scn)), 6),
            "mean_delta_J": round(float(np.mean(diffs)), 6),
            "ci95_low": round(lo, 6),
            "ci95_high": round(hi, 6),
        }
    return results


def run_loo_unit_credit(
    n_units: int = 4,
    n_scenarios: int = 6,
    seeds: Sequence[int] = (101, 102),
    grid: Mapping[str, Any] | None = None,
    n_boot: int = 500,
) -> list[dict[str, Any]]:
    """Leave-one-unit-out marginal credit (J_without_unit - J_full; positive = unit helps)."""
    out: list[dict[str, Any]] = []
    full_eff = STRATEGY_EFFECT_DEFAULTS["O-full"]
    for u in range(n_units):
        # Heterogeneous mock unit contributions so credit profile is informative
        unit_weight = 0.16 + 0.05 * u
        reduced_eff = max(0.0, full_eff * (1.0 - unit_weight))
        credits = []
        for s in range(n_scenarios):
            scn_id = f"loo_{s + 1:03d}"
            full_vals = [
                simulate_mock_run(scn_id, "O-full", int(sd), grid=grid, n_units=n_units, effect_size=full_eff)["metrics"]["J"]
                for sd in seeds
            ]
            drop_vals = [
                simulate_mock_run(
                    scn_id,
                    f"O-full-drop-u{u}",
                    int(sd),
                    grid=grid,
                    n_units=max(1, n_units - 1),
                    effect_size=reduced_eff,
                )["metrics"]["J"]
                for sd in seeds
            ]
            credits.append(float(np.mean(drop_vals) - np.mean(full_vals)))
        arr = np.asarray(credits, dtype=np.float64)
        lo, hi = _bootstrap_mean_ci(arr, n_boot=n_boot, seed=31 + u)
        out.append(
            {
                "unit_id": u,
                "role": "air" if u == n_units - 1 else "crew",
                "mean_credit": round(float(np.mean(arr)), 6),
                "ci95_low": round(lo, 6),
                "ci95_high": round(hi, 6),
                "method": "mock_weight_proxy",
            }
        )
    return out


def run_optimism_gap(
    n_scenarios: int = 8,
    seeds: Sequence[int] = (101, 102),
    grid: Mapping[str, Any] | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Counterfactual optimism gap: equal base policy with obs_delay_min=10 vs 0 (mock proxy)."""
    base_eff = STRATEGY_EFFECT_DEFAULTS["O-full"]
    gaps = []
    truth_vals_all = []
    post_vals_all = []
    for s in range(n_scenarios):
        scn_id = f"opt_{s + 1:03d}"
        t_vals = [
            simulate_mock_run(
                scn_id, "O-full-zero-delay", int(sd), grid=grid, effect_size=base_eff, obs_delay_min=0.0
            )["metrics"]["J"]
            for sd in seeds
        ]
        p_vals = [
            simulate_mock_run(
                scn_id, "O-full", int(sd), grid=grid, effect_size=base_eff, obs_delay_min=10.0
            )["metrics"]["J"]
            for sd in seeds
        ]
        truth_vals_all.append(float(np.mean(t_vals)))
        post_vals_all.append(float(np.mean(p_vals)))
        gaps.append(float(np.mean(p_vals) - np.mean(t_vals)))
    arr = np.asarray(gaps, dtype=np.float64)
    lo, hi = _bootstrap_mean_ci(arr, n_boot=n_boot, seed=53)
    return {
        "definition": "J(O-full, obs_delay_min=10) - J(O-full, obs_delay_min=0) at equal base effect_size [mock proxy; lower J is better]",
        "method": "mock_delay_proxy",
        "plan_on_truth_mean_J": round(float(np.mean(truth_vals_all)), 6),
        "plan_on_posterior_mean_J": round(float(np.mean(post_vals_all)), 6),
        "mean_gap": round(float(np.mean(arr)), 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def run_robustness_map(
    spread_biases: Sequence[float] = (0.8, 1.0, 1.25),
    unit_effectiveness_vals: Sequence[float] = (0.6, 1.0, 1.3),
    obs_delays_min: Sequence[float] = (0.0, 10.0, 25.0),
    grid: Mapping[str, Any] | None = None,
    n_scenarios: int = 3,
    seeds: Sequence[int] = (101, 102),
    n_boot: int = 300,
) -> dict[str, Any]:
    """3D policy robustness map over (spread_bias x unit_effectiveness x obs_delay_min)."""
    cells: list[dict[str, Any]] = []
    for sb in spread_biases:
        for ue in unit_effectiveness_vals:
            for od in obs_delays_min:
                base_scn = []
                opt_scn = []
                for s in range(n_scenarios):
                    scn_id = f"rmap_{s + 1:03d}"
                    b_vals = [
                        simulate_mock_run(
                            scn_id, "B0", int(sd), grid=grid, spread_bias=sb, unit_effectiveness=ue, obs_delay_min=od
                        )["metrics"]["J"]
                        for sd in seeds
                    ]
                    o_vals = [
                        simulate_mock_run(
                            scn_id, "O-full", int(sd), grid=grid, spread_bias=sb, unit_effectiveness=ue, obs_delay_min=od
                        )["metrics"]["J"]
                        for sd in seeds
                    ]
                    base_scn.append(float(np.mean(b_vals)))
                    opt_scn.append(float(np.mean(o_vals)))
                diffs = np.asarray(opt_scn, dtype=np.float64) - np.asarray(base_scn, dtype=np.float64)
                lo, hi = _bootstrap_mean_ci(diffs, n_boot=n_boot, seed=71)
                base_mean = float(np.mean(base_scn))
                opt_mean = float(np.mean(opt_scn))
                cells.append(
                    {
                        "spread_bias": float(sb),
                        "unit_effectiveness": float(ue),
                        "obs_delay_min": float(od),
                        "n_scenarios": int(n_scenarios),
                        "baseline_J": round(base_mean, 6),
                        "candidate_J": round(opt_mean, 6),
                        "delta_J": round(float(np.mean(diffs)), 6),
                        "ci95_low": round(lo, 6),
                        "ci95_high": round(hi, 6),
                    }
                )
    return {
        "axes": {
            "spread_bias": [float(x) for x in spread_biases],
            "unit_effectiveness": [float(x) for x in unit_effectiveness_vals],
            "obs_delay_min": [float(x) for x in obs_delays_min],
        },
        "n_scenarios": int(n_scenarios),
        "seeds": [int(s) for s in seeds],
        "cells": cells,
    }


def run_all_experiments(
    n_scenarios: int = 8,
    seeds: Sequence[int] = (101, 102),
    grid: Mapping[str, Any] | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    # [ASSUMPTION: default mock grid when caller omits grid config]
    resolved_grid = dict(grid or {"rows": 20, "cols": 26, "cell_m": 45.0, "dt_min": 5.0, "t_steps": 18})
    return {
        "provenance": "simulated",
        "grid": resolved_grid,
        "ablation_ladder": run_ablation_ladder(n_scenarios=n_scenarios, seeds=seeds, grid=resolved_grid),
        "robustness_suite": run_robustness_suite(n_scenarios=n_scenarios, seeds=seeds, grid=resolved_grid),
        "loo_unit_credit": run_loo_unit_credit(n_scenarios=n_scenarios, seeds=seeds, grid=resolved_grid, n_boot=n_boot),
        "optimism_gap": run_optimism_gap(n_scenarios=n_scenarios, seeds=seeds, grid=resolved_grid, n_boot=n_boot),
        "robustness_map": run_robustness_map(grid=resolved_grid, n_scenarios=min(n_scenarios, 3), seeds=seeds, n_boot=n_boot),
    }


def write_experiments_outputs(payload: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / "experiments.json"
    md_path = dest / "experiments.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# S5 Experiments Summary (SIMULATED MOCK DATA)",
        "",
        "> **Provenance:** `simulated`",
        "",
        "## Nine-Rung Ablation Ladder",
        "",
        "| Rung | Strategy | Description | Mean J | Step Δ J |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for r in payload["ablation_ladder"]:
        lines.append(f"| {r['rung']} | `{r['strategy']}` | {r['description']} | {r['mean_J']:.3f} | {r['step_delta_J']:.3f} |")

    lines.extend(["", "## Robustness Suite (O-full vs B0)", "", "| Condition | Baseline J | O-full J | Mean Δ J | 95% CI |", "| --- | ---: | ---: | ---: | --- |"])
    for cond, info in payload["robustness_suite"].items():
        lines.append(
            f"| `{cond}` | {info['baseline_mean_J']:.3f} | {info['candidate_mean_J']:.3f} | "
            f"{info['mean_delta_J']:.3f} | [{info['ci95_low']:.3f}, {info['ci95_high']:.3f}] |"
        )

    lines.extend(["", "## Leave-One-Unit-Out Credit (Mock Weight Proxy)", "", "> Note: `method=mock_weight_proxy` applies synthetic per-unit effectiveness weights pending M2/M3 integration.", "", "| Unit | Role | Mean Credit (J) | 95% CI |", "| ---: | --- | ---: | --- |"])
    for u in payload["loo_unit_credit"]:
        lines.append(f"| {u['unit_id']} | {u['role']} | {u['mean_credit']:.3f} | [{u['ci95_low']:.3f}, {u['ci95_high']:.3f}] |")

    og = payload["optimism_gap"]
    rm = payload["robustness_map"]
    lines.extend(
        [
            "",
            "## Optimism Gap (Mock Delay Proxy)",
            "",
            f"> Definition: {og.get('definition', '')}",
            f"- Zero-delay mean J: `{og['plan_on_truth_mean_J']:.3f}`",
            f"- Delayed-observation mean J: `{og['plan_on_posterior_mean_J']:.3f}`",
            f"- Mean optimism gap: `{og['mean_gap']:.3f}` (95% CI `[{og['ci95_low']:.3f}, {og['ci95_high']:.3f}]`)",
            "",
            f"## Robustness Map Cells: `{len(rm['cells'])}` combinations (`n_scenarios={rm.get('n_scenarios', 'N/A')}`, `seeds={rm.get('seeds', [])}`)",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"experiments_json": json_path, "experiments_md": md_path}
