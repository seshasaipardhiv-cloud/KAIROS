"""Feature 4: Paired-CRN tornado sensitivity analysis on real config fields.

Required minimum perturbations:
- Spread parameter: +/- 20%
- Observation latency: +5 minutes
- Unit speed: +/- 10%
- Wind speed: +/- 10%

Never mutates the caller's baseline config dictionary.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

STANDARD_PERTURBATIONS: tuple[dict[str, Any], ...] = (
    {"name": "spread_-20pct", "group": "spread_mult", "field": "spread_mult", "mode": "mul", "value": 0.80},
    {"name": "spread_+20pct", "group": "spread_mult", "field": "spread_mult", "mode": "mul", "value": 1.20},
    {"name": "obs_latency_+5min", "group": "obs_latency_min", "field": "obs_latency_min", "mode": "add", "value": 5.0},
    {"name": "unit_speed_-10pct", "group": "unit_speed", "field": "unit_speed", "mode": "mul", "value": 0.90},
    {"name": "unit_speed_+10pct", "group": "unit_speed", "field": "unit_speed", "mode": "mul", "value": 1.10},
    {"name": "wind_-10pct", "group": "wind_speed_ms", "field": "wind_speed_ms", "mode": "mul", "value": 0.90},
    {"name": "wind_+10pct", "group": "wind_speed_ms", "field": "wind_speed_ms", "mode": "mul", "value": 1.10},
)


def apply_perturbation(base_cfg: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep-copied config with one real field perturbed."""
    cfg = copy.deepcopy(dict(base_cfg))
    field = str(spec["field"])
    if field not in cfg:
        raise KeyError(f"Sensitivity field '{field}' missing from config (refusing pretend control)")
    val = float(cfg[field])
    if spec["mode"] == "mul":
        cfg[field] = val * float(spec["value"])
    elif spec["mode"] == "add":
        cfg[field] = val + float(spec["value"])
    else:
        raise ValueError(f"Unsupported perturbation mode '{spec['mode']}'")
    return cfg


def run_sensitivity_analysis(
    base_cfg: Mapping[str, Any],
    seeds: Sequence[int],
    eval_fn: Callable[[dict[str, Any], int], Mapping[str, Any]],
    *,
    perturbations: Sequence[Mapping[str, Any]] = STANDARD_PERTURBATIONS,
    plot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate paired CRN perturbations against baseline config.

    eval_fn(cfg, seed) must return a dict containing 'J', and optionally
    'ha_lost', 'feasible', 'reachable_frac'.
    """
    snapshot = copy.deepcopy(dict(base_cfg))
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    base_runs = [dict(eval_fn(copy.deepcopy(snapshot), sd)) for sd in seed_list]
    base_j = np.array([float(r["J"]) for r in base_runs], dtype=np.float64)
    base_ha = np.array([float(r.get("ha_lost", np.nan)) for r in base_runs], dtype=np.float64)
    base_feas = float(np.mean([bool(r.get("feasible", True)) for r in base_runs]))
    base_reach = np.array([float(r.get("reachable_frac", np.nan)) for r in base_runs], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for spec in perturbations:
        p_cfg = apply_perturbation(snapshot, spec)
        p_runs = [dict(eval_fn(copy.deepcopy(p_cfg), sd)) for sd in seed_list]
        p_j = np.array([float(r["J"]) for r in p_runs], dtype=np.float64)
        p_ha = np.array([float(r.get("ha_lost", np.nan)) for r in p_runs], dtype=np.float64)
        p_feas = float(np.mean([bool(r.get("feasible", True)) for r in p_runs]))
        p_reach = np.array([float(r.get("reachable_frac", np.nan)) for r in p_runs], dtype=np.float64)

        dj = p_j - base_j
        dha = p_ha - base_ha
        dreach = p_reach - base_reach
        rows.append(
            {
                "name": str(spec["name"]),
                "group": str(spec["group"]),
                "field": str(spec["field"]),
                "delta_J_mean": round(float(np.mean(dj)), 6),
                "delta_J_std": round(float(np.std(dj, ddof=1)) if dj.size > 1 else 0.0, 6),
                "delta_ha_mean": round(float(np.nanmean(dha)), 6) if np.any(np.isfinite(dha)) else None,
                "feasibility_rate": round(p_feas, 4),
                "feasibility_delta": round(p_feas - base_feas, 4),
                "reachable_frac_delta": round(float(np.nanmean(dreach)), 4) if np.any(np.isfinite(dreach)) else None,
            }
        )

    # Confirm baseline config was never mutated
    assert dict(base_cfg) == snapshot, "Baseline configuration was mutated!"
    rows_sorted = sorted(rows, key=lambda r: abs(r["delta_J_mean"]), reverse=True)

    if plot_path is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        names = [r["name"] for r in reversed(rows_sorted)]
        vals = [r["delta_J_mean"] for r in reversed(rows_sorted)]
        colors = ["#d9534f" if v > 0 else "#2a9d8f" for v in vals]
        ax.barh(names, vals, color=colors)
        ax.axvline(0.0, color="#333333", linewidth=1.0)
        ax.set_xlabel("Mean ΔJ vs baseline (lower is better)")
        ax.set_title("KAIROS Paired-CRN Tornado Sensitivity")
        fig.tight_layout()
        Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {
        "baseline_mean_J": round(float(np.mean(base_j)), 6),
        "baseline_feasibility_rate": round(base_feas, 4),
        "n_seeds": len(seed_list),
        "common_random_numbers": True,
        "dominant_driver": rows_sorted[0]["name"] if rows_sorted else None,
        "rows": rows_sorted,
    }
