"""S9: Policy tuning harness using CMA-ES (if installed) or scipy Differential Evolution fallback.

Enforces strictly disjoint tuning vs. held-out evaluation seed lists and freezes
`configs/tuned_policy.yaml` with full provenance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import differential_evolution

from .config import CONFIGS_DIR, load_scenario
from .policy import WitnessPolicy
from .provenance import config_hash, make_provenance
from .simulator import run_episode

TUNING_SEEDS: list[int] = [1001, 1002, 1003, 1004]
EVAL_SEEDS: list[int] = [9001, 9002, 9003, 9004]

# 7 tunable policy parameters: (name, low, high)
PARAM_SPACE: list[tuple[str, float, float]] = [
    ("cvar_weight", 0.5, 2.5),
    ("safety_margin_fraction", 0.05, 0.35),
    ("dual_price_weight", 0.0, 2.0),
    ("observe_regret_threshold", 0.05, 0.40),
    ("head_attack_bias", 0.5, 3.0),
    ("asset_priority_weight", 0.5, 4.0),
    ("byram_buffer_fraction", 0.0, 0.25),
]


def assert_seeds_disjoint(tuning_seeds: list[int], eval_seeds: list[int]) -> None:
    if not tuning_seeds or not eval_seeds:
        raise ValueError("tuning_seeds and eval_seeds must both be non-empty")
    overlap = sorted(set(tuning_seeds).intersection(set(eval_seeds)))
    if overlap:
        raise ValueError(f"Seed leakage detected! Overlapping tuning/eval seeds: {overlap}")


def vector_to_params(vec: list[float] | np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for (name, lo, hi), val in zip(PARAM_SPACE, vec):
        out[name] = float(np.clip(val, lo, hi))
    out["replan_cooldown_steps"] = 2.0
    return out


def evaluate_params_on_seeds(
    cfg: dict[str, Any],
    params: dict[str, float],
    seeds: list[int],
    *,
    ensemble_size: int = 4,
) -> dict[str, Any]:
    """Evaluate a parameter dict deterministically across `seeds`."""
    losses: list[float] = []
    burned_list: list[int] = []
    assets_lost_list: list[float] = []
    for s in seeds:
        policy = WitnessPolicy(
            name="WITNESS_tune_eval",
            params=params,
            use_dual_prices=True,
            use_observe=True,
            use_cvar=True,
            ensemble_size=ensemble_size,
        )
        res = run_episode(cfg, seed=int(s), policy=policy)
        m = res.metrics["metrics"]
        burned = int(m["burned_cells"])
        a_lost = float(m["asset_value_lost"])
        # Composite loss: prioritize protecting assets, then minimize burned area
        loss = 5.0 * a_lost + 1.0 * burned
        losses.append(float(loss))
        burned_list.append(burned)
        assets_lost_list.append(a_lost)
    return {
        "seeds": [int(s) for s in seeds],
        "mean_loss": float(np.mean(losses)),
        "mean_burned_cells": float(np.mean(burned_list)),
        "mean_asset_value_lost": float(np.mean(assets_lost_list)),
        "per_seed_loss": {str(s): float(l) for s, l in zip(seeds, losses)},
    }


def run_tuning(
    *,
    scenario_path: Path | None = None,
    tuning_seeds: list[int] | None = None,
    eval_seeds: list[int] | None = None,
    maxiter: int = 3,
    popsize: int = 2,
    optimizer_seed: int = 777,
    ensemble_size: int = 3,
    out_policy_yaml: Path | None = None,
    out_tuning_log: Path | None = None,
    out_eval_summary: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic policy tuning on `tuning_seeds` and evaluate on disjoint `eval_seeds`."""
    t_seeds = list(tuning_seeds if tuning_seeds is not None else TUNING_SEEDS)
    e_seeds = list(eval_seeds if eval_seeds is not None else EVAL_SEEDS)
    assert_seeds_disjoint(t_seeds, e_seeds)

    cfg = load_scenario(scenario_path if scenario_path is not None else CONFIGS_DIR / "scenario_small.yaml")
    m3_root = Path(__file__).resolve().parents[1]
    history: list[dict[str, Any]] = []
    eval_counter = {"n": 0}

    def objective(vec: np.ndarray) -> float:
        params = vector_to_params(vec)
        ev = evaluate_params_on_seeds(cfg, params, t_seeds, ensemble_size=ensemble_size)
        eval_counter["n"] += 1
        history.append(
            {
                "eval_idx": eval_counter["n"],
                "seeds_used": list(t_seeds),
                "mean_loss": ev["mean_loss"],
                "mean_burned_cells": ev["mean_burned_cells"],
                "mean_asset_value_lost": ev["mean_asset_value_lost"],
                "params": params,
            }
        )
        return ev["mean_loss"]

    bounds = [(lo, hi) for _, lo, hi in PARAM_SPACE]
    method_used = "scipy_differential_evolution"

    try:
        import cma  # type: ignore  # pragma: no cover

        x0 = [0.5 * (lo + hi) for lo, hi in bounds]
        stds = [max(1e-6, 0.25 * (hi - lo)) for lo, hi in bounds]
        es = cma.CMAEvolutionStrategy(
            x0,
            1.0,
            {
                "seed": optimizer_seed,
                "maxiter": maxiter,
                "popsize": max(4, popsize * len(PARAM_SPACE)),
                "CMA_stds": stds,
                "bounds": [[lo for lo, _ in bounds], [hi for _, hi in bounds]],
                "verbose": -9,
            },
        )
        while not es.stop():
            xs = es.ask()
            es.tell(xs, [objective(np.asarray(x)) for x in xs])
        best_vec = np.asarray(es.result.xbest, dtype=np.float64)
        best_loss = float(es.result.fbest)
        method_used = "cma_es"
    except ImportError:
        res = differential_evolution(
            objective,
            bounds=bounds,
            seed=int(optimizer_seed),
            maxiter=int(maxiter),
            popsize=int(popsize),
            polish=False,
            updating="immediate",
            workers=1,
        )
        best_vec = res.x
        best_loss = float(res.fun)

    best_params = vector_to_params(best_vec)

    # Disjoint held-out evaluation (ONLY after tuning finishes!)
    eval_res = evaluate_params_on_seeds(cfg, best_params, e_seeds, ensemble_size=ensemble_size)
    cfg_digest = config_hash(cfg)

    tuned_yaml_payload = {
        "provenance": make_provenance(
            data_tag="simulated",
            source=f"witness_m3.tuning:{method_used}",
            generator="m3-decision/witness_m3/tuning.py",
            seed=optimizer_seed,
            cfg_hash=cfg_digest,
            notes=[
                "[ASSUMPTION] Frozen policy tuned against StubEngine only; re-tune on M2 engine at integration."
            ],
        ),
        "optimizer": method_used,
        "scenario_id": str(cfg.get("scenario_id", "unnamed")),
        "ensemble_size": int(ensemble_size),
        "tuning_seeds": t_seeds,
        "eval_seeds_disjoint": e_seeds,
        "toggles": {
            "use_dual_prices": True,
            "use_observe": True,
            "use_cvar": True,
        },
        "params": best_params,
        "tuning_best_mean_loss": best_loss,
        "held_out_eval_mean_loss": eval_res["mean_loss"],
    }

    tuning_log_payload = {
        "provenance": tuned_yaml_payload["provenance"],
        "optimizer": method_used,
        "scenario_id": str(cfg.get("scenario_id", "unnamed")),
        "ensemble_size": int(ensemble_size),
        "tuning_seeds": t_seeds,
        "eval_seeds_reserved": e_seeds,
        "n_evaluations": len(history),
        "best_mean_loss": best_loss,
        "best_params": best_params,
        "history": history,
    }

    eval_summary_payload = {
        "provenance": make_provenance(
            data_tag="simulated",
            source="witness_m3.tuning:held_out_eval",
            generator="m3-decision/witness_m3/tuning.py",
            seed=optimizer_seed,
            cfg_hash=cfg_digest,
        ),
        "tuning_seeds": t_seeds,
        "eval_seeds": e_seeds,
        "results": eval_res,
    }

    p_yaml = out_policy_yaml or (m3_root / "configs" / "tuned_policy.yaml")
    p_log = out_tuning_log or (m3_root / "results" / "tuning_log.json")
    p_eval = out_eval_summary or (m3_root / "results" / "eval_summary.json")

    p_yaml.parent.mkdir(parents=True, exist_ok=True)
    p_log.parent.mkdir(parents=True, exist_ok=True)
    p_eval.parent.mkdir(parents=True, exist_ok=True)

    p_yaml.write_text(yaml.safe_dump(tuned_yaml_payload, sort_keys=True), encoding="utf-8")
    p_log.write_text(json.dumps(tuning_log_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    p_eval.write_text(json.dumps(eval_summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "optimizer": method_used,
        "tuned_policy": tuned_yaml_payload,
        "tuning_log": tuning_log_payload,
        "eval_summary": eval_summary_payload,
    }
