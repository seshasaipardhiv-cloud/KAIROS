"""Feature 2: Counterfactual unit-credit attribution (LOO + exact Shapley <= 8 units).

Extends the mock-only LOO pattern in m4-platform/witness_platform/experiments/suites.py
to accept any real deterministic evaluator fn(active_unit_ids, seed) -> float (loss J,
lower is better). Uses Common Random Numbers (CRN) across all coalitions.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

MAX_EXACT_SHAPLEY_UNITS = 8

CoalitionEvalFn = Callable[[tuple[int, ...], int], float]


def _bootstrap_ci(values: np.ndarray, n_boot: int = 500, seed: int = 41) -> tuple[float, float]:
    if values.size == 0:
        return (0.0, 0.0)
    if values.size == 1:
        v = float(values[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def compute_unit_credit(
    unit_ids: Sequence[int],
    seeds: Sequence[int],
    eval_fn: CoalitionEvalFn,
    *,
    method: str = "auto",
    n_boot: int = 500,
    boot_seed: int = 41,
) -> dict[str, Any]:
    """Compute marginal unit credit (positive = unit reduces loss J).

    - method='loo': Leave-one-out credit J(N \\ {i}) - J(N).
    - method='shapley': Exact Shapley values over all 2^n coalitions (requires n <= 8).
    - method='auto': Exact Shapley when n <= 8, else explicitly labelled LOO fallback.
    """
    units = tuple(sorted(int(u) for u in unit_ids))
    n = len(units)
    if n == 0:
        raise ValueError("unit_ids must be non-empty")
    if len(set(units)) != n:
        raise ValueError("unit_ids must be unique")
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    m = method.lower()
    if m == "auto":
        m = "shapley" if n <= MAX_EXACT_SHAPLEY_UNITS else "loo"
    if m == "shapley" and n > MAX_EXACT_SHAPLEY_UNITS:
        raise ValueError(
            f"Exact Shapley requires n_units <= {MAX_EXACT_SHAPLEY_UNITS}, got {n}; use method='loo'"
        )
    if m not in ("loo", "shapley"):
        raise ValueError(f"Unknown method '{method}'")

    t0 = time.perf_counter()
    cache: dict[tuple[tuple[int, ...], int], float] = {}

    def v_eval(coalition: tuple[int, ...], sd: int) -> float:
        key = (coalition, sd)
        if key not in cache:
            cache[key] = float(eval_fn(coalition, sd))
        return cache[key]

    credits_by_unit: dict[int, list[float]] = {u: [] for u in units}
    total_gain_per_seed: list[float] = []

    if m == "loo":
        for sd in seed_list:
            j_full = v_eval(units, sd)
            j_empty = v_eval((), sd)
            total_gain_per_seed.append(j_empty - j_full)
            for u in units:
                minus_u = tuple(x for x in units if x != u)
                j_wo = v_eval(minus_u, sd)
                credits_by_unit[u].append(j_wo - j_full)
        exact_shapley = False
        label = "leave_one_out" if method.lower() == "loo" or n <= MAX_EXACT_SHAPLEY_UNITS else "leave_one_out_fallback_gt8_units"
    else:
        fact = [math.factorial(k) for k in range(n + 1)]
        denom = float(fact[n])
        for sd in seed_list:
            # Evaluate every subset once per seed (CRN).
            vals: dict[tuple[int, ...], float] = {}
            for r in range(n + 1):
                for sub in itertools.combinations(units, r):
                    vals[sub] = v_eval(sub, sd)
            total_gain_per_seed.append(vals[()] - vals[units])
            for u in units:
                phi = 0.0
                others = [x for x in units if x != u]
                for r in range(n):
                    w = (fact[r] * fact[n - r - 1]) / denom
                    for sub in itertools.combinations(others, r):
                        with_u = tuple(sorted(sub + (u,)))
                        # Loss reduction when adding u to sub: J(sub) - J(sub U {u})
                        phi += w * (vals[sub] - vals[with_u])
                credits_by_unit[u].append(phi)
        exact_shapley = True
        label = "exact_shapley"

    elapsed_s = time.perf_counter() - t0
    rows = []
    for idx, u in enumerate(units):
        arr = np.asarray(credits_by_unit[u], dtype=np.float64)
        lo, hi = _bootstrap_ci(arr, n_boot=n_boot, seed=boot_seed + idx)
        rows.append(
            {
                "unit_id": u,
                "mean_credit": round(float(np.mean(arr)), 6),
                "ci95_low": round(lo, 6),
                "ci95_high": round(hi, 6),
            }
        )

    efficiency_residual = None
    if exact_shapley:
        sum_phi = sum(float(np.mean(credits_by_unit[u])) for u in units)
        mean_gain = float(np.mean(total_gain_per_seed))
        efficiency_residual = round(abs(sum_phi - mean_gain), 9)

    return {
        "method": label,
        "exact_shapley": exact_shapley,
        "n_units": n,
        "n_seeds": len(seed_list),
        "n_coalition_evals": len(cache),
        "wall_time_s": round(elapsed_s, 4),
        "common_random_numbers": True,
        "mean_total_gain": round(float(np.mean(total_gain_per_seed)), 6),
        "efficiency_residual": efficiency_residual,
        "units": rows,
    }
