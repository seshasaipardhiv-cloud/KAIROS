"""Feature 5: Decision-unit Value of Information (VOI) with anti-leakage checks.

Measures operational value of an observation (available at simulated decision time t_dec)
vs running the same planner WITHOUT that observation on paired CRN scenarios.
KL divergence is supported strictly as a secondary diagnostic, never the headline metric.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _kl_bernoulli(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    qc = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0 - eps)
    kl = pc * np.log(pc / qc) + (1.0 - pc) * np.log((1.0 - pc) / (1.0 - qc))
    return float(np.mean(kl))


def evaluate_decision_voi(
    seeds: Sequence[int],
    *,
    decision_time_min: float,
    obs_available_time_fn: Callable[[int], float],
    plan_eval_fn: Callable[[int, bool], Mapping[str, Any]],
    obs_cost_J: float = 0.0,
    posterior_pair_fn: Callable[[int], tuple[np.ndarray, np.ndarray]] | None = None,
    n_boot: int = 500,
    boot_seed: int = 71,
) -> dict[str, Any]:
    """Compute operational VOI = J(no_obs) - J(with_obs) - obs_cost_J (positive = observation helps).

    Raises ValueError if any observation's acquisition+latency timestamp exceeds decision_time_min
    (preventing future-data leakage).
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    d_j_list: list[float] = []
    net_voi_list: list[float] = []
    ha_saved_list: list[float] = []
    regret_delta_list: list[float] = []
    feas_no_list: list[bool] = []
    feas_wi_list: list[bool] = []
    kl_list: list[float] = []
    compute_cost_ms: list[float] = []

    for sd in seed_list:
        t_avail = float(obs_available_time_fn(sd))
        if t_avail > float(decision_time_min) + 1e-9:
            raise ValueError(
                f"Future-data leakage: observation available at {t_avail:.2f} min > decision time {decision_time_min:.2f} min (seed={sd})"
            )

        res_no = dict(plan_eval_fn(sd, False))
        res_wi = dict(plan_eval_fn(sd, True))

        j_no = float(res_no["J"])
        j_wi = float(res_wi["J"])
        dj = j_no - j_wi  # positive means observation reduced loss J
        d_j_list.append(dj)
        net_voi_list.append(dj - float(obs_cost_J))

        if "ha_lost" in res_no and "ha_lost" in res_wi:
            ha_saved_list.append(float(res_no["ha_lost"]) - float(res_wi["ha_lost"]))
        if "regret" in res_no and "regret" in res_wi:
            regret_delta_list.append(float(res_no["regret"]) - float(res_wi["regret"]))
        feas_no_list.append(bool(res_no.get("feasible", True)))
        feas_wi_list.append(bool(res_wi.get("feasible", True)))
        if "compute_ms" in res_wi:
            compute_cost_ms.append(float(res_wi["compute_ms"]))
        if posterior_pair_fn is not None:
            p_post, p_prior = posterior_pair_fn(sd)
            kl_list.append(_kl_bernoulli(p_post, p_prior))

    voi_arr = np.asarray(net_voi_list, dtype=np.float64)
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, voi_arr.size, size=(n_boot, voi_arr.size))
    boot = voi_arr[idx].mean(axis=1)

    return {
        "n_scenarios": len(seed_list),
        "decision_time_min": float(decision_time_min),
        "obs_cost_J": float(obs_cost_J),
        "mean_delta_J": round(float(np.mean(d_j_list)), 6),
        "mean_net_voi_J": round(float(np.mean(voi_arr)), 6),
        "net_voi_ci95": [round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)],
        "mean_ha_saved": round(float(np.mean(ha_saved_list)), 6) if ha_saved_list else None,
        "mean_regret_reduction": round(float(np.mean(regret_delta_list)), 6) if regret_delta_list else None,
        "feasibility_without_obs": round(float(np.mean(feas_no_list)), 4),
        "feasibility_with_obs": round(float(np.mean(feas_wi_list)), 4),
        "mean_compute_ms_with_obs": round(float(np.mean(compute_cost_ms)), 4) if compute_cost_ms else None,
        "secondary_kl_divergence": round(float(np.mean(kl_list)), 6) if kl_list else None,
        "future_leakage_checked": True,
    }
