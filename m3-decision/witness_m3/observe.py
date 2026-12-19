"""S7: 'observe' action value estimator via expected decision-regret reduction (EVOI).

Estimator definition (explicitly documented per S7):
  Given an ensemble of M arrival-field members {A_1, ..., A_M} and candidate actions/lines C:
    1. Compute member loss matrix L[a, m] for every candidate action a in C and member m in {1..M}.
    2. Full-ensemble optimal action: a* = argmin_a (1/M) * sum_m L[a, m].
    3. Observing cell c induces a discrete partition {B_k} of ensemble members according to
       whether arrival time at c falls in buckets: [0, horizon/3), [horizon/3, 2*horizon/3),
       [2*horizon/3, inf), or {inf (never burned)}.
    4. Expected decision-regret reduction (value of information):
         EVOI(c) = E_m[L[a*, m]] - sum_k (|B_k|/M) * min_a E_{m in B_k}[L[a, m]].
       Because a* is feasible in every bucket B_k, EVOI(c) >= 0 (modulo floating-point eps).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _arrival_bucket(t_s: float, horizon_s: float, current_time_s: float = 0.0) -> int:
    if not math.isfinite(t_s):
        return 3
    rem_t = max(0.0, t_s - current_time_s)
    rem_h = max(1e-6, horizon_s - current_time_s)
    if rem_t < rem_h / 3.0:
        return 0
    if rem_t < (2.0 * rem_h) / 3.0:
        return 1
    return 2


def estimate_observe_regret_reduction(
    *,
    cell: tuple[int, int],
    loss_matrix: np.ndarray,
    ensemble_arrivals: list[np.ndarray],
    horizon_s: float,
    current_time_s: float = 0.0,
) -> float:
    """Compute exact EVOI(cell) >= 0 given loss_matrix shape (n_actions, M)."""
    n_actions, m = loss_matrix.shape
    if n_actions == 0 or m == 0:
        return 0.0
    if len(ensemble_arrivals) != m:
        raise ValueError("ensemble_arrivals length must match loss_matrix columns")

    prior_min = float(np.min(np.mean(loss_matrix, axis=1)))
    r, c = cell
    buckets: dict[int, list[int]] = {}
    for idx, arr in enumerate(ensemble_arrivals):
        b = _arrival_bucket(float(arr[r, c]), horizon_s, current_time_s=current_time_s)
        buckets.setdefault(b, []).append(idx)

    if len(buckets) <= 1:
        return 0.0

    post_expected = 0.0
    for idxs in buckets.values():
        sub = loss_matrix[:, idxs]
        best_in_bucket = float(np.min(np.mean(sub, axis=1)))
        post_expected += (len(idxs) / float(m)) * best_in_bucket

    return float(max(0.0, prior_min - post_expected))


def rank_observe_cells(
    *,
    candidate_cells: list[tuple[int, int]],
    candidate_action_cells: list[list[tuple[int, int]]],
    ensemble_arrivals: list[np.ndarray],
    assets: list[dict[str, Any]],
    total_time_s: float,
    horizon_s: float,
    asset_loss_weight: float = 10.0,
    current_time_s: float = 0.0,
) -> list[tuple[tuple[int, int], float]]:
    """Rank candidate observation cells by normalized EVOI regret reduction.

    Returns list of `(cell, normalized_evoi)` sorted descending.
    """
    if not candidate_cells or not candidate_action_cells or not ensemble_arrivals:
        return []

    m = len(ensemble_arrivals)
    n_a = len(candidate_action_cells)
    loss_mat = np.zeros((n_a, m), dtype=np.float64)

    for a_idx, line_cells in enumerate(candidate_action_cells):
        for m_idx, arr in enumerate(ensemble_arrivals):
            breached = any(
                math.isfinite(float(arr[r, c])) and float(arr[r, c]) <= total_time_s
                for r, c in line_cells
            )
            if not breached:
                breached = any(
                    math.isfinite(float(arr[int(asset["cell"][0]), int(asset["cell"][1])]))
                    and float(arr[int(asset["cell"][0]), int(asset["cell"][1])]) <= total_time_s
                    for asset in assets
                )
            asset_loss = 0.0
            if breached:
                for asset in assets:
                    ar, ac = int(asset["cell"][0]), int(asset["cell"][1])
                    if math.isfinite(float(arr[ar, ac])):
                        asset_loss += float(asset["value"])
            loss_mat[a_idx, m_idx] = asset_loss_weight * asset_loss + float(len(line_cells))

    scale = max(1.0, float(np.max(loss_mat)))
    norm_mat = loss_mat / scale

    scored = [
        (
            cell,
            estimate_observe_regret_reduction(
                cell=cell,
                loss_matrix=norm_mat,
                ensemble_arrivals=ensemble_arrivals,
                horizon_s=horizon_s,
                current_time_s=current_time_s,
            ),
        )
        for cell in candidate_cells
    ]
    scored.sort(key=lambda x: (-x[1], x[0][0], x[0][1]))
    return scored
