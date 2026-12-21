"""Feature 3: Event-calibrated conformal posterior sets (binary + arrival-time intervals).

Wraps m1-data/src/witness_data/predict/calibration.py:split_conformal_risk_control for
binary burned/not-burned prediction sets (avoiding duplication) and adds event-level
split-conformal arrival-time intervals.

Does NOT promise real-world coverage: finite-sample validity requires exchangeability.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_M1_SRC = Path(__file__).resolve().parents[1] / "m1-data" / "src"
if str(_M1_SRC) not in sys.path and _M1_SRC.is_dir():
    sys.path.insert(0, str(_M1_SRC))

from witness_data.predict.calibration import split_conformal_risk_control  # noqa: E402


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def conformal_binary_posterior_sets(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    cal_event_ids: np.ndarray,
    test_probs: np.ndarray,
    test_y: np.ndarray,
    test_event_ids: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Reuse M1 event-disjoint split-conformal risk control for burned/not-burned sets."""
    res = split_conformal_risk_control(
        cal_probs, cal_y, cal_event_ids, test_probs, test_y, test_event_ids, alpha=alpha
    )
    res["scope"] = "event_disjoint_binary_burned_set"
    return res


def conformal_arrival_intervals(
    cal_pred_by_event: list[np.ndarray],
    cal_sigma_by_event: list[np.ndarray],
    cal_true_by_event: list[np.ndarray],
    cal_event_ids: list[str],
    test_pred_by_event: list[np.ndarray],
    test_sigma_by_event: list[np.ndarray],
    test_true_by_event: list[np.ndarray],
    test_event_ids: list[str],
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Event-level split-conformal arrival-time intervals (one exchangeable score per event).

    Nonconformity score per event e: s_e = max_{i in finite(e)} |y_{e,i} - mu_{e,i}| / max(sigma_{e,i}, eps).
    Finite-sample quantile rank: ceil((n_cal + 1) * (1 - alpha)).
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    overlap = set(cal_event_ids) & set(test_event_ids)
    if overlap:
        raise ValueError(f"Calibration and test events must be disjoint; overlap={sorted(overlap)[:5]}")
    n_cal = len(cal_event_ids)
    n_test = len(test_event_ids)
    if n_cal == 0 or n_test == 0:
        raise ValueError("cal and test event lists must be non-empty")

    eps = 1e-6
    cal_scores: list[float] = []
    for mu, sig, yt in zip(cal_pred_by_event, cal_sigma_by_event, cal_true_by_event):
        mu_a = np.asarray(mu, dtype=np.float64)
        sig_a = np.maximum(np.asarray(sig, dtype=np.float64), eps)
        y_a = np.asarray(yt, dtype=np.float64)
        mask = np.isfinite(mu_a) & np.isfinite(sig_a) & np.isfinite(y_a)
        if not np.any(mask):
            raise ValueError("Calibration event contains zero finite cells")
        cal_scores.append(float(np.max(np.abs(y_a[mask] - mu_a[mask]) / sig_a[mask])))

    rank = int(math.ceil((n_cal + 1) * (1.0 - float(alpha))))
    sorted_s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    if rank > n_cal:
        q_hat = float("inf")
        conservative_inf = True
    else:
        q_hat = float(sorted_s[max(0, rank - 1)])
        conservative_inf = False

    event_covered: list[bool] = []
    cell_covs: list[float] = []
    widths: list[float] = []
    failures: list[str] = []

    for eid, mu, sig, yt in zip(test_event_ids, test_pred_by_event, test_sigma_by_event, test_true_by_event):
        mu_a = np.asarray(mu, dtype=np.float64)
        sig_a = np.maximum(np.asarray(sig, dtype=np.float64), eps)
        y_a = np.asarray(yt, dtype=np.float64)
        mask = np.isfinite(mu_a) & np.isfinite(sig_a) & np.isfinite(y_a)
        if not np.any(mask):
            continue
        if conservative_inf:
            covered = np.ones(np.sum(mask), dtype=bool)
            widths.append(float("inf"))
        else:
            half = q_hat * sig_a[mask]
            covered = np.abs(y_a[mask] - mu_a[mask]) <= half
            widths.append(float(np.mean(2.0 * half)))
        all_ok = bool(np.all(covered))
        event_covered.append(all_ok)
        cell_covs.append(float(np.mean(covered)))
        if not all_ok:
            failures.append(eid)

    k_ok = int(sum(event_covered))
    n_eval = len(event_covered)
    lo, hi = _wilson_ci(k_ok, n_eval)
    mean_w = float("inf") if conservative_inf else float(np.mean(widths))
    return {
        "nominal_coverage": round(1.0 - float(alpha), 4),
        "n_cal_events": n_cal,
        "n_test_events": n_eval,
        "quantile_rank": rank,
        "q_hat": None if conservative_inf else round(q_hat, 6),
        "conservative_infinite_interval": conservative_inf,
        "event_simultaneous_coverage": round(k_ok / float(max(n_eval, 1)), 4),
        "event_coverage_wilson_ci95": [round(lo, 4), round(hi, 4)],
        "mean_per_cell_coverage": round(float(np.mean(cell_covs)), 4) if cell_covs else None,
        "mean_interval_width": None if not math.isfinite(mean_w) else round(mean_w, 4),
        "failure_events": failures,
        "note": (
            "Event-level split-conformal simultaneous interval under exchangeability. "
            "Separate from task-level FireNP conformal results; not a real-world coverage guarantee."
        ),
    }
