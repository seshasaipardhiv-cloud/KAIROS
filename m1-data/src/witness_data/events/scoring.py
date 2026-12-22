"""Track A observation-space scoring and leakage-free event splits (S8)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from ..obs.operators import observe
from .loaders import EventRecord


def compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability bins."""
    if isinstance(n_bins, bool) or int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    yt = np.asarray(y_true, dtype=np.float64)
    yp_raw = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0 or yp_raw.size == 0:
        return float("nan"), []
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp_raw))):
        raise ValueError("compute_calibration requires finite y_true and y_prob")
    yp = np.clip(yp_raw, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        if i == int(n_bins) - 1:
            sel = (yp >= lo) & (yp <= hi)
        else:
            sel = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(sel))
        if cnt == 0:
            continue
        conf = float(np.mean(yp[sel]))
        acc = float(np.mean(yt[sel]))
        ece += (cnt / float(yt.size)) * abs(acc - conf)
        bins.append({"bin_lo": round(float(lo), 4), "bin_hi": round(float(hi), 4), "count": cnt, "mean_prob": round(conf, 4), "obs_rate": round(acc, 4)})
    return float(ece), bins


def score_event_track_a(
    prediction_fine_mask: np.ndarray,
    event: EventRecord,
    fine_cell_m: float,
    threshold: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Score a fine-grid prediction against an EventRecord strictly in native sensor space.

    Rejects any upsampled label via explicit assertion.
    Excludes all cloud/unobserved cells (mask == 0) from every metric.
    """
    if event.is_upsampled:
        raise ValueError(f"Rejected upsampled label for event '{event.event_id}' (is_upsampled=True)")
    if event.label_res_m < event.native_res_m - 1e-6:
        raise ValueError(
            f"Rejected upsampled label for event '{event.event_id}': "
            f"label_res_m={event.label_res_m} < native_res_m={event.native_res_m}"
        )
    if float(fine_cell_m) > float(event.native_res_m) + 1e-6:
        raise ValueError(
            f"fine_cell_m={fine_cell_m} must not be coarser than event native_res_m={event.native_res_m}"
        )

    # Cross-check event label grid shape against expected coarse shape implied by native_res_m
    fine_arr = np.asarray(prediction_fine_mask)
    if fine_arr.ndim != 2:
        raise ValueError(f"Expected 2D prediction_fine_mask, got {fine_arr.ndim}D")
    expected_factor = max(1, int(round(float(event.native_res_m) / float(fine_cell_m))))
    max_rows_c = int(np.ceil(fine_arr.shape[0] / expected_factor))
    max_cols_c = int(np.ceil(fine_arr.shape[1] / expected_factor))
    if event.obs_values.shape[0] > max_rows_c or event.obs_values.shape[1] > max_cols_c:
        raise ValueError(
            f"Rejected likely upsampled label for event '{event.event_id}': "
            f"obs_values shape {event.obs_values.shape} is finer than expected max {(max_rows_c, max_cols_c)} "
            f"at native_res_m={event.native_res_m}m (fine_cell_m={fine_cell_m}m)"
        )

    # Apply the sensor observation operator with ZERO cloud/noise added to prediction so we compare
    # the predicted footprint-aggregated active fraction directly against observed valid cells.
    pred_sensor_cfg = dict(event.sensor_cfg)
    pred_sensor_cfg["cloud_fraction"] = 0.0
    pred_sensor_cfg["noise_std"] = 0.0
    pred_sensor_cfg["detection_threshold"] = 0.0
    pred_sensor_cfg["min_quality"] = 0.0
    pred_obs = observe(prediction_fine_mask, t_min=event.t_min, sensor_cfg=pred_sensor_cfg, cell_m=fine_cell_m, seed=seed)

    if pred_obs.values.shape != event.obs_values.shape:
        raise ValueError(
            f"Shape mismatch after applying observation operator for '{event.event_id}': "
            f"pred={pred_obs.values.shape} vs event={event.obs_values.shape}"
        )

    valid = (event.obs_mask == 1) & np.isfinite(event.obs_values) & np.isfinite(pred_obs.values)
    n_obs = int(np.sum(valid))
    n_masked = int(event.obs_mask.size - n_obs)
    if n_obs == 0:
        return {
            "event_id": event.event_id,
            "dataset": event.dataset,
            "license": event.license,
            "native_res_m": float(event.native_res_m),
            "tag": event.tag,
            "n_observed_cells": 0,
            "n_masked_excluded": n_masked,
            "pr_auc": float("nan"),
            "iou": float("nan"),
            "dice": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "calibration_bins": [],
        }

    obs_frac = np.clip(event.obs_values[valid].astype(np.float64), 0.0, 1.0)
    pred_prob = np.clip(pred_obs.values[valid].astype(np.float64), 0.0, 1.0)
    y_true = (obs_frac >= float(threshold)).astype(np.int32)
    y_pred = (pred_prob >= float(threshold)).astype(np.int32)

    if np.unique(y_true).size < 2:
        pr_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(y_true, pred_prob))

    inter = int(np.sum((y_true == 1) & (y_pred == 1)))
    union = int(np.sum((y_true == 1) | (y_pred == 1)))
    iou = float(inter / union) if union > 0 else float("nan")
    denom = int(np.sum(y_true) + np.sum(y_pred))
    dice = float(2.0 * inter / denom) if denom > 0 else float("nan")
    brier = float(np.mean((pred_prob - y_true) ** 2))
    ece, cal_bins = compute_calibration(y_true, pred_prob, n_bins=10)

    return {
        "event_id": event.event_id,
        "dataset": event.dataset,
        "license": event.license,
        "native_res_m": float(event.native_res_m),
        "tag": event.tag,
        "n_observed_cells": n_obs,
        "n_masked_excluded": n_masked,
        "pr_auc": round(pr_auc, 6) if np.isfinite(pr_auc) else float("nan"),
        "iou": round(iou, 6) if np.isfinite(iou) else float("nan"),
        "dice": round(dice, 6) if np.isfinite(dice) else float("nan"),
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "calibration_bins": cal_bins,
    }


def split_events_disjoint(
    events: list[EventRecord],
    test_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[list[EventRecord], list[EventRecord]]:
    """Deterministic event-ID disjoint split."""
    if not (0.0 < float(test_fraction) < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if not events:
        return [], []
    event_ids = sorted({e.event_id for e in events})
    if len(event_ids) < 2:
        raise ValueError(f"split_events_disjoint requires at least 2 distinct events, got {len(event_ids)}")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    perm = list(rng.permutation(len(event_ids)))
    n_test = max(1, min(len(event_ids) - 1, int(round(len(event_ids) * float(test_fraction)))))
    test_ids = {event_ids[i] for i in perm[:n_test]}
    train = [e for e in events if e.event_id not in test_ids]
    test = [e for e in events if e.event_id in test_ids]
    return train, test


def split_events_forward_in_time(
    events: list[EventRecord],
    test_fraction: float = 0.25,
) -> tuple[list[EventRecord], list[EventRecord]]:
    """Strict chronological forward-in-time split on distinct timestamps (max train < min test)."""
    if not (0.0 < float(test_fraction) < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if not events:
        return [], []
    unique_t = sorted({float(e.t_min) for e in events})
    if len(unique_t) < 2:
        raise ValueError(
            f"split_events_forward_in_time requires at least 2 distinct timestamps, got {len(unique_t)}"
        )
    n_test_t = max(1, int(round(len(unique_t) * float(test_fraction))))
    cut_t_idx = max(1, min(len(unique_t) - 1, len(unique_t) - n_test_t))
    t_cut = unique_t[cut_t_idx]
    train = sorted([e for e in events if float(e.t_min) < t_cut], key=lambda e: (e.t_min, e.event_id))
    test = sorted([e for e in events if float(e.t_min) >= t_cut], key=lambda e: (e.t_min, e.event_id))
    return train, test
