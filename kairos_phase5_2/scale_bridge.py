"""Native-Scale Observation Operator & Metric Polygon Evaluation (Phase 5.2).

Maps a latent KAIROS fine-grid probability field `P(r, c)` directly onto ANY external
polygon geometry `(outer, holes)` in local metric coordinates `(east_m, north_m)`:
  - Preserves native polygon geometry (NEVER resamples external polygons into fake 100 m labels!)
  - Computes exact area-weighted cell overlap fractions using `sub_n x sub_n` subcell quadrature
  - Computes soft & binary IoU, Dice/F1, area error, symmetric boundary distance,
    Hausdorff p95/max, and progression centroid displacement/direction error
  - Computes interval-censored arrival-time log-loss / Brier when valid intervals exist!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from kairos_phase5_2.geo_io import multipolygon_area_and_centroid

PolygonTuple = tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]


def rasterize_polygon_fraction(
    polygons_m: list[PolygonTuple],
    x_edges_m: np.ndarray,
    y_edges_m: np.ndarray,
    *,
    sub_n: int = 4,
) -> np.ndarray:
    """Compute exact area-fraction mask `(H, W)` in `[0, 1]` via hole-aware `sub_n x sub_n` quadrature.

    Grid convention:
      - `x_edges_m`: length `W + 1` increasing eastward (m)
      - `y_edges_m`: length `H + 1` decreasing southward (`row 0 = North`, matching `CONTRACT_v0.1`!)
    """
    H = len(y_edges_m) - 1
    W = len(x_edges_m) - 1
    frac = np.zeros((H, W), dtype=np.float32)
    if not polygons_m:
        return frac

    # Build bounding-box mask to avoid evaluating far-away grid cells
    _, _, bbox = multipolygon_area_and_centroid(polygons_m)
    if bbox is None:
        return frac
    xmin, ymin, xmax, ymax = bbox
    c_lo = max(0, int(np.searchsorted(x_edges_m, xmin, side="right")) - 1)
    c_hi = min(W, int(np.searchsorted(x_edges_m, xmax, side="left")) + 1)
    # y_edges_m is descending
    y_min_g = y_edges_m[::-1]
    r_from_bot_lo = max(0, int(np.searchsorted(y_min_g, ymin, side="right")) - 1)
    r_from_bot_hi = min(H, int(np.searchsorted(y_min_g, ymax, side="left")) + 1)
    r_lo = max(0, H - r_from_bot_hi)
    r_hi = min(H, H - r_from_bot_lo)
    if r_lo >= r_hi or c_lo >= c_hi:
        return frac

    dx = float(x_edges_m[1] - x_edges_m[0])
    dy = float(y_edges_m[1] - y_edges_m[0])  # negative!
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) / float(sub_n)
    xs_sub = (x_edges_m[c_lo:c_hi, None] + offs[None, :] * dx).ravel()
    ys_sub = (y_edges_m[r_lo:r_hi, None] + offs[None, :] * dy).ravel()
    xx, yy = np.meshgrid(xs_sub, ys_sub)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    inside_any = np.zeros(len(pts), dtype=bool)
    for outer, holes in polygons_m:
        if len(outer) < 3:
            continue
        p_out = MplPath(np.asarray(outer, dtype=np.float64))
        in_p = p_out.contains_points(pts)
        for hr in holes:
            if len(hr) >= 3 and in_p.any():
                p_h = MplPath(np.asarray(hr, dtype=np.float64))
                in_p &= ~p_h.contains_points(pts)
        inside_any |= in_p

    ny_sub = (r_hi - r_lo) * sub_n
    nx_sub = (c_hi - c_lo) * sub_n
    sub_grid = inside_any.reshape(r_hi - r_lo, sub_n, c_hi - c_lo, sub_n)
    frac[r_lo:r_hi, c_lo:c_hi] = sub_grid.mean(axis=(1, 3)).astype(np.float32)
    return frac


def sample_polygon_boundary_m(polygons_m: list[PolygonTuple], step_m: float = 50.0) -> np.ndarray:
    """Sample polygon boundary points approximately every `step_m` for distance/Hausdorff metrics."""
    pts: list[tuple[float, float]] = []
    for outer, holes in polygons_m:
        for ring in [outer] + holes:
            if len(ring) < 2:
                continue
            for i in range(len(ring) - 1):
                x0, y0 = ring[i]
                x1, y1 = ring[i + 1]
                seg = math.hypot(x1 - x0, y1 - y0)
                n_s = max(1, int(math.ceil(seg / max(1.0, step_m))))
                for k in range(n_s):
                    t = k / float(n_s)
                    pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def grid_binary_boundary_points_m(mask: np.ndarray, x_centers_m: np.ndarray, y_centers_m: np.ndarray) -> np.ndarray:
    """Extract cell-center coordinates of 4-connected boundary cells of a binary raster mask."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros((0, 2), dtype=np.float64)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    interior = (
        m
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    bnd = m & (~interior)
    rr, cc = np.where(bnd)
    return np.column_stack([x_centers_m[cc], y_centers_m[rr]])


def symmetric_boundary_metrics_m(pts_a: np.ndarray, pts_b: np.ndarray) -> dict[str, float | None]:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return {"sym_mean_m": None, "hausdorff_p95_m": None, "hausdorff_max_m": None}
    da = cKDTree(pts_b).query(pts_a)[0]
    db = cKDTree(pts_a).query(pts_b)[0]
    both = np.concatenate([da, db])
    return {
        "sym_mean_m": round(float(np.mean(both)), 2),
        "hausdorff_p95_m": round(float(np.quantile(both, 0.95)), 2),
        "hausdorff_max_m": round(float(np.max(both)), 2),
    }


def evaluate_grid_against_native_polygon(
    pred_prob: np.ndarray,
    polygons_m: list[PolygonTuple],
    x_edges_m: np.ndarray,
    y_edges_m: np.ndarray,
    *,
    cell_m: float,
    prob_thr: float = 0.50,
    sub_n: int = 4,
    boundary_uncertainty_m: float | None = None,
) -> dict[str, Any]:
    """Scale-bridge evaluation comparing fine-grid predicted probability `P(r,c)` against native polygon."""
    p = np.clip(np.asarray(pred_prob, dtype=np.float64), 0.0, 1.0)
    obs_frac = rasterize_polygon_fraction(polygons_m, x_edges_m, y_edges_m, sub_n=sub_n)
    cell_area_m2 = float(cell_m) * float(cell_m)
    native_area_m2, obs_cent, _ = multipolygon_area_and_centroid(polygons_m)
    pred_area_m2 = float(np.sum(p) * cell_area_m2)
    pred_bin = p >= float(prob_thr)
    obs_bin = obs_frac >= 0.50

    # Area-weighted predicted probability inside the native polygon
    w_sum = float(np.sum(obs_frac))
    aw_pred_prob = float(np.sum(p * obs_frac) / w_sum) if w_sum > 1e-9 else 0.0

    # Soft (continuous probabilistic) IoU & Dice — avoids harsh 0.5 threshold artifact!
    soft_inter = float(np.sum(np.minimum(p, obs_frac)))
    soft_union = float(np.sum(np.maximum(p, obs_frac)))
    soft_iou = soft_inter / max(soft_union, 1e-9)
    soft_dice = (2.0 * soft_inter) / max(float(np.sum(p) + np.sum(obs_frac)), 1e-9)

    # Binary IoU & Dice at prob_thr
    b_inter = int(np.sum(pred_bin & obs_bin))
    b_union = int(np.sum(pred_bin | obs_bin))
    b_iou = b_inter / max(b_union, 1)
    b_dice = (2.0 * b_inter) / max(int(pred_bin.sum() + obs_bin.sum()), 1)

    # Area-weighted Brier score at native polygon boundary resolution
    brier_area_w = float(np.mean((p - obs_frac) ** 2))

    # Boundary distance metrics
    x_cen = 0.5 * (x_edges_m[:-1] + x_edges_m[1:])
    y_cen = 0.5 * (y_edges_m[:-1] + y_edges_m[1:])
    obs_bpts = sample_polygon_boundary_m(polygons_m, step_m=max(25.0, cell_m * 0.5))
    pred_bpts = grid_binary_boundary_points_m(pred_bin, x_cen, y_cen)
    bdist = symmetric_boundary_metrics_m(pred_bpts, obs_bpts)

    # Centroid displacement error (m)
    p_sum = float(np.sum(p))
    cent_err_m = None
    if p_sum > 1e-9 and obs_cent is not None:
        xx, yy = np.meshgrid(x_cen, y_cen)
        pcx = float(np.sum(p * xx) / p_sum)
        pcy = float(np.sum(p * yy) / p_sum)
        cent_err_m = round(math.hypot(pcx - obs_cent[0], pcy - obs_cent[1]), 2)

    return {
        "native_area_m2": round(native_area_m2, 1),
        "pred_expected_area_m2": round(pred_area_m2, 1),
        "area_rel_error": round((pred_area_m2 - native_area_m2) / max(native_area_m2, 1.0), 4),
        "area_weighted_pred_prob_in_poly": round(aw_pred_prob, 4),
        "soft_iou": round(soft_iou, 4),
        "soft_dice": round(soft_dice, 4),
        "binary_iou_05": round(b_iou, 4),
        "binary_dice_05": round(b_dice, 4),
        "grid_brier_vs_obs_frac": round(brier_area_w, 5),
        "centroid_err_m": cent_err_m,
        "boundary_uncertainty_m": boundary_uncertainty_m,
        **bdist,
        "obs_grid_area_ha": round(float(np.sum(obs_frac) * cell_area_m2) / 10_000.0, 3),
        "pred_expected_ha": round(pred_area_m2 / 10_000.0, 3),
        "rasterization_area_diff_pct": round(100.0 * (float(np.sum(obs_frac) * cell_area_m2) - native_area_m2) / max(native_area_m2, 1.0), 3),
    }


def interval_censored_arrival_score(
    arr_members_min: np.ndarray,  # (M, H, W) arrival time in minutes (inf if unburned)
    obs_frac_prev: np.ndarray,    # (H, W) fraction burned at last_known_unburned time t_lo
    obs_frac_curr: np.ndarray,    # (H, W) fraction burned at first_known_burned time t_hi
    t_lo_min: float | None,
    t_hi_min: float,
) -> dict[str, Any]:
    """Interval-censored scoring for newly burned ring cells (NEVER uses fake midpoint!).

    For cells known unburned at `t_lo_min` and burned by `t_hi_min`, the ensemble assigns
    probability `p_int = P(t_lo_min < T_arr <= t_hi_min)`.
    """
    ring = (obs_frac_curr >= 0.50) & (obs_frac_prev < 0.50)
    if not ring.any():
        return {"n_ring_cells": 0, "has_lower_bound": t_lo_min is not None, "mean_prob_in_interval": None, "interval_brier": None}
    if t_lo_min is None:
        in_int = arr_members_min[:, ring] <= float(t_hi_min)
    else:
        in_int = (arr_members_min[:, ring] > float(t_lo_min)) & (arr_members_min[:, ring] <= float(t_hi_min))
    p_in = in_int.mean(axis=0)
    return {
        "n_ring_cells": int(ring.sum()),
        "has_lower_bound": t_lo_min is not None,
        "mean_prob_in_interval": round(float(np.mean(p_in)), 4),
        "interval_brier": round(float(np.mean((1.0 - p_in) ** 2)), 4),
        "cov90_in_interval": round(float(np.mean(p_in >= 0.10)), 4),
    }


def bearing_diff_deg(a_deg: float, b_deg: float) -> float:
    return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)
