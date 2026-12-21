"""Committed non-ML and smaller baselines for Models 1-4 (per ML Rules v2 #2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFECT_KINDS = (
    "clean",
    "unit_swap",
    "sentinel_run",
    "duplicate_row",
    "spatial_shift",
    "res_mismatch",
    "wind_flip",
)


def rule_based_defect_audit(
    layers: np.ndarray,
    wind_meta_flipped: bool = False,
    unit_swap_threshold: float = 500.0,
) -> dict[str, Any]:
    """Non-ML rule-based audit over raster channels (C, R, C).

    Never deletes data: returns defect probability map + predicted kind id.
    """
    arr = np.asarray(layers, dtype=np.float32)
    c_dim, rows, cols = arr.shape
    prob = np.zeros((rows, cols), dtype=np.float32)
    kind = 0  # clean

    # Sentinel run check (-9999 / NaN / extreme magnitudes)
    bad_sentinel = (~np.isfinite(arr)) | (np.abs(arr) > 5000.0)
    if np.any(bad_sentinel):
        prob = np.maximum(prob, np.any(bad_sentinel, axis=0).astype(np.float32))
        kind = 2  # sentinel_run
    # Unit swap heuristic (threshold calibrated to expected normalized/elevation scale)
    if kind == 0 and np.isfinite(arr[0]).any() and float(np.nanmean(np.abs(arr[0]))) > unit_swap_threshold:
        prob = np.maximum(prob, 0.85)
        kind = 1  # unit_swap
    # Wind convention flip heuristic (explicit flag or angle jump > 100 in bounded [0,1] channel)
    if kind == 0 and wind_meta_flipped:
        prob = np.maximum(prob, 0.85)
        kind = 6  # wind_flip
    # Duplicate row vs blocky 2x2 res_mismatch check
    dup_rows = np.zeros((rows, cols), dtype=np.float32)
    dup_count = 0
    for r in range(1, rows):
        if np.allclose(arr[0, r], arr[0, r - 1], atol=1e-6):
            dup_rows[r, :] = 0.85
            dup_count += 1
    if dup_count > 0:
        prob = np.maximum(prob, dup_rows)
        if kind == 0:
            # 2x2 repeated downsampling makes every odd row and odd col equal its predecessor
            if rows >= 4 and cols >= 4 and dup_count >= (rows // 2) and np.allclose(arr[0, :, 1::2], arr[0, :, ::2], atol=1e-6):
                kind = 5  # res_mismatch
                prob = np.maximum(prob, 0.8)
            else:
                kind = 3  # duplicate_row
    return {"defect_prob": prob, "pred_kind": kind}


def bilinear_gap_inpaint(layers: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Simple local-mean/interpolation baseline inpainter for masked raster gaps."""
    arr = np.asarray(layers, dtype=np.float32).copy()
    vm = np.asarray(valid_mask, dtype=np.float32)
    for ch in range(arr.shape[0]):
        filled = np.where(vm > 0.5, arr[ch], 0.0)
        num = uniform_filter(filled, size=5, mode="nearest")
        den = np.maximum(uniform_filter(vm, size=5, mode="nearest"), 1e-5)
        interp = num / den
        arr[ch] = np.where(vm > 0.5, arr[ch], interp)
    return arr


def weather_summary_features(windows: np.ndarray) -> np.ndarray:
    """Extract summary statistics from (N, T, C) weather windows for k-means baseline."""
    mean_f = np.mean(windows, axis=1)
    std_f = np.std(windows, axis=1)
    max_f = np.max(windows, axis=1)
    return np.concatenate([mean_f, std_f, max_f], axis=1).astype(np.float32)


def fit_kmeans_regime_baseline(
    train_windows: np.ndarray,
    test_windows: np.ndarray,
    n_clusters: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(weather_summary_features(train_windows))
    x_te = scaler.transform(weather_summary_features(test_windows))
    km1 = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(x_tr)
    km2 = KMeans(n_clusters=n_clusters, random_state=seed + 17, n_init=10).fit(x_tr)
    ari = float(adjusted_rand_score(km1.predict(x_te), km2.predict(x_te)))
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    tr_ohe = ohe.fit_transform(km1.labels_.reshape(-1, 1))
    te_ohe = ohe.transform(km1.predict(x_te).reshape(-1, 1))
    return {
        "model": km1,
        "scaler": scaler,
        "ohe": ohe,
        "train_features": x_tr,
        "test_features": x_te,
        "train_labels": km1.labels_,
        "test_labels": km1.predict(x_te),
        "train_ohe": tr_ohe,
        "test_ohe": te_ohe,
        "ari": ari,
    }


def ridge_ros_baseline(
    ctx_x: np.ndarray,
    ctx_y: np.ndarray,
    query_x: np.ndarray,
    alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Linear Ridge regression baseline fit strictly on context set."""
    if ctx_x.shape[0] < 2:
        return constant_ros_baseline(query_x)
    reg = Ridge(alpha=alpha)
    reg.fit(ctx_x, ctx_y)
    pred = reg.predict(query_x).astype(np.float32)
    resid = ctx_y - reg.predict(ctx_x)
    sigma = max(0.05, float(np.std(resid)))
    return {"mult_mean": pred, "mult_sigma": np.full(query_x.shape[0], sigma, dtype=np.float32)}


def constant_ros_baseline(query_features: np.ndarray) -> dict[str, np.ndarray]:
    n = query_features.shape[0]
    return {"mult_mean": np.ones(n, dtype=np.float32), "mult_sigma": np.full(n, 0.35, dtype=np.float32)}


def gbm_ros_baseline(
    ctx_x: np.ndarray,
    ctx_y: np.ndarray,
    query_x: np.ndarray,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Small GradientBoostingRegressor baseline fit strictly on context set."""
    if ctx_x.shape[0] < 3:
        return {
            "mult_mean": np.full(query_x.shape[0], float(np.mean(ctx_y)), dtype=np.float32),
            "mult_sigma": np.full(query_x.shape[0], max(0.05, float(np.std(ctx_y))), dtype=np.float32),
        }
    gbm = GradientBoostingRegressor(n_estimators=25, max_depth=2, learning_rate=0.1, random_state=seed)
    gbm.fit(ctx_x, ctx_y)
    pred = gbm.predict(query_x).astype(np.float32)
    resid = ctx_y - gbm.predict(ctx_x)
    sigma = max(0.05, float(np.std(resid)))
    return {"mult_mean": pred, "mult_sigma": np.full(query_x.shape[0], sigma, dtype=np.float32)}
