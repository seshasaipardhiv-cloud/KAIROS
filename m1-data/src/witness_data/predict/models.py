"""Predictive models (logistic baseline, gradient boosting) and uncalibrated physics fallback (S9).

All imputers and scalers are fit strictly inside each CV fold via sklearn Pipeline.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import assert_no_leakage, compute_vpd_kpa


def physics_hazard_index(
    landscape: dict[str, np.ndarray],
    weather: dict[str, np.ndarray],
    weather_step: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic physics-informed fallback hazard index, explicitly labelled UNCALIBRATED.

    [ASSUMPTION] Multiplicative combination of fuel load, dryness, wind-slope alignment, and VPD.
    Not a calibrated burn probability.
    """
    if isinstance(weather_step, bool) or weather_step < 0 or weather_step >= int(weather["t_min"].size):
        raise IndexError(f"weather_step={weather_step!r} out of range [0, {int(weather['t_min'].size) - 1}]")
    fuel = np.clip(np.asarray(landscape["fuel_load_kgm2"], dtype=np.float64) / 4.0, 0.0, 1.5)
    dryness = np.clip(1.0 - np.asarray(landscape["m_dead"], dtype=np.float64), 0.0, 1.0)
    slope = np.asarray(landscape["slope_rad"], dtype=np.float64)
    aspect = np.asarray(landscape["aspect_rad"], dtype=np.float64)
    road = np.asarray(landscape["road_mask"], dtype=np.uint8)
    water = np.asarray(landscape["water_mask"], dtype=np.uint8)
    if not (np.all(np.isfinite(fuel)) and np.all(np.isfinite(dryness)) and np.all(np.isfinite(slope)) and np.all(np.isfinite(aspect))):
        raise ValueError("physics_hazard_index requires finite landscape inputs")

    wind_to_rad = float(np.deg2rad(float(weather["wind_to_deg"][weather_step])))
    wind_spd = float(np.clip(weather["wind_speed_ms"][weather_step], 0.0, 50.0))
    upslope_rad = np.mod(aspect + np.pi, 2.0 * np.pi)
    align = 0.5 * (1.0 + np.cos(wind_to_rad - upslope_rad))
    topo_wind = 1.0 + np.sin(slope) * (1.0 + 0.1 * wind_spd * align)
    vpd = compute_vpd_kpa(float(weather["temp_c"][weather_step]), float(weather["rh_pct"][weather_step]))
    vpd_factor = float(np.clip(vpd / 3.0, 0.1, 2.0))

    raw = fuel * (0.3 + 0.7 * dryness) * topo_wind * vpd_factor
    raw = np.where((road == 1) | (water == 1), 0.0, raw)
    # Squash monotonically into [0, 1] without claiming probabilistic calibration
    idx = np.ascontiguousarray(raw / (raw + 1.0), dtype=np.float32)
    meta = {
        "model_name": "physics_hazard_index",
        "calibrated": False,
        "label": "uncalibrated",
        "tag": "derived",
        "note": "[ASSUMPTION] Physics-informed fallback index; NOT calibrated probability.",
    }
    return idx, meta


def _safe_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp_raw = np.asarray(y_prob, dtype=np.float64)
    if not np.all(np.isfinite(yp_raw)):
        raise ValueError("Predicted probabilities contain NaN/Inf")
    yp = np.clip(yp_raw, 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp))
    if np.unique(yt).size < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "brier": round(brier, 6)}
    return {
        "pr_auc": round(float(average_precision_score(yt, yp)), 6),
        "roc_auc": round(float(roc_auc_score(yt, yp)), 6),
        "brier": round(brier, 6),
    }


def make_model_pipeline(model_key: str, seed: int) -> Pipeline:
    """Build sklearn Pipeline with strictly in-fold imputation (and scaling for logistic baseline)."""
    if model_key == "logistic_baseline":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=int(seed))),
            ]
        )
    if model_key == "gradient_boosting":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=5,
                        max_iter=120,
                        learning_rate=0.08,
                        random_state=int(seed),
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model_key '{model_key}'")


def train_and_evaluate_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_names: list[str],
    feature_meta: dict[str, Any],
    seed: int = 0,
    model_keys: tuple[str, ...] = ("logistic_baseline", "gradient_boosting"),
) -> dict[str, Any]:
    """Train and evaluate baseline and GBDT models on identical CV folds with in-fold preprocessing."""
    assert_no_leakage(feature_names, feature_meta)
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int32)
    n = y_arr.size
    if X_arr.shape[0] != n:
        raise ValueError(f"X rows {X_arr.shape[0]} != y length {n}")
    if not folds:
        raise ValueError("Need at least one CV fold")

    results: dict[str, Any] = {}
    for mkey in model_keys:
        oof = np.full(n, np.nan, dtype=np.float64)
        fold_metrics: list[dict[str, float]] = []
        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            tr_idx = np.asarray(tr_idx, dtype=np.int64)
            va_idx = np.asarray(va_idx, dtype=np.int64)
            if np.any(tr_idx < 0) or np.any(tr_idx >= n) or np.any(va_idx < 0) or np.any(va_idx >= n):
                raise IndexError(f"Fold {f_idx} contains out-of-bounds indices for n={n}")
            if np.intersect1d(tr_idx, va_idx).size > 0:
                raise ValueError(f"Fold {f_idx} has train/val index overlap")
            y_tr = y_arr[tr_idx]
            if np.unique(y_tr).size < 2:
                prob_va = np.full(va_idx.size, float(np.mean(y_tr)), dtype=np.float64)
            else:
                pipe = make_model_pipeline(mkey, seed=seed + f_idx)
                pipe.fit(X_arr[tr_idx], y_tr)
                prob_va = pipe.predict_proba(X_arr[va_idx])[:, 1]
            oof[va_idx] = prob_va
            fold_metrics.append(_safe_binary_metrics(y_arr[va_idx], prob_va))

        covered = np.isfinite(oof)
        overall = _safe_binary_metrics(y_arr[covered], oof[covered]) if np.any(covered) else {}
        results[mkey] = {
            "oof_prob": np.ascontiguousarray(oof, dtype=np.float32),
            "covered_mask": covered,
            "fold_metrics": fold_metrics,
            **overall,
        }

    return {
        "models": results,
        "feature_names": list(feature_names),
        "n_folds": len(folds),
        "in_fold_preprocessing": True,
        "fallback_info": {"model_name": "physics_hazard_index", "label": "uncalibrated", "calibrated": False},
    }
