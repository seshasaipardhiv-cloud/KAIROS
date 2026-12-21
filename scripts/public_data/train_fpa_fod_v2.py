"""Experiment P5 v2: Expanded unbiased FPA-FOD retrospective final-fire-size modeling.

Explicitly described as:
  RETROSPECTIVE FINAL-FIRE-SIZE PREDICTION USING DISCOVERY-TIME INFORMATION ONLY
  (NOT a fine-grid wildfire spread forecast).

Preserves P5_pilot_v1 (experiments/public_multimodal/p5_fpa_fod/) completely untouched.
Writes all outputs to experiments/public_multimodal/p5_fpa_fod_v2/.

Evaluations:
  1. Strict temporal holdout: train (1992-2017), val/tune (2018-2020), test (2021-2024)
  2. Latest-year 2024 diagnostic
  3. Geographic holdout: train on all regions except Mountain_West+Southwest, test on held-out regions
  4. Region-stratified diagnostics
  5. Multi-seed stability (3 seeds) + block-bootstrap 95% CIs (resampled by year x region)

Baselines vs Models:
  - Train median constant baseline (robust on skewed fire sizes)
  - Train mean constant baseline
  - Geo/seasonal simple baseline (region x quarter train mean/median)
  - LightGBM (log1p regression + large-fire classification)
  - XGBoost (log1p regression + large-fire classification)

Metrics:
  - Log1p scale: MAE, RMSE, R2, MedAE, Spearman
  - Original acres scale (expm1 back-transformed, clipped >= 0): MAE, RMSE, R2, MedAE
  - Large fire (>=300 ac, NWCG Class E+): PR-AUC, ROC-AUC, Brier, ECE (10 bins),
    Precision / Recall / F1 at VALIDATION-ONLY threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

FEATURE_AUDIT = {
    "included": {
        "discovery_doy": "Known at discovery time (calendar day 1-366).",
        "doy_sin": "Cyclical transform of discovery_doy.",
        "doy_cos": "Cyclical transform of discovery_doy.",
        "discovery_hour": "Hour parsed from discovery_time; known at discovery.",
        "discovery_hour_missing": "Missingness indicator for discovery_time at dispatch.",
        "latitude": "Discovery point latitude.",
        "longitude": "Discovery point longitude.",
        "state": "US state/territory of ignition point.",
        "region": "Deterministic region grouping of state.",
        "owner_descr": "Land ownership category at discovery point.",
        "nwcg_reporting_agency": "Initial reporting agency.",
        "source_system_type": "Source reporting system tier (FED/NONFED/INTERAGCY).",
    },
    "excluded": {
        "fire_size": "TARGET / post-containment outcome.",
        "fire_size_class": "Derived directly from final fire_size (leakage).",
        "cont_date": "Containment date (post-event leakage).",
        "cont_doy": "Containment day-of-year (post-event leakage).",
        "cont_time": "Containment time (post-event leakage).",
        "mtbs_id": "Assigned only to large fires >=1000 ac post-event (severe leakage).",
        "nwcg_cause_classification": "Often finalized post-investigation; excluded for strict discovery-time purity.",
        "nwcg_general_cause": "Often finalized post-investigation; excluded for strict discovery-time purity.",
        "nwcg_cause_age_category": "Post-investigation attribute; excluded.",
        "objectid": "Database row identifier (memorization risk).",
        "fod_id": "Unique fire identifier (memorization risk).",
        "fpa_id": "Unique agency fire identifier (memorization risk).",
        "source_event_id": "Composite identifier (memorization risk).",
        "county": "High-cardinality noisy string; lat/lon + state + region already capture geography.",
        "fips_code": "High-cardinality identifier; partially missing.",
        "fire_year": "Excluded from features so temporal holdout tests genuine extrapolation.",
    },
}


def parse_hour(val: Any) -> float:
    if pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    s = s.zfill(4)
    if len(s) >= 2 and s[:2].isdigit():
        h = int(s[:2])
        if 0 <= h <= 23:
            return float(h)
    return float("nan")


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = pd.DataFrame(index=df.index)
    out["discovery_doy"] = pd.to_numeric(df.get("discovery_doy"), errors="coerce")
    doy = out["discovery_doy"].fillna(180.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["discovery_hour"] = df["discovery_time"].apply(parse_hour) if "discovery_time" in df.columns else np.nan
    out["discovery_hour_missing"] = out["discovery_hour"].isna().astype("float32")
    out["latitude"] = pd.to_numeric(df.get("latitude"), errors="coerce")
    out["longitude"] = pd.to_numeric(df.get("longitude"), errors="coerce")
    cat_cols = []
    for col in ("state", "region", "owner_descr", "nwcg_reporting_agency", "source_system_type"):
        if col in df.columns:
            out[col] = df[col].fillna("MISSING").astype(str).astype("category")
            cat_cols.append(col)
    return out, list(out.columns), cat_cols


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def reg_metrics(y_log: np.ndarray, pred_log: np.ndarray) -> dict[str, float]:
    y_ac = np.expm1(np.clip(y_log, 0.0, 20.0))
    p_ac = np.expm1(np.clip(pred_log, 0.0, 20.0))
    sp = spearmanr(y_log, pred_log).statistic
    return {
        "log1p_mae": round(float(mean_absolute_error(y_log, pred_log)), 5),
        "log1p_rmse": round(float(np.sqrt(mean_squared_error(y_log, pred_log))), 5),
        "log1p_r2": round(float(r2_score(y_log, pred_log)), 5),
        "log1p_medae": round(float(median_absolute_error(y_log, pred_log)), 5),
        "spearman": round(float(0.0 if np.isnan(sp) else sp), 5),
        "acres_mae": round(float(mean_absolute_error(y_ac, p_ac)), 2),
        "acres_rmse": round(float(np.sqrt(mean_squared_error(y_ac, p_ac))), 2),
        "acres_medae": round(float(median_absolute_error(y_ac, p_ac)), 3),
        "acres_r2": round(float(r2_score(y_ac, p_ac)), 5),
    }


def cls_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    pos = int(y_true.sum())
    return {
        "prevalence": round(float(y_true.mean()), 5),
        "n_pos": pos,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5) if 0 < pos < len(y_true) else float("nan"),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5) if 0 < pos < len(y_true) else float("nan"),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece10": round(ece_score(y_true, y_prob, 10), 5),
        "threshold_val": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
    }


def val_select_threshold(y_va: np.ndarray, p_va: np.ndarray) -> float:
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.01, 0.50, 50):
        f1 = f1_score(y_va, (p_va >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    return best_th


def block_bootstrap_ci(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, metric_fn, n_boot: int = 300, seed: int = 42
) -> list[float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = [np.where(groups == g)[0] for g in uniq]
    vals = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_g[c] for c in chosen])
        try:
            v = float(metric_fn(y[idx], pred[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return [float("nan"), float("nan")]
    return [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]


def run_split_eval(
    df: pd.DataFrame,
    tr_m: np.ndarray,
    va_m: np.ndarray,
    te_m: np.ndarray,
    seeds: list[int],
    label: str,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    X, feat_cols, cat_cols = build_features(df)
    y_reg = df["log1p_fire_size_acres"].to_numpy(dtype=np.float64)
    y_cls = df["is_large_fire_300ac"].to_numpy(dtype=np.int32)

    for c in cat_cols:
        cats = X.loc[tr_m, c].cat.categories
        X[c] = X[c].cat.set_categories(cats)

    X_tr, X_va, X_te = X.loc[tr_m], X.loc[va_m], X.loc[te_m]

    # Simple baselines strictly from training split
    tr_mean_r = float(np.mean(y_reg[tr_m]))
    tr_med_r = float(np.median(y_reg[tr_m]))
    tr_prev_c = float(np.mean(y_cls[tr_m]))

    # Geo x quarter seasonal baseline
    q_all = ((pd.to_numeric(df["discovery_doy"], errors="coerce").fillna(180) - 1) // 92).clip(0, 3).astype(int)
    key_all = df["region"].astype(str) + "_Q" + q_all.astype(str)
    grp_df = pd.DataFrame({"k": key_all[tr_m], "yr": y_reg[tr_m], "yc": y_cls[tr_m]})
    gs_mean = grp_df.groupby("k")["yr"].mean().to_dict()
    gs_med = grp_df.groupby("k")["yr"].median().to_dict()
    gs_cls = grp_df.groupby("k")["yc"].mean().to_dict()
    p_gs_mean_te = np.array([gs_mean.get(k, tr_mean_r) for k in key_all[te_m]], dtype=np.float64)
    p_gs_med_te = np.array([gs_med.get(k, tr_med_r) for k in key_all[te_m]], dtype=np.float64)
    p_gs_cls_te = np.array([gs_cls.get(k, tr_prev_c) for k in key_all[te_m]], dtype=np.float64)
    p_gs_cls_va = np.array([gs_cls.get(k, tr_prev_c) for k in key_all[va_m]], dtype=np.float64)
    th_gs = val_select_threshold(y_cls[va_m], p_gs_cls_va)

    # Numeric codes for XGBoost
    X_tr_x, X_va_x, X_te_x = X_tr.copy(), X_va.copy(), X_te.copy()
    for c in cat_cols:
        X_tr_x[c] = X_tr_x[c].cat.codes.astype("float32")
        X_va_x[c] = X_va_x[c].cat.codes.astype("float32")
        X_te_x[c] = X_te_x[c].cat.codes.astype("float32")

    lgb_reg_preds, lgb_cls_preds = [], []
    xgb_reg_preds, xgb_cls_preds = [], []
    lgb_seed_res, xgb_seed_res = [], []
    last_lgb_reg = last_lgb_cls = last_xgb_reg = last_xgb_cls = None

    for sd in seeds:
        lr = lgb.LGBMRegressor(
            n_estimators=800, learning_rate=0.04, num_leaves=31, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=sd, n_jobs=4, verbose=-1,
        )
        lr.fit(X_tr, y_reg[tr_m], eval_set=[(X_va, y_reg[va_m])], callbacks=[lgb.early_stopping(40, verbose=False)])
        p_lr_te = lr.predict(X_te)
        lgb_reg_preds.append(p_lr_te)

        lc = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.04, num_leaves=31, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=sd, n_jobs=4, verbose=-1,
        )
        lc.fit(X_tr, y_cls[tr_m], eval_set=[(X_va, y_cls[va_m])], callbacks=[lgb.early_stopping(40, verbose=False)])
        p_lc_va = lc.predict_proba(X_va)[:, 1]
        p_lc_te = lc.predict_proba(X_te)[:, 1]
        th_lc = val_select_threshold(y_cls[va_m], p_lc_va)
        lgb_cls_preds.append(p_lc_te)
        lgb_seed_res.append({"seed": sd, "reg": reg_metrics(y_reg[te_m], p_lr_te), "cls": cls_metrics(y_cls[te_m], p_lc_te, th_lc)})

        xr = xgb.XGBRegressor(
            n_estimators=800, learning_rate=0.04, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=sd, n_jobs=4, early_stopping_rounds=40, tree_method="hist",
        )
        xr.fit(X_tr_x, y_reg[tr_m], eval_set=[(X_va_x, y_reg[va_m])], verbose=False)
        p_xr_te = xr.predict(X_te_x)
        xgb_reg_preds.append(p_xr_te)

        xc = xgb.XGBClassifier(
            n_estimators=800, learning_rate=0.04, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=sd, n_jobs=4, early_stopping_rounds=40, tree_method="hist", eval_metric="logloss",
        )
        xc.fit(X_tr_x, y_cls[tr_m], eval_set=[(X_va_x, y_cls[va_m])], verbose=False)
        p_xc_va = xc.predict_proba(X_va_x)[:, 1]
        p_xc_te = xc.predict_proba(X_te_x)[:, 1]
        th_xc = val_select_threshold(y_cls[va_m], p_xc_va)
        xgb_cls_preds.append(p_xc_te)
        xgb_seed_res.append({"seed": sd, "reg": reg_metrics(y_reg[te_m], p_xr_te), "cls": cls_metrics(y_cls[te_m], p_xc_te, th_xc)})
        last_lgb_reg, last_lgb_cls, last_xgb_reg, last_xgb_cls = lr, lc, xr, xc

    p_lgb_r_ens = np.mean(lgb_reg_preds, axis=0)
    p_lgb_c_ens = np.mean(lgb_cls_preds, axis=0)
    p_xgb_r_ens = np.mean(xgb_reg_preds, axis=0)
    p_xgb_c_ens = np.mean(xgb_cls_preds, axis=0)
    # Use seed[0] threshold (selected on val) for ensemble display
    th_lgb_ens = lgb_seed_res[0]["cls"]["threshold_val"]
    th_xgb_ens = xgb_seed_res[0]["cls"]["threshold_val"]

    groups_te = (df.loc[te_m, "fire_year"].astype(str) + "_" + df.loc[te_m, "region"].astype(str)).to_numpy()
    ci_lgb_mae = block_bootstrap_ci(y_reg[te_m], p_lgb_r_ens, groups_te, mean_absolute_error)
    ci_xgb_mae = block_bootstrap_ci(y_reg[te_m], p_xgb_r_ens, groups_te, mean_absolute_error)
    ci_lgb_pr = block_bootstrap_ci(y_cls[te_m], p_lgb_c_ens, groups_te, average_precision_score)
    ci_xgb_pr = block_bootstrap_ci(y_cls[te_m], p_xgb_c_ens, groups_te, average_precision_score)

    out: dict[str, Any] = {
        "label": label,
        "n_train": int(tr_m.sum()),
        "n_val": int(va_m.sum()),
        "n_test": int(te_m.sum()),
        "large_rate_train": round(float(y_cls[tr_m].mean()), 5),
        "large_rate_test": round(float(y_cls[te_m].mean()), 5),
        "baselines": {
            "train_mean_reg": reg_metrics(y_reg[te_m], np.full(te_m.sum(), tr_mean_r)),
            "train_median_reg": reg_metrics(y_reg[te_m], np.full(te_m.sum(), tr_med_r)),
            "geo_seasonal_mean_reg": reg_metrics(y_reg[te_m], p_gs_mean_te),
            "geo_seasonal_median_reg": reg_metrics(y_reg[te_m], p_gs_med_te),
            "train_prevalence_cls": cls_metrics(y_cls[te_m], np.full(te_m.sum(), tr_prev_c), 0.5),
            "geo_seasonal_cls": cls_metrics(y_cls[te_m], p_gs_cls_te, th_gs),
        },
        "lightgbm": {
            "seeds": lgb_seed_res,
            "mean_log1p_mae": round(float(np.mean([s["reg"]["log1p_mae"] for s in lgb_seed_res])), 5),
            "std_log1p_mae": round(float(np.std([s["reg"]["log1p_mae"] for s in lgb_seed_res])), 5),
            "mean_log1p_r2": round(float(np.mean([s["reg"]["log1p_r2"] for s in lgb_seed_res])), 5),
            "mean_pr_auc": round(float(np.mean([s["cls"]["pr_auc"] for s in lgb_seed_res])), 5),
            "ensemble_reg": reg_metrics(y_reg[te_m], p_lgb_r_ens),
            "ensemble_cls": cls_metrics(y_cls[te_m], p_lgb_c_ens, th_lgb_ens),
            "ci95_block_log1p_mae": ci_lgb_mae,
            "ci95_block_pr_auc": ci_lgb_pr,
        },
        "xgboost": {
            "seeds": xgb_seed_res,
            "mean_log1p_mae": round(float(np.mean([s["reg"]["log1p_mae"] for s in xgb_seed_res])), 5),
            "std_log1p_mae": round(float(np.std([s["reg"]["log1p_mae"] for s in xgb_seed_res])), 5),
            "mean_log1p_r2": round(float(np.mean([s["reg"]["log1p_r2"] for s in xgb_seed_res])), 5),
            "mean_pr_auc": round(float(np.mean([s["cls"]["pr_auc"] for s in xgb_seed_res])), 5),
            "ensemble_reg": reg_metrics(y_reg[te_m], p_xgb_r_ens),
            "ensemble_cls": cls_metrics(y_cls[te_m], p_xgb_c_ens, th_xgb_ens),
            "ci95_block_log1p_mae": ci_xgb_mae,
            "ci95_block_pr_auc": ci_xgb_pr,
        },
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        last_lgb_reg.booster_.save_model(str(save_dir / "lgb_reg_log1p_acres.txt"))
        last_lgb_cls.booster_.save_model(str(save_dir / "lgb_cls_large300.txt"))
        last_xgb_reg.save_model(str(save_dir / "xgb_reg_log1p_acres.json"))
        last_xgb_cls.save_model(str(save_dir / "xgb_cls_large300.json"))

        pred_df = df.loc[te_m, ["source_event_id", "fire_year", "discovery_doy", "state", "region", "fire_size_acres", "log1p_fire_size_acres", "is_large_fire_300ac"]].copy()
        pred_df["pred_lgb_log1p"] = p_lgb_r_ens
        pred_df["pred_xgb_log1p"] = p_xgb_r_ens
        pred_df["pred_gs_mean_log1p"] = p_gs_mean_te
        pred_df["prob_lgb_large300"] = p_lgb_c_ens
        pred_df["prob_xgb_large300"] = p_xgb_c_ens
        pred_df.to_parquet(save_dir / "test_predictions.parquet", index=False)

        # Latest-year 2024 diagnostic
        m24 = (pred_df["fire_year"] == 2024).to_numpy()
        if m24.sum() > 20:
            out["latest_year_2024"] = {
                "n": int(m24.sum()),
                "lightgbm_reg": reg_metrics(pred_df["log1p_fire_size_acres"].to_numpy()[m24], p_lgb_r_ens[m24]),
                "xgboost_reg": reg_metrics(pred_df["log1p_fire_size_acres"].to_numpy()[m24], p_xgb_r_ens[m24]),
                "geo_seasonal_reg": reg_metrics(pred_df["log1p_fire_size_acres"].to_numpy()[m24], p_gs_mean_te[m24]),
                "lightgbm_cls": cls_metrics(pred_df["is_large_fire_300ac"].to_numpy()[m24], p_lgb_c_ens[m24], th_lgb_ens),
                "xgboost_cls": cls_metrics(pred_df["is_large_fire_300ac"].to_numpy()[m24], p_xgb_c_ens[m24], th_xgb_ens),
            }

        # Region-stratified diagnostics
        reg_diag = {}
        for reg_name, grp in pred_df.groupby("region"):
            if len(grp) < 30:
                continue
            reg_diag[str(reg_name)] = {
                "n": int(len(grp)),
                "lgb_log1p_mae": round(float(mean_absolute_error(grp["log1p_fire_size_acres"], grp["pred_lgb_log1p"])), 4),
                "gs_log1p_mae": round(float(mean_absolute_error(grp["log1p_fire_size_acres"], grp["pred_gs_mean_log1p"])), 4),
                "lgb_log1p_r2": round(float(r2_score(grp["log1p_fire_size_acres"], grp["pred_lgb_log1p"])), 4),
                "large_rate": round(float(grp["is_large_fire_300ac"].mean()), 4),
            }
        out["region_diagnostics"] = reg_diag

        # Diagnostic plot: residuals + calibration + feature importance
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        resid = p_lgb_r_ens - pred_df["log1p_fire_size_acres"].to_numpy()
        axes[0].hist(resid, bins=40, color="#2563eb", alpha=0.8)
        axes[0].axvline(0, color="k", ls="--", lw=1)
        axes[0].set_title(f"LGB Residuals (log1p acres, n={len(resid)})")
        axes[0].set_xlabel("pred - actual")

        bins = np.linspace(0, 1, 11)
        yt = pred_df["is_large_fire_300ac"].to_numpy()
        xs, ys = [], []
        for i in range(10):
            m = (p_lgb_c_ens >= bins[i]) & (p_lgb_c_ens < bins[i + 1])
            if m.sum() >= 5:
                xs.append(p_lgb_c_ens[m].mean())
                ys.append(yt[m].mean())
        axes[1].plot([0, 1], [0, 1], "k--", lw=1)
        axes[1].plot(xs, ys, "o-", color="#dc2626", label="LGB")
        axes[1].set_title("Large-Fire (>=300ac) Calibration")
        axes[1].set_xlabel("Predicted prob")
        axes[1].set_ylabel("Observed freq")
        axes[1].set_xlim(0, max(0.5, max(xs, default=0.3) * 1.1))
        axes[1].set_ylim(0, max(0.5, max(ys, default=0.3) * 1.1))
        axes[1].legend()

        imp = last_lgb_reg.feature_importances_
        order = np.argsort(imp)[::-1]
        axes[2].barh([feat_cols[i] for i in order][::-1], imp[order][::-1], color="#059669")
        axes[2].set_title("LGB Gain/Split Importance (log1p)")
        plt.tight_layout()
        fig.savefig(save_dir / "p5_v2_diagnostics.png", dpi=140)
        plt.close(fig)

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/public/processed/tabular/fpa_fod_v2.parquet")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p5_fpa_fod_v2")
    ap.add_argument("--seeds", default="42,101,202")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_path = Path(args.parquet)
    df = pd.read_parquet(p_path)
    df = df[df["fire_size_acres"].notna() & (df["fire_size_acres"] >= 0)].reset_index(drop=True)
    t0 = time.perf_counter()

    # 1. Strict temporal holdout
    tr_t = (df["split"] == "train").to_numpy()
    va_t = (df["split"] == "tune").to_numpy()
    te_t = (df["split"] == "test").to_numpy()
    print(f"[P5 v2] Temporal: train={tr_t.sum():,} val={va_t.sum():,} test={te_t.sum():,}", flush=True)
    temp_res = run_split_eval(df, tr_t, va_t, te_t, seeds, "temporal_1992_2017__2018_2020__2021_2024", save_dir=out_dir)

    # 2. Geographic holdout (hold out Mountain_West + Southwest completely!)
    geo_te = df["region"].isin(["Mountain_West", "Southwest"]).to_numpy()
    rem = ~geo_te
    # Inside remaining regions, split val by year (2018-2024) for early stopping only
    geo_va = rem & (df["fire_year"] >= 2018).to_numpy()
    geo_tr = rem & (df["fire_year"] < 2018).to_numpy()
    print(f"[P5 v2] Geographic holdout (Mountain_West+Southwest): train={geo_tr.sum():,} val={geo_va.sum():,} test={geo_te.sum():,}", flush=True)
    geo_res = run_split_eval(df, geo_tr, geo_va, geo_te, seeds, "geo_holdout_MountainWest_Southwest", save_dir=None)

    dt = time.perf_counter() - t0
    metrics = {
        "experiment_id": "P5_fpa_fod_v2",
        "task_description": "Retrospective final-fire-size prediction using discovery-time information ONLY (NOT fine-grid spread forecasting).",
        "dataset_path": str(p_path),
        "dataset_sha256": hashlib.sha256(p_path.read_bytes()).hexdigest(),
        "total_rows": int(len(df)),
        "years": [int(df["fire_year"].min()), int(df["fire_year"].max())],
        "n_years": int(df["fire_year"].nunique()),
        "n_states": int(df["state"].nunique()),
        "doy_quantiles": {str(q): round(float(v), 1) for q, v in df["discovery_doy"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).items()},
        "seeds": seeds,
        "feature_audit": FEATURE_AUDIT,
        "temporal_holdout": temp_res,
        "geographic_holdout": geo_res,
        "elapsed_s": round(dt, 2),
        "pilot_v1_preserved": "experiments/public_multimodal/p5_fpa_fod/",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Model card
    card = f"""# Model Card — P5 FPA-FOD v2 (`P5_fpa_fod_v2`)

- **Task**: Retrospective final-fire-size prediction using discovery-time information ONLY (`log1p_fire_size_acres` and `is_large_fire_300ac`). **NOT** a fine-grid wildfire spread forecast.
- **Data**: USDA Forest Service FPA-FOD 7th Edition (`US Government Public Domain`), unbiased stratified offset sampling across {metrics['n_years']} years ({metrics['years'][0]}–{metrics['years'][1]}), `{metrics['total_rows']:,}` records across `{metrics['n_states']}` states/territories.
- **Fixes vs P5_pilot_v1**: Pilot v1 sampled the first 1,500 rows/year without shuffling (90% Jan–Feb DOY<=61!). v2 spans {metrics['years'][0]}–{metrics['years'][1]} with evenly-spaced offset strata (DOY median={metrics['doy_quantiles']['0.5']}, q10={metrics['doy_quantiles']['0.1']}, q90={metrics['doy_quantiles']['0.9']}).
- **Temporal holdout (`1992–2017` train / `2018–2020` val / `2021–2024` test)**:
  - Train median baseline: log1p MAE=`{temp_res['baselines']['train_median_reg']['log1p_mae']}`, R²=`{temp_res['baselines']['train_median_reg']['log1p_r2']}`
  - Geo/seasonal baseline: log1p MAE=`{temp_res['baselines']['geo_seasonal_mean_reg']['log1p_mae']}`, R²=`{temp_res['baselines']['geo_seasonal_mean_reg']['log1p_r2']}`
  - LightGBM (ens): log1p MAE=`{temp_res['lightgbm']['ensemble_reg']['log1p_mae']}` (95% block CI `{temp_res['lightgbm']['ci95_block_log1p_mae']}`), R²=`{temp_res['lightgbm']['ensemble_reg']['log1p_r2']}`, Spearman=`{temp_res['lightgbm']['ensemble_reg']['spearman']}`, Large-fire PR-AUC=`{temp_res['lightgbm']['ensemble_cls']['pr_auc']}` (prev=`{temp_res['large_rate_test']}`)
  - XGBoost (ens): log1p MAE=`{temp_res['xgboost']['ensemble_reg']['log1p_mae']}` (95% block CI `{temp_res['xgboost']['ci95_block_log1p_mae']}`), R²=`{temp_res['xgboost']['ensemble_reg']['log1p_r2']}`, Spearman=`{temp_res['xgboost']['ensemble_reg']['spearman']}`, Large-fire PR-AUC=`{temp_res['xgboost']['ensemble_cls']['pr_auc']}`
- **Geographic holdout (Mountain_West + Southwest unseen)**:
  - Geo/seasonal mean baseline: log1p MAE=`{geo_res['baselines']['geo_seasonal_mean_reg']['log1p_mae']}`, R²=`{geo_res['baselines']['geo_seasonal_mean_reg']['log1p_r2']}`
  - LightGBM (ens): log1p MAE=`{geo_res['lightgbm']['ensemble_reg']['log1p_mae']}`, R²=`{geo_res['lightgbm']['ensemble_reg']['log1p_r2']}`, PR-AUC=`{geo_res['lightgbm']['ensemble_cls']['pr_auc']}`
- **Limitations**: No discovery-time weather, fuels, terrain, or suppression resource inputs are included yet. Back-transformed original-acres RMSE is dominated by rare megafires (heavy tail). Cause fields are excluded because they are often determined post-investigation.
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"DONE P5 v2 metrics saved to {out_dir / 'metrics.json'} ({dt:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
