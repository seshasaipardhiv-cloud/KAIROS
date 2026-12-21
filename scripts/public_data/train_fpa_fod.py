"""Experiment P5: FPA-FOD tabular event-outcome modeling (pre-event / discovery-time features ONLY).

Strictly avoids outcome leakage:
  - FORBIDDEN inputs: fire_size, fire_size_class, cont_date, cont_doy, cont_time, mtbs_id.
  - PERMITTED inputs: fire_year, discovery_doy, discovery_hour (from discovery_time),
    latitude, longitude, state, owner_descr, source_system_type, nwcg_reporting_agency.
  - Note: nwcg_cause_classification/general_cause is excluded from the strict discovery-time
    model (since cause is often finalized post-investigation!).

Split: strict forward-in-time (2022=train, 2023=tune/val, 2024=held-out test).
Tasks:
  1. Regression: log1p(fire_size_acres)
  2. Binary classification: is_large_fire_300ac (fire_size >= 300 acres, NWCG Class E+)
Models: LightGBM + XGBoost + simple constant/prior baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def parse_hour(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().zfill(4)
    if len(s) >= 2 and s[:2].isdigit():
        return float(int(s[:2]))
    return np.nan


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = pd.DataFrame(index=df.index)
    out["discovery_doy"] = pd.to_numeric(df.get("discovery_doy"), errors="coerce")
    doy = out["discovery_doy"].fillna(180.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["discovery_hour"] = df["discovery_time"].apply(parse_hour) if "discovery_time" in df.columns else np.nan
    out["discovery_hour_missing"] = out["discovery_hour"].isna().astype("float32")
    out["latitude"] = pd.to_numeric(df.get("latitude"), errors="coerce")
    out["longitude"] = pd.to_numeric(df.get("longitude"), errors="coerce")
    for col in ("state", "owner_descr", "nwcg_reporting_agency", "source_system_type"):
        if col in df.columns:
            out[col] = df[col].fillna("MISSING").astype("category")
    return out, list(out.columns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/public/processed/tabular/fpa_fod.parquet")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p5_fpa_fod")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_path = Path(args.parquet)
    df = pd.read_parquet(p_path)
    df = df[df["fire_size_acres"].notna() & (df["fire_size_acres"] >= 0)].reset_index(drop=True)
    data_sha = hashlib.sha256(p_path.read_bytes()).hexdigest()

    X, feat_cols = build_features(df)
    y_reg = df["log1p_fire_size_acres"].to_numpy(dtype=np.float64)
    y_cls = df["is_large_fire_300ac"].to_numpy(dtype=np.int32)

    tr_m = (df["split"] == "train").to_numpy()
    va_m = (df["split"] == "tune").to_numpy()
    te_m = (df["split"] == "test").to_numpy()
    print(f"FPA-FOD splits: train={tr_m.sum():,} tune={va_m.sum():,} test={te_m.sum():,} | large_rate_test={y_cls[te_m].mean():.4f}", flush=True)

    # Align categorical codes strictly using train categories
    cat_cols = [c for c in feat_cols if str(X[c].dtype) == "category"]
    for c in cat_cols:
        cats = X.loc[tr_m, c].cat.categories
        X[c] = X[c].cat.set_categories(cats)

    X_tr, X_va, X_te = X.loc[tr_m], X.loc[va_m], X.loc[te_m]

    # Simple baselines (train-only mean / prevalence)
    reg_const = float(np.mean(y_reg[tr_m]))
    cls_const = float(np.mean(y_cls[tr_m]))
    base_reg_te = {
        "mae": round(float(mean_absolute_error(y_reg[te_m], np.full(te_m.sum(), reg_const))), 5),
        "rmse": round(float(np.sqrt(mean_squared_error(y_reg[te_m], np.full(te_m.sum(), reg_const)))), 5),
        "r2": round(float(r2_score(y_reg[te_m], np.full(te_m.sum(), reg_const))), 5),
    }
    base_cls_te = {
        "brier": round(float(brier_score_loss(y_cls[te_m], np.full(te_m.sum(), cls_const))), 5),
        "pr_auc": round(float(average_precision_score(y_cls[te_m], np.full(te_m.sum(), cls_const))), 5),
    }

    # --- LightGBM Regression ---
    t0 = time.perf_counter()
    lgb_reg = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=args.seed, n_jobs=4, verbose=-1,
    )
    lgb_reg.fit(X_tr, y_reg[tr_m], eval_set=[(X_va, y_reg[va_m])], callbacks=[lgb.early_stopping(30, verbose=False)])
    va_pr = lgb_reg.predict(X_va)
    te_pr = lgb_reg.predict(X_te)
    lgb_reg_time = time.perf_counter() - t0
    lgb_reg.booster_.save_model(str(out_dir / "lgb_reg_log1p_acres.txt"))

    # --- LightGBM Classification (rare positive >= 300 acres) ---
    t0 = time.perf_counter()
    pos_rate = max(float(y_cls[tr_m].mean()), 1e-4)
    lgb_cls = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=1.0, random_state=args.seed, n_jobs=4, verbose=-1,
    )
    lgb_cls.fit(X_tr, y_cls[tr_m], eval_set=[(X_va, y_cls[va_m])], callbacks=[lgb.early_stopping(30, verbose=False)])
    va_pc = lgb_cls.predict_proba(X_va)[:, 1]
    te_pc = lgb_cls.predict_proba(X_te)[:, 1]
    # Pick F1 threshold on val only
    best_th, best_f1 = 0.5, 0.0
    for th in np.linspace(0.02, 0.5, 25):
        f1 = f1_score(y_cls[va_m], (va_pc >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    lgb_cls_time = time.perf_counter() - t0
    lgb_cls.booster_.save_model(str(out_dir / "lgb_cls_large300.txt"))

    # --- XGBoost Regression & Classification (numeric codes for categories) ---
    X_tr_x, X_va_x, X_te_x = X_tr.copy(), X_va.copy(), X_te.copy()
    for c in cat_cols:
        X_tr_x[c] = X_tr_x[c].cat.codes.astype("float32")
        X_va_x[c] = X_va_x[c].cat.codes.astype("float32")
        X_te_x[c] = X_te_x[c].cat.codes.astype("float32")

    t0 = time.perf_counter()
    xgb_reg = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        random_state=args.seed, n_jobs=4, early_stopping_rounds=30, tree_method="hist",
    )
    xgb_reg.fit(X_tr_x, y_reg[tr_m], eval_set=[(X_va_x, y_reg[va_m])], verbose=False)
    x_va_pr = xgb_reg.predict(X_va_x)
    x_te_pr = xgb_reg.predict(X_te_x)
    xgb_reg_time = time.perf_counter() - t0
    xgb_reg.save_model(str(out_dir / "xgb_reg_log1p_acres.json"))

    t0 = time.perf_counter()
    xgb_cls = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
        random_state=args.seed, n_jobs=4, early_stopping_rounds=30, tree_method="hist", eval_metric="logloss",
    )
    xgb_cls.fit(X_tr_x, y_cls[tr_m], eval_set=[(X_va_x, y_cls[va_m])], verbose=False)
    x_va_pc = xgb_cls.predict_proba(X_va_x)[:, 1]
    x_te_pc = xgb_cls.predict_proba(X_te_x)[:, 1]
    xgb_cls_time = time.perf_counter() - t0
    xgb_cls.save_model(str(out_dir / "xgb_cls_large300.json"))

    # Feature importance plot
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    imp = pd.Series(lgb_reg.feature_importances_, index=feat_cols).sort_values()
    ax.barh(imp.index, imp.values, color="#2a9d8f")
    ax.set_title("P5 FPA-FOD LightGBM Regressor Feature Importance (Discovery-Time Only)")
    ax.set_xlabel("Split importance")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=140)
    plt.close(fig)

    metrics = {
        "experiment_id": "P5_fpa_fod_discovery_time",
        "dataset_id": "fpa_fod",
        "data_sha256": data_sha,
        "provenance": "observed (USFS FPA-FOD 7th Ed.)",
        "split_strategy": "strict forward-in-time by fire_year (2022=train, 2023=tune, 2024=test)",
        "n_train": int(tr_m.sum()),
        "n_tune": int(va_m.sum()),
        "n_test": int(te_m.sum()),
        "features": feat_cols,
        "forbidden_leakage_columns_excluded": ["fire_size", "fire_size_class", "cont_date", "cont_doy", "cont_time", "mtbs_id", "nwcg_general_cause"],
        "large_fire_threshold_acres": 300.0,
        "large_fire_prevalence_train": round(float(y_cls[tr_m].mean()), 5),
        "large_fire_prevalence_test": round(float(y_cls[te_m].mean()), 5),
        "seed": args.seed,
        "baselines": {"train_mean_reg_test": base_reg_te, "train_prev_cls_test": base_cls_te},
        "lightgbm_reg": {
            "val_mae": round(float(mean_absolute_error(y_reg[va_m], va_pr)), 5),
            "val_rmse": round(float(np.sqrt(mean_squared_error(y_reg[va_m], va_pr))), 5),
            "val_r2": round(float(r2_score(y_reg[va_m], va_pr)), 5),
            "test_mae": round(float(mean_absolute_error(y_reg[te_m], te_pr)), 5),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_reg[te_m], te_pr))), 5),
            "test_r2": round(float(r2_score(y_reg[te_m], te_pr)), 5),
            "train_time_s": round(lgb_reg_time, 3),
            "best_iter": int(lgb_reg.best_iteration_ or 0),
        },
        "xgboost_reg": {
            "val_mae": round(float(mean_absolute_error(y_reg[va_m], x_va_pr)), 5),
            "val_rmse": round(float(np.sqrt(mean_squared_error(y_reg[va_m], x_va_pr))), 5),
            "val_r2": round(float(r2_score(y_reg[va_m], x_va_pr)), 5),
            "test_mae": round(float(mean_absolute_error(y_reg[te_m], x_te_pr)), 5),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_reg[te_m], x_te_pr))), 5),
            "test_r2": round(float(r2_score(y_reg[te_m], x_te_pr)), 5),
            "train_time_s": round(xgb_reg_time, 3),
            "best_iter": int(xgb_reg.best_iteration or 0),
        },
        "lightgbm_cls": {
            "val_pr_auc": round(float(average_precision_score(y_cls[va_m], va_pc)), 5),
            "val_roc_auc": round(float(roc_auc_score(y_cls[va_m], va_pc)), 5),
            "val_best_f1": round(best_f1, 5),
            "val_threshold": round(best_th, 4),
            "test_pr_auc": round(float(average_precision_score(y_cls[te_m], te_pc)), 5),
            "test_roc_auc": round(float(roc_auc_score(y_cls[te_m], te_pc)), 5),
            "test_f1_at_val_th": round(float(f1_score(y_cls[te_m], (te_pc >= best_th).astype(int), zero_division=0)), 5),
            "test_brier": round(float(brier_score_loss(y_cls[te_m], te_pc)), 5),
            "train_time_s": round(lgb_cls_time, 3),
        },
        "xgboost_cls": {
            "val_pr_auc": round(float(average_precision_score(y_cls[va_m], x_va_pc)), 5),
            "val_roc_auc": round(float(roc_auc_score(y_cls[va_m], x_va_pc)), 5),
            "test_pr_auc": round(float(average_precision_score(y_cls[te_m], x_te_pc)), 5),
            "test_roc_auc": round(float(roc_auc_score(y_cls[te_m], x_te_pc)), 5),
            "test_brier": round(float(brier_score_loss(y_cls[te_m], x_te_pc)), 5),
            "train_time_s": round(xgb_cls_time, 3),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    # Save held-out test predictions sample
    pred_df = pd.DataFrame({
        "source_event_id": df.loc[te_m, "source_event_id"].values,
        "y_log1p_acres": y_reg[te_m],
        "lgb_pred_log1p_acres": te_pr,
        "xgb_pred_log1p_acres": x_te_pr,
        "y_large300": y_cls[te_m],
        "lgb_prob_large300": te_pc,
        "xgb_prob_large300": x_te_pc,
    })
    pred_df.to_parquet(out_dir / "test_predictions.parquet", index=False)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
