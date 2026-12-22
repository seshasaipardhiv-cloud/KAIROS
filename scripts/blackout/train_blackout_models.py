"""Train, calibrate, validate, and lock all THE BLACKOUT models on CPU.

Models trained on exact supplied data under data/blackout/processed/:
  0. Burnability Model (4,096 unique terrain cells, 5-fold spatial-block CV)
  1. Model 1 — Fire Transition Hazard (12,000 historical transitions, GroupKFold by scenario_id 0..119)
  2. Model 2 — Blackout State Estimator (burning_now, affected_now on CAL01 ONLY)
  3. Model 3 — 30/60-min Spread Forecaster (new_affected_3, new_affected_6 on CAL01 ONLY)

Validation protocols (ZERO train metrics reported as held-out!):
  - Model 0: 5-fold contiguous spatial-block CV
  - Model 1: 5-fold GroupKFold by scenario_id (0..119) + inner group calibration split
  - Models 2 & 3:
      * Temporal holdout: train [18,30,42] -> val 54 -> locked test 66
      * Rolling-origin temporal CV: [18]->30, [18,30]->42, [18,30,42]->54, [18,30,42,54]->66
      * Spatial-block 4-fold CV (4x4 blocks of 16x16 cells; all 5 timestamps grouped together!)

Zero BLIND01/BLIND02 data are touched during training, tuning, calibration, or selection.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "blackout"))

from features_asof import (  # noqa: E402
    GRID_COLS,
    GRID_ROWS,
    build_asof_checkpoint_features,
)
from physics_smc import (  # noqa: E402
    prepare_static_terrain_arrays,
    rothermel_m2_reference_spread,
    run_hazard_smc_posterior,
)

PROC_DIR = ROOT / "data" / "blackout" / "processed"
EXP_DIR = ROOT / "experiments" / "blackout"
MODEL_DIR = EXP_DIR / "models"
METRICS_DIR = EXP_DIR / "metrics"
CONFIG_DIR = EXP_DIR / "configs"
FEAT_DIR = EXP_DIR / "features"

SEED = 42
CUTOFFS = [18, 30, 42, 54, 66]
IGNITION_RC = (31, 31)


def set_all_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    pred = (yp >= threshold).astype(np.int32)
    pos = int(yt.sum())
    neg = int(len(yt) - pos)
    if pos == 0 or neg == 0:
        roc = float("nan")
        pr = float("nan")
    else:
        roc = float(roc_auc_score(yt, yp))
        pr = float(average_precision_score(yt, yp))
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    return {
        "n": int(len(yt)),
        "pos": pos,
        "pos_rate": round(pos / max(1, len(yt)), 5),
        "pr_auc": round(pr, 5) if np.isfinite(pr) else None,
        "roc_auc": round(roc, 5) if np.isfinite(roc) else None,
        "brier": round(float(brier_score_loss(yt, yp)), 5),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 5),
        "ece_10": round(compute_ece(yt, yp, 10), 5),
        "threshold": round(float(threshold), 4),
        "f1_at_thr": round(float(f1_score(yt, pred, zero_division=0)), 5),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        f = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f = f
            best_t = float(t)
    return best_t


class TemperatureCalibrator:
    """1-parameter Platt/temperature scaling in logit space (smooth, monotone, low variance)."""

    def __init__(self) -> None:
        self.a = 1.0
        self.b = 0.0

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "TemperatureCalibrator":
        p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        logit = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=10.0, solver="lbfgs")
        lr.fit(logit, np.asarray(y_true, dtype=np.int32))
        self.a = float(lr.coef_[0, 0])
        self.b = float(lr.intercept_[0])
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        logit = np.log(p / (1.0 - p))
        z = np.clip(self.a * logit + self.b, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    def to_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b}


def make_spatial_block_ids(n_blocks_side: int = 4) -> np.ndarray:
    """Assign each cell in 64x64 grid to one of n_blocks_side^2 contiguous square blocks."""
    yy, xx = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]
    bsz = GRID_ROWS // n_blocks_side
    return (yy // bsz) * n_blocks_side + (xx // bsz)


def make_border_interior_mask(block_ids: np.ndarray, pad: int = 2) -> np.ndarray:
    """True for cells at least `pad` pixels away from any spatial-block boundary."""
    mask = np.ones_like(block_ids, dtype=bool)
    H, W = block_ids.shape
    for r in range(H):
        for c in range(W):
            b = block_ids[r, c]
            r0, r1 = max(0, r - pad), min(H, r + pad + 1)
            c0, c1 = max(0, c - pad), min(W, c + pad + 1)
            if not np.all(block_ids[r0:r1, c0:c1] == b):
                mask[r, c] = False
    return mask


# ----------------- COMPACT PYTORCH MODELS (CPU-FRIENDLY) ----------------- #
class HazardMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiHeadGridCNN(nn.Module):
    """Compact residual 2D CNN with shared spatial representation and 2 binary heads.

    Designed for small-N CPU training (~55K params): dilated receptive field captures
    multi-cell spread context without heavy overfitting on a single labelled scenario.
    """

    def __init__(self, in_ch: int, base: int = 24, dropout: float = 0.20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1, bias=False),
            nn.GroupNorm(4, base),
            nn.SiLU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1, bias=False),
            nn.GroupNorm(4, base),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(base, base, 3, padding=1, bias=False),
            nn.GroupNorm(4, base),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, base * 2),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(base * 2, base * 2, 3, padding=1, bias=False),
            nn.GroupNorm(8, base * 2),
        )
        self.proj = nn.Conv2d(base, base * 2, 1, bias=False)
        self.act = nn.SiLU()
        self.head_a = nn.Conv2d(base * 2, 1, 1)
        self.head_b = nn.Conv2d(base * 2, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(self.proj(h) + self.b2(h))
        return self.head_a(h).squeeze(1), self.head_b(h).squeeze(1)


def train_grid_cnn(
    X_train: np.ndarray,     # (N_t, C, 64, 64)
    yA_train: np.ndarray,    # (N_t, 64, 64)
    yB_train: np.ndarray,    # (N_t, 64, 64)
    mask_train: np.ndarray,  # (N_t, 64, 64) bool
    X_eval: np.ndarray,      # (N_e, C, 64, 64)
    epochs: int = 120,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
    seed: int = SEED,
    base_ch: int = 24,
    pos_weight_scale: float = 1.0,
) -> tuple[MultiHeadGridCNN, dict[str, Any], np.ndarray, np.ndarray]:
    """Train MultiHeadGridCNN with train-only channel standardization & masked BCE loss."""
    set_all_seeds(seed)
    # Channel-wise mean/std strictly from masked training pixels!
    C = X_train.shape[1]
    mean = np.zeros(C, dtype=np.float32)
    std = np.ones(C, dtype=np.float32)
    for c in range(C):
        vals = X_train[:, c][mask_train]
        m = float(np.mean(vals)) if vals.size else 0.0
        s = float(np.std(vals)) if vals.size else 1.0
        mean[c] = m
        std[c] = s if s > 1e-6 else 1.0

    def _norm(X: np.ndarray) -> torch.Tensor:
        Xn = (X - mean[None, :, None, None]) / std[None, :, None, None]
        return torch.from_numpy(np.clip(Xn, -10.0, 10.0).astype(np.float32))

    xt = _norm(X_train)
    xe = _norm(X_eval)
    ytA = torch.from_numpy(yA_train.astype(np.float32))
    ytB = torch.from_numpy(yB_train.astype(np.float32))
    mt = torch.from_numpy(mask_train.astype(np.float32))

    # Mild positive weighting cap (keeps calibration healthy while learning sparse positives)
    rA = float(yA_train[mask_train].mean()) if mask_train.any() else 0.1
    rB = float(yB_train[mask_train].mean()) if mask_train.any() else 0.1
    pwA = float(np.clip(np.sqrt((1.0 - rA) / max(rA, 1e-3)) * pos_weight_scale, 1.0, 4.0))
    pwB = float(np.clip(np.sqrt((1.0 - rB) / max(rB, 1e-3)) * pos_weight_scale, 1.0, 4.0))

    model = MultiHeadGridCNN(in_ch=C, base=base_ch, dropout=0.20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossA_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pwA))
    lossB_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pwB))

    den = mt.sum().clamp_min(1.0)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        # Subtle Gaussian feature jitter regularization for small-N training
        noise = torch.randn_like(xt) * 0.03
        oA, oB = model(xt + noise)
        lA = (lossA_fn(oA, ytA) * mt).sum() / den
        lB = (lossB_fn(oB, ytB) * mt).sum() / den
        loss = lA + lB
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pA_logit, pB_logit = model(xe)
        pA = torch.sigmoid(pA_logit).numpy().astype(np.float32)
        pB = torch.sigmoid(pB_logit).numpy().astype(np.float32)

    norm_stats = {"mean": mean.tolist(), "std": std.tolist(), "in_ch": C, "base_ch": base_ch, "epochs": epochs}
    return model, norm_stats, pA, pB


def predict_grid_cnn(model: MultiHeadGridCNN, norm_stats: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.array(norm_stats["mean"], dtype=np.float32)
    std = np.array(norm_stats["std"], dtype=np.float32)
    Xn = np.clip((X - mean[None, :, None, None]) / std[None, :, None, None], -10.0, 10.0).astype(np.float32)
    model.eval()
    with torch.no_grad():
        oA, oB = model(torch.from_numpy(Xn))
        return torch.sigmoid(oA).numpy().astype(np.float32), torch.sigmoid(oB).numpy().astype(np.float32)


def enforce_logical_consistency(
    p_burning: np.ndarray,
    p_affected: np.ndarray,
    p_new3: np.ndarray,
    p_new6: np.ndarray,
    p_burnable: np.ndarray,
) -> dict[str, np.ndarray]:
    """Enforce physical probability ordering WITHOUT overwriting raw outputs stored separately."""
    bp = np.clip(p_burnable, 0.0, 1.0)
    b = np.clip(p_burning, 0.0, bp)
    a = np.clip(np.maximum(p_affected, b), 0.0, bp)
    rem = np.clip(bp - a, 0.0, bp)
    n6 = np.clip(p_new6, 0.0, rem)
    n3 = np.clip(np.minimum(p_new3, n6), 0.0, rem)
    return {
        "burning_now": b.astype(np.float32),
        "affected_now": a.astype(np.float32),
        "new_affected_3": n3.astype(np.float32),
        "new_affected_6": n6.astype(np.float32),
        "burnable": bp.astype(np.float32),
    }


# ----------------- STAGE 0: BURNABILITY MODEL ----------------- #
def train_burnability(terrain_df: pd.DataFrame, cal_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    print("[0/4] Training static Burnability model (4,096 unique cells, 5-fold spatial-block CV)...")
    c18 = cal_df[cal_df["cutoff_step"] == 18].sort_values("cell_idx").reset_index(drop=True)
    y = c18["burnable"].to_numpy(dtype=np.int32)
    lc = terrain_df["land_cover"].astype(str)
    feat_names = [
        "elevation_m", "slope_rad", "fuel_density_clean", "fuel_density_is_missing",
        "fuel_moisture_clean", "fuel_moisture_is_missing",
        "lc_forest", "lc_grass", "lc_shrub", "lc_rock",
    ]
    X_raw = np.column_stack([
        terrain_df["elevation_m"].to_numpy(dtype=np.float64),
        terrain_df["slope_rad"].to_numpy(dtype=np.float64),
        terrain_df["fuel_density_clean"].to_numpy(dtype=np.float64),
        terrain_df["fuel_density_is_missing"].to_numpy(dtype=np.float64),
        terrain_df["fuel_moisture_clean"].to_numpy(dtype=np.float64),
        terrain_df["fuel_moisture_is_missing"].to_numpy(dtype=np.float64),
        (lc == "forest").to_numpy(dtype=np.float64),
        (lc == "grass").to_numpy(dtype=np.float64),
        (lc == "shrub").to_numpy(dtype=np.float64),
        (lc == "rock").to_numpy(dtype=np.float64),
    ])

    block_ids = make_spatial_block_ids(4).reshape(-1)
    # Also test WITHOUT land_cover == 'rock' to see terrain-only predictability
    groups = block_ids
    gkf = GroupKFold(n_splits=5)

    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_lgb = np.zeros(len(y), dtype=np.float64)
    oof_lgb_norock = np.zeros(len(y), dtype=np.float64)
    fold_preds = []

    for fold, (tr, va) in enumerate(gkf.split(X_raw, y, groups)):
        Xtr, Xva = X_raw[tr].copy(), X_raw[va].copy()
        for col_i in (2, 4):
            med = float(np.nanmedian(Xtr[:, col_i]))
            Xtr[:, col_i] = np.where(np.isfinite(Xtr[:, col_i]), Xtr[:, col_i], med)
            Xva[:, col_i] = np.where(np.isfinite(Xva[:, col_i]), Xva[:, col_i], med)

        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=2.0, max_iter=500, random_state=SEED + fold)
        lr.fit(sc.transform(Xtr), y[tr])
        oof_lr[va] = lr.predict_proba(sc.transform(Xva))[:, 1]

        clf = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, random_state=SEED + fold, n_jobs=2, verbose=-1,
        )
        clf.fit(Xtr, y[tr])
        oof_lgb[va] = clf.predict_proba(Xva)[:, 1]

        clf_nr = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, random_state=SEED + fold, n_jobs=2, verbose=-1,
        )
        clf_nr.fit(Xtr[:, :6], y[tr])
        oof_lgb_norock[va] = clf_nr.predict_proba(Xva[:, :6])[:, 1]

        # Full-grid prediction for fold uncertainty estimate
        Xall = X_raw.copy()
        for col_i in (2, 4):
            med = float(np.nanmedian(Xtr[:, col_i]))
            Xall[:, col_i] = np.where(np.isfinite(Xall[:, col_i]), Xall[:, col_i], med)
        fold_preds.append(clf.predict_proba(Xall)[:, 1])

    oof_std = np.std(np.stack(fold_preds, axis=0), axis=0).astype(np.float32)

    # Final refit on all 4,096 terrain cells (explicitly recording imputation medians)
    meds = {str(i): float(np.nanmedian(X_raw[:, i])) for i in (2, 4)}
    X_full = X_raw.copy()
    for col_i in (2, 4):
        X_full[:, col_i] = np.where(np.isfinite(X_full[:, col_i]), X_full[:, col_i], meds[str(col_i)])
    final_model = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.05, num_leaves=15,
        min_child_samples=10, random_state=SEED, n_jobs=2, verbose=-1,
    )
    final_model.fit(X_full, y)
    p_final = final_model.predict_proba(X_full)[:, 1].astype(np.float32)

    out_dir = MODEL_DIR / "burnability"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "model_lgb.pkl").open("wb") as f:
        pickle.dump({"model": final_model, "feature_names": feat_names, "medians": meds}, f)

    metrics = {
        "n_unique_cells": int(len(y)),
        "burnable_positive": int(y.sum()),
        "non_burnable_rock_alignment": round(float(((lc != "rock").to_numpy(dtype=np.int32) == y).mean()), 6),
        "cv_protocol": "5-fold contiguous spatial-block GroupKFold (4x4 blocks of 16x16 cells)",
        "logistic_regression_oof": binary_metrics(y, oof_lr, 0.5),
        "lightgbm_oof": binary_metrics(y, oof_lgb, 0.5),
        "lightgbm_no_landcover_oof": binary_metrics(y, oof_lgb_norock, 0.5),
        "uncertainty_fold_std_mean": round(float(oof_std.mean()), 6),
        "uncertainty_fold_std_max": round(float(oof_std.max()), 6),
        "note": "On CAL01, burnable == (land_cover != 'rock') exactly (100% alignment). No-land-cover ablation tests elevation/slope/fuel predictability alone.",
    }
    np.savez_compressed(
        FEAT_DIR / "burnability_oof.npz",
        oof_prob=oof_lgb.astype(np.float32).reshape(GRID_ROWS, GRID_COLS),
        final_prob=p_final.reshape(GRID_ROWS, GRID_COLS),
        fold_std=oof_std.reshape(GRID_ROWS, GRID_COLS),
        y_true=y.reshape(GRID_ROWS, GRID_COLS),
    )
    print(f"    OOF LGB ROC-AUC={metrics['lightgbm_oof']['roc_auc']} Brier={metrics['lightgbm_oof']['brier']} | No-LC ROC-AUC={metrics['lightgbm_no_landcover_oof']['roc_auc']}")
    return oof_lgb.astype(np.float32).reshape(GRID_ROWS, GRID_COLS), oof_std.reshape(GRID_ROWS, GRID_COLS), metrics


# ----------------- STAGE 1: MODEL 1 (FIRE TRANSITION HAZARD) ----------------- #
def train_transition_hazard(ht_df: pd.DataFrame) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    print("[1/4] Training Model 1 — Fire Transition Hazard (12,000 rows, GroupKFold by scenario_id)...")
    feat_cols = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "moisture_is_missing"]
    X_raw = ht_df[feat_cols].astype(np.float64).to_numpy()
    y = ht_df["ignited_next_step"].to_numpy(dtype=np.int32)
    groups = ht_df["scenario_id"].to_numpy(dtype=np.int32)

    gkf = GroupKFold(n_splits=5)
    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_lgb = np.zeros(len(y), dtype=np.float64)
    oof_xgb = np.zeros(len(y), dtype=np.float64)
    oof_mlp = np.zeros(len(y), dtype=np.float64)
    oof_lgb_platt = np.zeros(len(y), dtype=np.float64)
    oof_lgb_iso = np.zeros(len(y), dtype=np.float64)
    oof_xgb_platt = np.zeros(len(y), dtype=np.float64)

    for fold, (tr, va) in enumerate(gkf.split(X_raw, y, groups)):
        Xtr, Xva = X_raw[tr].copy(), X_raw[va].copy()
        ytr, gtr = y[tr], groups[tr]
        moist_med = float(np.nanmedian(Xtr[:, 1]))
        Xtr[:, 1] = np.where(np.isfinite(Xtr[:, 1]), Xtr[:, 1], moist_med)
        Xva[:, 1] = np.where(np.isfinite(Xva[:, 1]), Xva[:, 1], moist_med)

        # Logistic baseline
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=SEED + fold)
        lr.fit(sc.transform(Xtr), ytr)
        oof_lr[va] = lr.predict_proba(sc.transform(Xva))[:, 1]

        # Inner group split strictly inside training fold for honest calibration fitting
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + fold)
        sub_tr, sub_cal = next(gss.split(Xtr, ytr, gtr))

        # LightGBM (inner -> calibrate -> refit full tr for base OOF)
        lgb_params = dict(
            n_estimators=260, learning_rate=0.04, num_leaves=23, min_child_samples=25,
            subsample=0.85, colsample_bytree=0.90, reg_lambda=2.0,
            random_state=SEED + fold, n_jobs=2, verbose=-1,
        )
        m_sub = lgb.LGBMClassifier(**lgb_params)
        m_sub.fit(Xtr[sub_tr], ytr[sub_tr])
        p_cal = m_sub.predict_proba(Xtr[sub_cal])[:, 1]
        platt = TemperatureCalibrator().fit(ytr[sub_cal], p_cal)
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, ytr[sub_cal])

        m_lgb = lgb.LGBMClassifier(**lgb_params)
        m_lgb.fit(Xtr, ytr)
        p_va = m_lgb.predict_proba(Xva)[:, 1]
        oof_lgb[va] = p_va
        oof_lgb_platt[va] = platt.transform(p_va)
        oof_lgb_iso[va] = iso.transform(p_va)

        # XGBoost
        xgb_params = dict(
            n_estimators=260, learning_rate=0.04, max_depth=4, min_child_weight=5,
            subsample=0.85, colsample_bytree=0.90, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED + fold, n_jobs=2,
        )
        mx_sub = xgb.XGBClassifier(**xgb_params)
        mx_sub.fit(Xtr[sub_tr], ytr[sub_tr])
        px_cal = mx_sub.predict_proba(Xtr[sub_cal])[:, 1]
        platt_x = TemperatureCalibrator().fit(ytr[sub_cal], px_cal)

        m_xgb = xgb.XGBClassifier(**xgb_params)
        m_xgb.fit(Xtr, ytr)
        px_va = m_xgb.predict_proba(Xva)[:, 1]
        oof_xgb[va] = px_va
        oof_xgb_platt[va] = platt_x.transform(px_va)

        # Compact PyTorch MLP
        set_all_seeds(SEED + fold)
        mlp = HazardMLP(in_dim=Xtr.shape[1], hidden=64)
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
        xt_t = torch.from_numpy(sc.transform(Xtr).astype(np.float32))
        yt_t = torch.from_numpy(ytr.astype(np.float32))
        bce = nn.BCEWithLogitsLoss()
        mlp.train()
        n_s = len(xt_t)
        bs = 256
        for _ in range(30):
            perm = torch.randperm(n_s)
            for i0 in range(0, n_s, bs):
                bi = perm[i0 : i0 + bs]
                opt.zero_grad()
                loss = bce(mlp(xt_t[bi]), yt_t[bi])
                loss.backward()
                opt.step()
        mlp.eval()
        with torch.no_grad():
            oof_mlp[va] = torch.sigmoid(mlp(torch.from_numpy(sc.transform(Xva).astype(np.float32)))).numpy()

    # Select threshold from OOF on selected model family (compare log_loss/brier!)
    candidates = {
        "logistic_baseline": oof_lr,
        "lightgbm_raw": oof_lgb,
        "lightgbm_platt": oof_lgb_platt,
        "lightgbm_isotonic": oof_lgb_iso,
        "xgboost_raw": oof_xgb,
        "xgboost_platt": oof_xgb_platt,
        "mlp_pytorch": oof_mlp,
    }
    best_name = min(
        list(candidates.keys()),
        key=lambda k: brier_score_loss(y, candidates[k]) + 0.5 * log_loss(y, np.clip(candidates[k], 1e-6, 1 - 1e-6)),
    )
    best_oof = candidates[best_name]
    thr = best_f1_threshold(y, best_oof)

    # Refit final selected model + calibration on all 120 scenarios (preserving full-CV metrics!)
    moist_med_full = float(np.nanmedian(X_raw[:, 1]))
    X_full = X_raw.copy()
    X_full[:, 1] = np.where(np.isfinite(X_full[:, 1]), X_full[:, 1], moist_med_full)

    # Per-group (120 scenarios) diagnostics
    grp_briers, grp_aucs = [], []
    for gid in np.unique(groups):
        m = groups == gid
        grp_briers.append(float(brier_score_loss(y[m], best_oof[m])))
        if y[m].sum() > 0 and y[m].sum() < m.sum():
            grp_aucs.append(float(roc_auc_score(y[m], best_oof[m])))

    # Inner calibration for final calibrator if calibrated model selected
    gss_f = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    s_tr, s_cal = next(gss_f.split(X_full, y, groups))
    if best_name == "logistic_baseline":
        sc_f = StandardScaler().fit(X_full)
        final_base = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(sc_f.transform(X_full), y)
        bundle = {
            "kind": "logistic_baseline",
            "scaler": sc_f,
            "base_model": final_base,
            "calibrator": None,
            "cal_kind": "none",
            "feature_names": feat_cols,
            "moisture_median": moist_med_full,
        }
        p_cal = None
    elif "xgboost" in best_name:
        params = dict(
            n_estimators=260, learning_rate=0.04, max_depth=4, min_child_weight=5,
            subsample=0.85, colsample_bytree=0.90, reg_lambda=2.0,
            eval_metric="logloss", random_state=SEED, n_jobs=2,
        )
        m_sub = xgb.XGBClassifier(**params).fit(X_full[s_tr], y[s_tr])
        final_base = xgb.XGBClassifier(**params).fit(X_full, y)
        p_cal = m_sub.predict_proba(X_full[s_cal])[:, 1]
    elif "lightgbm" in best_name:
        params = dict(
            n_estimators=260, learning_rate=0.04, num_leaves=23, min_child_samples=25,
            subsample=0.85, colsample_bytree=0.90, reg_lambda=2.0,
            random_state=SEED, n_jobs=2, verbose=-1,
        )
        m_sub = lgb.LGBMClassifier(**params).fit(X_full[s_tr], y[s_tr])
        final_base = lgb.LGBMClassifier(**params).fit(X_full, y)
        p_cal = m_sub.predict_proba(X_full[s_cal])[:, 1]
    else:
        # Fallback MLP save wrapped via LightGBM-compatible callable
        sc_f = StandardScaler().fit(X_full)
        set_all_seeds(SEED)
        final_base = HazardMLP(in_dim=X_full.shape[1], hidden=64)
        opt = torch.optim.AdamW(final_base.parameters(), lr=3e-3, weight_decay=1e-2)
        xt_t = torch.from_numpy(sc_f.transform(X_full).astype(np.float32))
        yt_t = torch.from_numpy(y.astype(np.float32))
        bce = nn.BCEWithLogitsLoss()
        final_base.train()
        for _ in range(30):
            perm = torch.randperm(len(xt_t))
            for i0 in range(0, len(xt_t), 256):
                bi = perm[i0 : i0 + 256]
                opt.zero_grad()
                bce(final_base(xt_t[bi]), yt_t[bi]).backward()
                opt.step()
        final_base.eval()
        p_cal = None
        cal_obj = None
        bundle = {"kind": "mlp_pytorch", "scaler": sc_f, "state_dict": final_base.state_dict(), "feature_names": feat_cols, "moisture_median": moist_med_full}

    if best_name not in ("mlp_pytorch", "logistic_baseline"):
        if "platt" in best_name:
            cal_obj = TemperatureCalibrator().fit(y[s_cal], p_cal)
            cal_kind = "platt"
        elif "isotonic" in best_name:
            cal_obj = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y[s_cal])
            cal_kind = "isotonic"
        else:
            cal_obj = None
            cal_kind = "none"
        bundle = {
            "kind": best_name,
            "base_model": final_base,
            "calibrator": cal_obj,
            "cal_kind": cal_kind,
            "feature_names": feat_cols,
            "moisture_median": moist_med_full,
        }

    out_dir = MODEL_DIR / "model1_transition_hazard"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "model_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        Xm = X.astype(np.float64).copy()
        Xm[:, 1] = np.where(np.isfinite(Xm[:, 1]), Xm[:, 1], moist_med_full)
        if bundle["kind"] == "mlp_pytorch":
            with torch.no_grad():
                return torch.sigmoid(final_base(torch.from_numpy(bundle["scaler"].transform(Xm).astype(np.float32)))).numpy().astype(np.float32)
        if bundle["kind"] == "logistic_baseline":
            return bundle["base_model"].predict_proba(bundle["scaler"].transform(Xm))[:, 1].astype(np.float32)
        pr = bundle["base_model"].predict_proba(Xm)[:, 1]
        if bundle["calibrator"] is not None:
            return np.asarray(bundle["calibrator"].transform(pr), dtype=np.float32)
        return pr.astype(np.float32)

    # Save OOF predictions for calibration plots
    np.savez_compressed(
        FEAT_DIR / "model1_oof.npz",
        y_true=y.astype(np.int8),
        groups=groups.astype(np.int32),
        oof_lr=oof_lr.astype(np.float32),
        oof_lgb=oof_lgb.astype(np.float32),
        oof_lgb_platt=oof_lgb_platt.astype(np.float32),
        oof_lgb_iso=oof_lgb_iso.astype(np.float32),
        oof_xgb=oof_xgb.astype(np.float32),
        oof_xgb_platt=oof_xgb_platt.astype(np.float32),
        oof_mlp=oof_mlp.astype(np.float32),
        oof_best=best_oof.astype(np.float32),
    )

    metrics = {
        "n_rows_clean": int(len(y)),
        "n_scenarios": int(len(np.unique(groups))),
        "positive_rate": round(float(y.mean()), 5),
        "cv_protocol": "5-fold GroupKFold by scenario_id (0..119; scenario_id excluded from features)",
        "selected_model": best_name,
        "selected_threshold_f1": round(thr, 4),
        "models_oof": {k: binary_metrics(y, v, thr) for k, v in candidates.items()},
        "per_scenario_group_stats_selected": {
            "n_groups_total": int(len(np.unique(groups))),
            "n_groups_with_both_classes": int(len(grp_aucs)),
            "roc_auc_mean": round(float(np.mean(grp_aucs)), 5),
            "roc_auc_std": round(float(np.std(grp_aucs)), 5),
            "roc_auc_min": round(float(np.min(grp_aucs)), 5),
            "roc_auc_max": round(float(np.max(grp_aucs)), 5),
            "brier_mean": round(float(np.mean(grp_briers)), 5),
            "brier_std": round(float(np.std(grp_briers)), 5),
            "brier_max": round(float(np.max(grp_briers)), 5),
        },
        "feature_names": feat_cols,
    }
    if hasattr(final_base, "feature_importances_"):
        metrics["feature_importances"] = {
            fn: round(float(imp), 5) for fn, imp in zip(feat_cols, final_base.feature_importances_, strict=True)
        }
    print(f"    Selected={best_name} | PR-AUC={metrics['models_oof'][best_name]['pr_auc']} ROC-AUC={metrics['models_oof'][best_name]['roc_auc']} Brier={metrics['models_oof'][best_name]['brier']} ECE={metrics['models_oof'][best_name]['ece_10']}")
    return predict_fn, metrics, bundle


# ----------------- STAGE 2: BUILD CAL01 AS-OF + SMC CACHE ----------------- #
def fit_thermal_obs_params_train_only(
    thermal_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    train_cutoffs: list[int],
) -> dict[str, float]:
    """Estimate sensor thermal likelihood means/std STRICTLY from CAL01 training cutoffs."""
    th_cal = thermal_df[(thermal_df["scenario_id"] == "CAL01") & (thermal_df["is_valid_value"]) & (thermal_df["event_step"].isin(train_cutoffs))]
    ct_sub = cal_df[cal_df["cutoff_step"].isin(train_cutoffs)]
    m = th_cal.merge(ct_sub, left_on=["scenario_id", "event_step", "cell_id"], right_on=["scenario_id", "cutoff_step", "cell_id"])
    unb = m[(m["affected_now"] == 0)]["thermal_valid"]
    brn = m[(m["burning_now"] == 1)]["thermal_valid"]
    old = m[(m["burning_now"] == 0) & (m["affected_now"] == 1)]["thermal_valid"]
    return {
        "mu_unb": round(float(unb.mean()), 4) if len(unb) else 0.20,
        "mu_burn": round(float(brn.mean()), 4) if len(brn) else 0.76,
        "mu_burned": round(float(old.mean()), 4) if len(old) else 0.28,
        "sigma": round(float(np.nanmean([unb.std(), brn.std(), old.std()])), 4) if len(brn) else 0.22,
        "fitted_on_cutoffs": train_cutoffs,
        "n_matched_obs": int(len(m)),
    }


def tune_smc_params_train_only(
    static: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    burn_oof: np.ndarray,
    hazard_fn: Any,
    obs_params: dict[str, float],
) -> dict[str, Any]:
    """Tune 2 scalar physics parameters (burnout_steps, hazard_scale) STRICTLY on CAL01 [18, 30, 42]."""
    print("[2a/4] Tuning SMC burnout_steps & hazard_scale strictly on CAL01 train cutoffs [18,30,42]...")
    train_cutoffs = [18, 30, 42]
    # Precompute base as-of checkpoints (wind_timeline, belief_history)
    base_cp = {}
    y_true = {}
    for c in train_cutoffs:
        base_cp[c] = build_asof_checkpoint_features("CAL01", c, terrain_df, thermal_df, wx_df, IGNITION_RC, burnable_prob_map=burn_oof)
        gt = cal_df[cal_df["cutoff_step"] == c].sort_values("cell_idx")
        y_true[c] = {
            "b": gt["burning_now"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
            "a": gt["affected_now"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
            "n3": gt["new_affected_3"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
            "n6": gt["new_affected_6"].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS),
        }

    best_score = 1e9
    best_cfg = {"burnout_steps": 7, "hazard_scale": 1.15, "obs_nudge_gain": 0.0}
    grid_results = []
    # Calibrate burnout duration, hazard scale, and conservative observation assimilation
    # (obs_nudge_gain=0.0 tests pure Bayesian particle likelihood reweighting without false-alarm ignition!)
    for bo in (5, 7, 9):
        for hs in (1.0, 1.25, 1.5, 1.8):
            for ng in (0.0,):
                losses = []
                for c in train_cutoffs:
                    cp = base_cp[c]
                    smc = run_hazard_smc_posterior(
                        static, cp.wind_timeline, cp.belief_history, cp.belief_weight,
                        hazard_fn, IGNITION_RC, burnout_steps=bo, n_particles=48,
                        hazard_scale=hs, wind_perturb_std_ms=1.0, obs_lik_temp=0.08,
                        seed=SEED + c, burnable_prob=burn_oof, use_obs_assimilation=True,
                        obs_nudge_gain=ng, obs_params=obs_params,
                    )
                    l = (
                        brier_score_loss(y_true[c]["b"].ravel(), smc["smc_p_burning"].ravel())
                        + brier_score_loss(y_true[c]["a"].ravel(), smc["smc_p_affected"].ravel())
                        + 0.75 * brier_score_loss(y_true[c]["n3"].ravel(), smc["smc_p_new_3"].ravel())
                        + 0.75 * brier_score_loss(y_true[c]["n6"].ravel(), smc["smc_p_new_6"].ravel())
                    )
                    losses.append(float(l))
                mean_l = float(np.mean(losses))
                grid_results.append({"burnout_steps": bo, "hazard_scale": hs, "obs_nudge_gain": ng, "train_composite_brier": round(mean_l, 5)})
                if mean_l < best_score:
                    best_score = mean_l
                    best_cfg = {"burnout_steps": bo, "hazard_scale": hs, "obs_nudge_gain": ng}
    best_cfg["obs_lik_temp"] = 0.08
    best_cfg["wind_perturb_std_ms"] = 1.2
    best_cfg["tuning_cutoffs"] = train_cutoffs
    best_cfg["grid_results"] = grid_results
    print(f"    Locked SMC cfg: burnout_steps={best_cfg['burnout_steps']}, hazard_scale={best_cfg['hazard_scale']}, obs_nudge_gain={best_cfg['obs_nudge_gain']} (train composite brier={best_score:.5f})")
    return best_cfg


def build_cal01_dataset(
    static: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    wx_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    burn_oof: np.ndarray,
    hazard_fn: Any,
    smc_cfg: dict[str, Any],
    obs_params: dict[str, float],
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    print("[2b/4] Building CAL01 as-of feature tensors + SMC posteriors + M2 Rothermel reference...")
    X_list, audits = [], []
    y_dict = {k: [] for k in ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable")}
    ref_dict = {k: [] for k in ("pure_phys_b", "pure_phys_a", "pure_phys_n3", "pure_phys_n6", "smc_b", "smc_a", "smc_n3", "smc_n6", "m2_n3", "m2_n6")}
    feat_names: list[str] = []

    prev_c = None
    for c in CUTOFFS:
        cp_base = build_asof_checkpoint_features(
            "CAL01", c, terrain_df, thermal_df, wx_df, IGNITION_RC,
            prev_cutoff=prev_c, burnable_prob_map=burn_oof,
        )
        # Pure physics ablation (zero thermal assimilation!)
        pure = run_hazard_smc_posterior(
            static, cp_base.wind_timeline, cp_base.belief_history, cp_base.belief_weight,
            hazard_fn, IGNITION_RC, burnout_steps=smc_cfg["burnout_steps"], n_particles=64,
            hazard_scale=smc_cfg["hazard_scale"], wind_perturb_std_ms=smc_cfg["wind_perturb_std_ms"],
            seed=SEED + 100 + c, burnable_prob=burn_oof, use_obs_assimilation=False,
        )
        # Data-assimilated SMC posterior (delayed thermal assimilated at true event_step!)
        smc = run_hazard_smc_posterior(
            static, cp_base.wind_timeline, cp_base.belief_history, cp_base.belief_weight,
            hazard_fn, IGNITION_RC, burnout_steps=smc_cfg["burnout_steps"], n_particles=96,
            hazard_scale=smc_cfg["hazard_scale"], wind_perturb_std_ms=smc_cfg["wind_perturb_std_ms"],
            obs_lik_temp=smc_cfg["obs_lik_temp"], seed=SEED + c, burnable_prob=burn_oof,
            use_obs_assimilation=True, obs_nudge_gain=smc_cfg["obs_nudge_gain"], obs_params=obs_params,
        )
        # Existing KAIROS m2-physics Rothermel-inspired reference adapter
        last_u, last_v = float(cp_base.wind_timeline[-1, 0]), float(cp_base.wind_timeline[-1, 1])
        m2 = rothermel_m2_reference_spread(static, last_u, last_v, smc["smc_p_burning"], smc["smc_p_affected"])

        # Combine SMC + M2 prior channels into the as-of tensor (strictly NO truth leakage!)
        prior_maps = dict(smc)
        prior_maps["m2_rothermel_p3"] = m2["m2_rothermel_p3"]
        prior_maps["m2_rothermel_p6"] = m2["m2_rothermel_p6"]
        prior_maps["m2_rothermel_ros"] = m2["m2_rothermel_ros_m_min"]
        cp_full = build_asof_checkpoint_features(
            "CAL01", c, terrain_df, thermal_df, wx_df, IGNITION_RC,
            prev_cutoff=prev_c, burnable_prob_map=burn_oof, hazard_prior_maps=prior_maps,
        )
        feat_names = cp_full.feature_names
        X_list.append(cp_full.features)
        audits.append(cp_full.audit)

        gt = cal_df[cal_df["cutoff_step"] == c].sort_values("cell_idx")
        for k in y_dict:
            y_dict[k].append(gt[k].to_numpy(dtype=np.float32).reshape(GRID_ROWS, GRID_COLS))
        ref_dict["pure_phys_b"].append(pure["smc_p_burning"])
        ref_dict["pure_phys_a"].append(pure["smc_p_affected"])
        ref_dict["pure_phys_n3"].append(pure["smc_p_new_3"])
        ref_dict["pure_phys_n6"].append(pure["smc_p_new_6"])
        ref_dict["smc_b"].append(smc["smc_p_burning"])
        ref_dict["smc_a"].append(smc["smc_p_affected"])
        ref_dict["smc_n3"].append(smc["smc_p_new_3"])
        ref_dict["smc_n6"].append(smc["smc_p_new_6"])
        ref_dict["m2_n3"].append(m2["m2_rothermel_p3"])
        ref_dict["m2_n6"].append(m2["m2_rothermel_p6"])
        prev_c = c

    X = np.stack(X_list, axis=0)  # (5, C, 64, 64)
    ys = {k: np.stack(v, axis=0) for k, v in y_dict.items()}
    refs = {k: np.stack(v, axis=0) for k, v in ref_dict.items()}
    np.savez_compressed(
        FEAT_DIR / "cal01_features.npz",
        X=X,
        cutoffs=np.array(CUTOFFS, dtype=np.int32),
        **{f"y_{k}": v for k, v in ys.items()},
        **{f"ref_{k}": v for k, v in refs.items()},
    )
    (FEAT_DIR / "cal01_feature_names.json").write_text(json.dumps(feat_names, indent=2), encoding="utf-8")
    (FEAT_DIR / "cal01_asof_audits.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(f"    CAL01 feature tensor shape={X.shape}, channels={len(feat_names)}")
    return feat_names, X, ys, refs, audits


def _fit_lgb_pair(
    Xtr: np.ndarray, yAtr: np.ndarray, yBtr: np.ndarray,
    Xev: np.ndarray, seed: int, n_est: int = 180, num_leaves: int = 23,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMClassifier, np.ndarray, np.ndarray]:
    params = dict(
        n_estimators=n_est, learning_rate=0.04, num_leaves=num_leaves,
        min_child_samples=35, subsample=0.80, colsample_bytree=0.75,
        reg_lambda=5.0, reg_alpha=1.0, random_state=seed, n_jobs=2, verbose=-1,
    )
    mA = lgb.LGBMClassifier(**params).fit(Xtr, yAtr)
    mB = lgb.LGBMClassifier(**params).fit(Xtr, yBtr)
    return mA, mB, mA.predict_proba(Xev)[:, 1].astype(np.float32), mB.predict_proba(Xev)[:, 1].astype(np.float32)


def _blend_weight_search(yt: np.ndarray, p_smc: np.ndarray, p_lgb: np.ndarray, p_cnn: np.ndarray) -> tuple[float, float, float]:
    """Simple simplex grid search minimizing Brier + 0.35*log_loss on validation set ONLY."""
    best_l = 1e9
    best_w = (0.34, 0.33, 0.33)
    for w1 in np.linspace(0.0, 1.0, 11):
        for w2 in np.linspace(0.0, 1.0 - w1, int(round((1.0 - w1) * 10)) + 1):
            w3 = max(0.0, 1.0 - w1 - w2)
            p = np.clip(w1 * p_smc + w2 * p_lgb + w3 * p_cnn, 1e-6, 1.0 - 1e-6)
            l = float(brier_score_loss(yt, p)) + 0.25 * float(log_loss(yt, p, labels=[0, 1]))
            if l < best_l:
                best_l = l
                best_w = (round(float(w1), 2), round(float(w2), 2), round(float(w3), 2))
    return best_w


def train_models_2_and_3(
    feat_names: list[str],
    X: np.ndarray,
    ys: dict[str, np.ndarray],
    refs: dict[str, np.ndarray],
    burn_oof: np.ndarray,
) -> dict[str, Any]:
    print("[3/4] Training & evaluating Model 2 (State Estimator) and Model 3 (30/60m Spread Forecaster)...")
    C = X.shape[1]
    # Remove cutoff_step_norm from tabular models to reduce trivial time memorization on single scenario!
    tab_keep = [i for i, n in enumerate(feat_names) if n not in ("cutoff_step_norm",)]
    tab_names = [feat_names[i] for i in tab_keep]

    # Helpers to flatten/unflatten spatial slices
    def _flat(Xt: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
        Xs = Xt[:, tab_keep, :, :].transpose(0, 2, 3, 1)  # (T, H, W, C_tab)
        return Xs[m] if m is not None else Xs.reshape(-1, len(tab_keep))

    # Feature subsets:
    # Model 2 (current state) should NOT see forward 30/60m forecast features
    m2_drop = {"smc_p_new_3", "smc_p_new_6", "smc_p_burn_3", "smc_p_burn_6", "m2_rothermel_p3", "m2_rothermel_p6", "cutoff_step_norm"}
    m2_idx = [i for i, n in enumerate(feat_names) if n not in m2_drop]
    m2_names = [feat_names[i] for i in m2_idx]

    # ---- PROTOCOL A: LOCKED TEMPORAL SPLIT [18,30,42] -> VAL 54 -> LOCKED TEST 66 ---- #
    tr_i = [0, 1, 2]
    va_i = [3]
    te_i = [4]

    # Model 2: burning_now, affected_now
    Xtr2 = X[tr_i][:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx))
    Xva2 = X[va_i][:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx))
    Xte2 = X[te_i][:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx))
    ytr_b, ytr_a = ys["burning_now"][tr_i].ravel(), ys["affected_now"][tr_i].ravel()
    yva_b, yva_a = ys["burning_now"][va_i].ravel(), ys["affected_now"][va_i].ravel()
    yte_b, yte_a = ys["burning_now"][te_i].ravel(), ys["affected_now"][te_i].ravel()

    _, _, m2_lgb_va_b, m2_lgb_va_a = _fit_lgb_pair(Xtr2, ytr_b, ytr_a, Xva2, SEED)
    _, _, m2_lgb_te_b, m2_lgb_te_a = _fit_lgb_pair(Xtr2, ytr_b, ytr_a, Xte2, SEED)

    # Compact CNN for Model 2 (strictly masked to train cutoffs [18,30,42])
    mask_tr_temp = np.ones((3, GRID_ROWS, GRID_COLS), dtype=bool)
    _, _, m2_cnn_va_b, m2_cnn_va_a = train_grid_cnn(
        X[tr_i][:, m2_idx], ys["burning_now"][tr_i], ys["affected_now"][tr_i], mask_tr_temp,
        X[va_i][:, m2_idx], epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED,
    )
    _, _, m2_cnn_te_b, m2_cnn_te_a = train_grid_cnn(
        X[tr_i][:, m2_idx], ys["burning_now"][tr_i], ys["affected_now"][tr_i], mask_tr_temp,
        X[te_i][:, m2_idx], epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED,
    )
    m2_cnn_va_b, m2_cnn_va_a = m2_cnn_va_b.ravel(), m2_cnn_va_a.ravel()
    m2_cnn_te_b, m2_cnn_te_a = m2_cnn_te_b.ravel(), m2_cnn_te_a.ravel()

    # Hybrid blend weights selected STRICTLY on validation cutoff 54!
    w2_b = _blend_weight_search(yva_b, refs["smc_b"][va_i].ravel(), m2_lgb_va_b, m2_cnn_va_b)
    w2_a = _blend_weight_search(yva_a, refs["smc_a"][va_i].ravel(), m2_lgb_va_a, m2_cnn_va_a)
    m2_hyb_va_b = w2_b[0] * refs["smc_b"][va_i].ravel() + w2_b[1] * m2_lgb_va_b + w2_b[2] * m2_cnn_va_b
    m2_hyb_te_b = w2_b[0] * refs["smc_b"][te_i].ravel() + w2_b[1] * m2_lgb_te_b + w2_b[2] * m2_cnn_te_b
    m2_hyb_va_a = w2_a[0] * refs["smc_a"][va_i].ravel() + w2_a[1] * m2_lgb_va_a + w2_a[2] * m2_cnn_va_a
    m2_hyb_te_a = w2_a[0] * refs["smc_a"][te_i].ravel() + w2_a[1] * m2_lgb_te_a + w2_a[2] * m2_cnn_te_a

    # Model 3: new_affected_3 (30m), new_affected_6 (60m)
    m3_idx = [i for i, n in enumerate(feat_names) if n not in ("cutoff_step_norm",)]
    m3_names = [feat_names[i] for i in m3_idx]
    Xtr3 = X[tr_i][:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx))
    Xva3 = X[va_i][:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx))
    Xte3 = X[te_i][:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx))
    ytr_n3, ytr_n6 = ys["new_affected_3"][tr_i].ravel(), ys["new_affected_6"][tr_i].ravel()
    yva_n3, yva_n6 = ys["new_affected_3"][va_i].ravel(), ys["new_affected_6"][va_i].ravel()
    yte_n3, yte_n6 = ys["new_affected_3"][te_i].ravel(), ys["new_affected_6"][te_i].ravel()

    _, _, m3_lgb_va_3, m3_lgb_va_6 = _fit_lgb_pair(Xtr3, ytr_n3, ytr_n6, Xva3, SEED + 10)
    _, _, m3_lgb_te_3, m3_lgb_te_6 = _fit_lgb_pair(Xtr3, ytr_n3, ytr_n6, Xte3, SEED + 10)

    _, _, m3_cnn_va_3, m3_cnn_va_6 = train_grid_cnn(
        X[tr_i][:, m3_idx], ys["new_affected_3"][tr_i], ys["new_affected_6"][tr_i], mask_tr_temp,
        X[va_i][:, m3_idx], epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED + 10,
    )
    _, _, m3_cnn_te_3, m3_cnn_te_6 = train_grid_cnn(
        X[tr_i][:, m3_idx], ys["new_affected_3"][tr_i], ys["new_affected_6"][tr_i], mask_tr_temp,
        X[te_i][:, m3_idx], epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED + 10,
    )
    m3_cnn_va_3, m3_cnn_va_6 = m3_cnn_va_3.ravel(), m3_cnn_va_6.ravel()
    m3_cnn_te_3, m3_cnn_te_6 = m3_cnn_te_3.ravel(), m3_cnn_te_6.ravel()

    w3_3 = _blend_weight_search(yva_n3, refs["smc_n3"][va_i].ravel(), m3_lgb_va_3, m3_cnn_va_3)
    w3_6 = _blend_weight_search(yva_n6, refs["smc_n6"][va_i].ravel(), m3_lgb_va_6, m3_cnn_va_6)
    m3_hyb_va_3 = w3_3[0] * refs["smc_n3"][va_i].ravel() + w3_3[1] * m3_lgb_va_3 + w3_3[2] * m3_cnn_va_3
    m3_hyb_te_3 = w3_3[0] * refs["smc_n3"][te_i].ravel() + w3_3[1] * m3_lgb_te_3 + w3_3[2] * m3_cnn_te_3
    m3_hyb_va_6 = w3_6[0] * refs["smc_n6"][va_i].ravel() + w3_6[1] * m3_lgb_va_6 + w3_6[2] * m3_cnn_va_6
    m3_hyb_te_6 = w3_6[0] * refs["smc_n6"][te_i].ravel() + w3_6[1] * m3_lgb_te_6 + w3_6[2] * m3_cnn_te_6

    # Logical consistency enforcement on locked test cutoff 66 (AND keep raw unclipped!)
    cons_te = enforce_logical_consistency(
        m2_hyb_te_b.reshape(GRID_ROWS, GRID_COLS),
        m2_hyb_te_a.reshape(GRID_ROWS, GRID_COLS),
        m3_hyb_te_3.reshape(GRID_ROWS, GRID_COLS),
        m3_hyb_te_6.reshape(GRID_ROWS, GRID_COLS),
        burn_oof,
    )

    temporal_results = {
        "split": {"train_cutoffs": [18, 30, 42], "val_cutoff": 54, "locked_test_cutoff": 66},
        "blend_weights_val54": {
            "burning_now_smc_lgb_cnn": list(w2_b),
            "affected_now_smc_lgb_cnn": list(w2_a),
            "new_30m_smc_lgb_cnn": list(w3_3),
            "new_60m_smc_lgb_cnn": list(w3_6),
        },
        "val_54": {
            "burning_now": {
                "pure_physics": binary_metrics(yva_b, refs["pure_phys_b"][va_i].ravel(), 0.35),
                "smc_posterior": binary_metrics(yva_b, refs["smc_b"][va_i].ravel(), 0.35),
                "lightgbm": binary_metrics(yva_b, m2_lgb_va_b, 0.35),
                "cnn_multihead": binary_metrics(yva_b, m2_cnn_va_b, 0.35),
                "hybrid": binary_metrics(yva_b, m2_hyb_va_b, 0.35),
            },
            "affected_now": {
                "pure_physics": binary_metrics(yva_a, refs["pure_phys_a"][va_i].ravel(), 0.50),
                "smc_posterior": binary_metrics(yva_a, refs["smc_a"][va_i].ravel(), 0.50),
                "lightgbm": binary_metrics(yva_a, m2_lgb_va_a, 0.50),
                "cnn_multihead": binary_metrics(yva_a, m2_cnn_va_a, 0.50),
                "hybrid": binary_metrics(yva_a, m2_hyb_va_a, 0.50),
            },
            "new_affected_3": {
                "m2_rothermel_ref": binary_metrics(yva_n3, refs["m2_n3"][va_i].ravel(), 0.30),
                "pure_physics": binary_metrics(yva_n3, refs["pure_phys_n3"][va_i].ravel(), 0.30),
                "smc_forward": binary_metrics(yva_n3, refs["smc_n3"][va_i].ravel(), 0.30),
                "lightgbm": binary_metrics(yva_n3, m3_lgb_va_3, 0.30),
                "cnn_multihead": binary_metrics(yva_n3, m3_cnn_va_3, 0.30),
                "hybrid": binary_metrics(yva_n3, m3_hyb_va_3, 0.30),
            },
            "new_affected_6": {
                "m2_rothermel_ref": binary_metrics(yva_n6, refs["m2_n6"][va_i].ravel(), 0.35),
                "pure_physics": binary_metrics(yva_n6, refs["pure_phys_n6"][va_i].ravel(), 0.35),
                "smc_forward": binary_metrics(yva_n6, refs["smc_n6"][va_i].ravel(), 0.35),
                "lightgbm": binary_metrics(yva_n6, m3_lgb_va_6, 0.35),
                "cnn_multihead": binary_metrics(yva_n6, m3_cnn_va_6, 0.35),
                "hybrid": binary_metrics(yva_n6, m3_hyb_va_6, 0.35),
            },
        },
        "locked_test_66": {
            "burning_now": {
                "pure_physics": binary_metrics(yte_b, refs["pure_phys_b"][te_i].ravel(), 0.35),
                "smc_posterior": binary_metrics(yte_b, refs["smc_b"][te_i].ravel(), 0.35),
                "lightgbm": binary_metrics(yte_b, m2_lgb_te_b, 0.35),
                "cnn_multihead": binary_metrics(yte_b, m2_cnn_te_b, 0.35),
                "hybrid_raw": binary_metrics(yte_b, m2_hyb_te_b, 0.35),
                "hybrid_consistent": binary_metrics(yte_b, cons_te["burning_now"].ravel(), 0.35),
            },
            "affected_now": {
                "pure_physics": binary_metrics(yte_a, refs["pure_phys_a"][te_i].ravel(), 0.50),
                "smc_posterior": binary_metrics(yte_a, refs["smc_a"][te_i].ravel(), 0.50),
                "lightgbm": binary_metrics(yte_a, m2_lgb_te_a, 0.50),
                "cnn_multihead": binary_metrics(yte_a, m2_cnn_te_a, 0.50),
                "hybrid_raw": binary_metrics(yte_a, m2_hyb_te_a, 0.50),
                "hybrid_consistent": binary_metrics(yte_a, cons_te["affected_now"].ravel(), 0.50),
            },
            "new_affected_3": {
                "m2_rothermel_ref": binary_metrics(yte_n3, refs["m2_n3"][te_i].ravel(), 0.30),
                "pure_physics": binary_metrics(yte_n3, refs["pure_phys_n3"][te_i].ravel(), 0.30),
                "smc_forward": binary_metrics(yte_n3, refs["smc_n3"][te_i].ravel(), 0.30),
                "lightgbm": binary_metrics(yte_n3, m3_lgb_te_3, 0.30),
                "cnn_multihead": binary_metrics(yte_n3, m3_cnn_te_3, 0.30),
                "hybrid_raw": binary_metrics(yte_n3, m3_hyb_te_3, 0.30),
                "hybrid_consistent": binary_metrics(yte_n3, cons_te["new_affected_3"].ravel(), 0.30),
            },
            "new_affected_6": {
                "m2_rothermel_ref": binary_metrics(yte_n6, refs["m2_n6"][te_i].ravel(), 0.35),
                "pure_physics": binary_metrics(yte_n6, refs["pure_phys_n6"][te_i].ravel(), 0.35),
                "smc_forward": binary_metrics(yte_n6, refs["smc_n6"][te_i].ravel(), 0.35),
                "lightgbm": binary_metrics(yte_n6, m3_lgb_te_6, 0.35),
                "cnn_multihead": binary_metrics(yte_n6, m3_cnn_te_6, 0.35),
                "hybrid_raw": binary_metrics(yte_n6, m3_hyb_te_6, 0.35),
                "hybrid_consistent": binary_metrics(yte_n6, cons_te["new_affected_6"].ravel(), 0.35),
            },
        },
    }

    # Save locked test 66 predictions for spatial error plots!
    np.savez_compressed(
        FEAT_DIR / "cal01_locked_test66_preds.npz",
        y_b=yte_b.reshape(GRID_ROWS, GRID_COLS),
        y_a=yte_a.reshape(GRID_ROWS, GRID_COLS),
        y_n3=yte_n3.reshape(GRID_ROWS, GRID_COLS),
        y_n6=yte_n6.reshape(GRID_ROWS, GRID_COLS),
        smc_b=refs["smc_b"][te_i][0],
        smc_a=refs["smc_a"][te_i][0],
        smc_n3=refs["smc_n3"][te_i][0],
        smc_n6=refs["smc_n6"][te_i][0],
        lgb_b=m2_lgb_te_b.reshape(GRID_ROWS, GRID_COLS),
        lgb_a=m2_lgb_te_a.reshape(GRID_ROWS, GRID_COLS),
        lgb_n3=m3_lgb_te_3.reshape(GRID_ROWS, GRID_COLS),
        lgb_n6=m3_lgb_te_6.reshape(GRID_ROWS, GRID_COLS),
        cnn_b=m2_cnn_te_b.reshape(GRID_ROWS, GRID_COLS),
        cnn_a=m2_cnn_te_a.reshape(GRID_ROWS, GRID_COLS),
        cnn_n3=m3_cnn_te_3.reshape(GRID_ROWS, GRID_COLS),
        cnn_n6=m3_cnn_te_6.reshape(GRID_ROWS, GRID_COLS),
        hyb_b=cons_te["burning_now"],
        hyb_a=cons_te["affected_now"],
        hyb_n3=cons_te["new_affected_3"],
        hyb_n6=cons_te["new_affected_6"],
        pure_b=refs["pure_phys_b"][te_i][0],
        pure_a=refs["pure_phys_a"][te_i][0],
    )

    # ---- ROLLING-ORIGIN TEMPORAL CV (LightGBM + SMC) ---- #
    rolling = {}
    for target_pos in (1, 2, 3, 4):
        rt = list(range(target_pos))
        re = [target_pos]
        c_eval = CUTOFFS[target_pos]
        _, _, pb, pa = _fit_lgb_pair(
            X[rt][:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx)),
            ys["burning_now"][rt].ravel(), ys["affected_now"][rt].ravel(),
            X[re][:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx)),
            SEED + target_pos, n_est=140, num_leaves=15,
        )
        _, _, p3, p6 = _fit_lgb_pair(
            X[rt][:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx)),
            ys["new_affected_3"][rt].ravel(), ys["new_affected_6"][rt].ravel(),
            X[re][:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx)),
            SEED + 20 + target_pos, n_est=140, num_leaves=15,
        )
        rolling[f"train_{'-'.join(str(CUTOFFS[i]) for i in rt)}_eval_{c_eval}"] = {
            "burning_now_lgb": binary_metrics(ys["burning_now"][re].ravel(), pb, 0.35),
            "burning_now_smc": binary_metrics(ys["burning_now"][re].ravel(), refs["smc_b"][re].ravel(), 0.35),
            "affected_now_lgb": binary_metrics(ys["affected_now"][re].ravel(), pa, 0.50),
            "affected_now_smc": binary_metrics(ys["affected_now"][re].ravel(), refs["smc_a"][re].ravel(), 0.50),
            "new_30m_lgb": binary_metrics(ys["new_affected_3"][re].ravel(), p3, 0.30),
            "new_30m_smc": binary_metrics(ys["new_affected_3"][re].ravel(), refs["smc_n3"][re].ravel(), 0.30),
            "new_60m_lgb": binary_metrics(ys["new_affected_6"][re].ravel(), p6, 0.35),
            "new_60m_smc": binary_metrics(ys["new_affected_6"][re].ravel(), refs["smc_n6"][re].ravel(), 0.35),
        }

    # ---- PROTOCOL B: CONTIGUOUS SPATIAL-BLOCK 4-FOLD CV (all 5 timestamps grouped!) ---- #
    print("    Running 4-fold contiguous spatial-block CV (all timestamps per block grouped)...")
    block_ids = make_spatial_block_ids(4)  # 0..15
    fold_of_block = np.array([i % 4 for i in range(16)], dtype=np.int32)
    cell_fold = fold_of_block[block_ids]  # (64,64)
    interior_mask = make_border_interior_mask(block_ids, pad=2)  # excludes 2-cell boundary strip

    sp_oof = {
        k: np.zeros((5, GRID_ROWS, GRID_COLS), dtype=np.float32)
        for k in ("lgb_b", "lgb_a", "cnn_b", "cnn_a", "lgb_n3", "lgb_n6", "cnn_n3", "cnn_n6")
    }
    for f in range(4):
        tr_m2d = cell_fold != f
        va_m2d = cell_fold == f
        tr_m3d = np.broadcast_to(tr_m2d[None], (5, GRID_ROWS, GRID_COLS))
        va_m3d = np.broadcast_to(va_m2d[None], (5, GRID_ROWS, GRID_COLS))

        Xtr2_s = X[:, m2_idx].transpose(0, 2, 3, 1)[tr_m3d]
        Xva2_s = X[:, m2_idx].transpose(0, 2, 3, 1)[va_m3d]
        _, _, pb, pa = _fit_lgb_pair(Xtr2_s, ys["burning_now"][tr_m3d], ys["affected_now"][tr_m3d], Xva2_s, SEED + 100 + f, n_est=140, num_leaves=19)
        sp_oof["lgb_b"][va_m3d] = pb
        sp_oof["lgb_a"][va_m3d] = pa

        _, _, cb, ca = train_grid_cnn(
            X[:, m2_idx], ys["burning_now"], ys["affected_now"], tr_m3d, X[:, m2_idx],
            epochs=90, lr=2.5e-3, weight_decay=2e-2, seed=SEED + 100 + f,
        )
        sp_oof["cnn_b"][va_m3d] = cb[va_m3d]
        sp_oof["cnn_a"][va_m3d] = ca[va_m3d]

        Xtr3_s = X[:, m3_idx].transpose(0, 2, 3, 1)[tr_m3d]
        Xva3_s = X[:, m3_idx].transpose(0, 2, 3, 1)[va_m3d]
        _, _, p3, p6 = _fit_lgb_pair(Xtr3_s, ys["new_affected_3"][tr_m3d], ys["new_affected_6"][tr_m3d], Xva3_s, SEED + 200 + f, n_est=140, num_leaves=19)
        sp_oof["lgb_n3"][va_m3d] = p3
        sp_oof["lgb_n6"][va_m3d] = p6

        _, _, c3, c6 = train_grid_cnn(
            X[:, m3_idx], ys["new_affected_3"], ys["new_affected_6"], tr_m3d, X[:, m3_idx],
            epochs=90, lr=2.5e-3, weight_decay=2e-2, seed=SEED + 200 + f,
        )
        sp_oof["cnn_n3"][va_m3d] = c3[va_m3d]
        sp_oof["cnn_n6"][va_m3d] = c6[va_m3d]

    int_3d = np.broadcast_to(interior_mask[None], (5, GRID_ROWS, GRID_COLS))
    # Fit spatial-block blend weights strictly on each fold's 3 training blocks (never val_54!)
    hyb_sp_b = np.zeros((5, GRID_ROWS, GRID_COLS), dtype=np.float32)
    hyb_sp_a = np.zeros((5, GRID_ROWS, GRID_COLS), dtype=np.float32)
    hyb_sp_3 = np.zeros((5, GRID_ROWS, GRID_COLS), dtype=np.float32)
    hyb_sp_6 = np.zeros((5, GRID_ROWS, GRID_COLS), dtype=np.float32)
    sp_fold_weights = []
    for f in range(4):
        tr_m3d = np.broadcast_to((cell_fold != f)[None], (5, GRID_ROWS, GRID_COLS))
        va_m3d = np.broadcast_to((cell_fold == f)[None], (5, GRID_ROWS, GRID_COLS))
        wfb = _blend_weight_search(ys["burning_now"][tr_m3d], refs["smc_b"][tr_m3d], sp_oof["lgb_b"][tr_m3d], sp_oof["cnn_b"][tr_m3d])
        wfa = _blend_weight_search(ys["affected_now"][tr_m3d], refs["smc_a"][tr_m3d], sp_oof["lgb_a"][tr_m3d], sp_oof["cnn_a"][tr_m3d])
        wf3 = _blend_weight_search(ys["new_affected_3"][tr_m3d], refs["smc_n3"][tr_m3d], sp_oof["lgb_n3"][tr_m3d], sp_oof["cnn_n3"][tr_m3d])
        wf6 = _blend_weight_search(ys["new_affected_6"][tr_m3d], refs["smc_n6"][tr_m3d], sp_oof["lgb_n6"][tr_m3d], sp_oof["cnn_n6"][tr_m3d])
        hyb_sp_b[va_m3d] = wfb[0] * refs["smc_b"][va_m3d] + wfb[1] * sp_oof["lgb_b"][va_m3d] + wfb[2] * sp_oof["cnn_b"][va_m3d]
        hyb_sp_a[va_m3d] = wfa[0] * refs["smc_a"][va_m3d] + wfa[1] * sp_oof["lgb_a"][va_m3d] + wfa[2] * sp_oof["cnn_a"][va_m3d]
        hyb_sp_3[va_m3d] = wf3[0] * refs["smc_n3"][va_m3d] + wf3[1] * sp_oof["lgb_n3"][va_m3d] + wf3[2] * sp_oof["cnn_n3"][va_m3d]
        hyb_sp_6[va_m3d] = wf6[0] * refs["smc_n6"][va_m3d] + wf6[1] * sp_oof["lgb_n6"][va_m3d] + wf6[2] * sp_oof["cnn_n6"][va_m3d]
        sp_fold_weights.append({"fold": f, "b": list(wfb), "a": list(wfa), "n3": list(wf3), "n6": list(wf6)})

    spatial_results = {
        "cv_protocol": "4-fold contiguous spatial-block CV (16 blocks of 16x16 cells; all 5 timestamps of a block in the same fold; blend weights fit strictly per training fold)",
        "fold_blend_weights": sp_fold_weights,
        "interior_mask_fraction": round(float(interior_mask.mean()), 4),
        "all_cells": {
            "burning_now": {
                "pure_physics": binary_metrics(ys["burning_now"].ravel(), refs["pure_phys_b"].ravel(), 0.35),
                "smc_posterior": binary_metrics(ys["burning_now"].ravel(), refs["smc_b"].ravel(), 0.35),
                "lightgbm": binary_metrics(ys["burning_now"].ravel(), sp_oof["lgb_b"].ravel(), 0.35),
                "cnn_multihead": binary_metrics(ys["burning_now"].ravel(), sp_oof["cnn_b"].ravel(), 0.35),
                "hybrid": binary_metrics(ys["burning_now"].ravel(), hyb_sp_b.ravel(), 0.35),
            },
            "affected_now": {
                "pure_physics": binary_metrics(ys["affected_now"].ravel(), refs["pure_phys_a"].ravel(), 0.50),
                "smc_posterior": binary_metrics(ys["affected_now"].ravel(), refs["smc_a"].ravel(), 0.50),
                "lightgbm": binary_metrics(ys["affected_now"].ravel(), sp_oof["lgb_a"].ravel(), 0.50),
                "cnn_multihead": binary_metrics(ys["affected_now"].ravel(), sp_oof["cnn_a"].ravel(), 0.50),
                "hybrid": binary_metrics(ys["affected_now"].ravel(), hyb_sp_a.ravel(), 0.50),
            },
            "new_affected_3": {
                "m2_rothermel_ref": binary_metrics(ys["new_affected_3"].ravel(), refs["m2_n3"].ravel(), 0.30),
                "smc_forward": binary_metrics(ys["new_affected_3"].ravel(), refs["smc_n3"].ravel(), 0.30),
                "lightgbm": binary_metrics(ys["new_affected_3"].ravel(), sp_oof["lgb_n3"].ravel(), 0.30),
                "cnn_multihead": binary_metrics(ys["new_affected_3"].ravel(), sp_oof["cnn_n3"].ravel(), 0.30),
                "hybrid": binary_metrics(ys["new_affected_3"].ravel(), hyb_sp_3.ravel(), 0.30),
            },
            "new_affected_6": {
                "m2_rothermel_ref": binary_metrics(ys["new_affected_6"].ravel(), refs["m2_n6"].ravel(), 0.35),
                "smc_forward": binary_metrics(ys["new_affected_6"].ravel(), refs["smc_n6"].ravel(), 0.35),
                "lightgbm": binary_metrics(ys["new_affected_6"].ravel(), sp_oof["lgb_n6"].ravel(), 0.35),
                "cnn_multihead": binary_metrics(ys["new_affected_6"].ravel(), sp_oof["cnn_n6"].ravel(), 0.35),
                "hybrid": binary_metrics(ys["new_affected_6"].ravel(), hyb_sp_6.ravel(), 0.35),
            },
        },
        "interior_no_border_pad2": {
            "burning_now_lgb": binary_metrics(ys["burning_now"][int_3d], sp_oof["lgb_b"][int_3d], 0.35),
            "burning_now_cnn": binary_metrics(ys["burning_now"][int_3d], sp_oof["cnn_b"][int_3d], 0.35),
            "affected_now_lgb": binary_metrics(ys["affected_now"][int_3d], sp_oof["lgb_a"][int_3d], 0.50),
            "affected_now_cnn": binary_metrics(ys["affected_now"][int_3d], sp_oof["cnn_a"][int_3d], 0.50),
            "new_30m_lgb": binary_metrics(ys["new_affected_3"][int_3d], sp_oof["lgb_n3"][int_3d], 0.30),
            "new_30m_cnn": binary_metrics(ys["new_affected_3"][int_3d], sp_oof["cnn_n3"][int_3d], 0.30),
            "new_60m_lgb": binary_metrics(ys["new_affected_6"][int_3d], sp_oof["lgb_n6"][int_3d], 0.35),
            "new_60m_cnn": binary_metrics(ys["new_affected_6"][int_3d], sp_oof["cnn_n6"][int_3d], 0.35),
        },
    }

    # ---- FINAL REFIT ON FULL CAL01 (5 checkpoints) AFTER LOCKING CONFIGS ---- #
    print("    Refitting locked Model 2 & Model 3 artifacts on full CAL01 [18,30,42,54,66]...")
    Xfull2 = X[:, m2_idx].transpose(0, 2, 3, 1).reshape(-1, len(m2_idx))
    Xfull3 = X[:, m3_idx].transpose(0, 2, 3, 1).reshape(-1, len(m3_idx))
    m2_lgb_b, m2_lgb_a, _, _ = _fit_lgb_pair(Xfull2, ys["burning_now"].ravel(), ys["affected_now"].ravel(), Xfull2[:10], SEED)
    m3_lgb_3, m3_lgb_6, _, _ = _fit_lgb_pair(Xfull3, ys["new_affected_3"].ravel(), ys["new_affected_6"].ravel(), Xfull3[:10], SEED + 10)

    mask_all = np.ones((5, GRID_ROWS, GRID_COLS), dtype=bool)
    m2_cnn, m2_norm, _, _ = train_grid_cnn(
        X[:, m2_idx], ys["burning_now"], ys["affected_now"], mask_all, X[:1, m2_idx],
        epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED,
    )
    m3_cnn, m3_norm, _, _ = train_grid_cnn(
        X[:, m3_idx], ys["new_affected_3"], ys["new_affected_6"], mask_all, X[:1, m3_idx],
        epochs=110, lr=2.5e-3, weight_decay=2e-2, seed=SEED + 10,
    )

    m2_dir = MODEL_DIR / "model2_state_estimator"
    m3_dir = MODEL_DIR / "model3_spread_forecaster"
    m2_dir.mkdir(parents=True, exist_ok=True)
    m3_dir.mkdir(parents=True, exist_ok=True)

    with (m2_dir / "lgb_models.pkl").open("wb") as f:
        pickle.dump({"burning": m2_lgb_b, "affected": m2_lgb_a, "feature_names": m2_names, "feature_idx": m2_idx}, f)
    torch.save({"state_dict": m2_cnn.state_dict(), "norm_stats": m2_norm, "feature_names": m2_names, "feature_idx": m2_idx}, m2_dir / "cnn_multihead.pt")

    with (m3_dir / "lgb_models.pkl").open("wb") as f:
        pickle.dump({"new_3": m3_lgb_3, "new_6": m3_lgb_6, "feature_names": m3_names, "feature_idx": m3_idx}, f)
    torch.save({"state_dict": m3_cnn.state_dict(), "norm_stats": m3_norm, "feature_names": m3_names, "feature_idx": m3_idx}, m3_dir / "cnn_multihead.pt")

    # Feature importance summary (gain-agnostic split counts from LightGBM)
    m2_imp_b = {n: int(v) for n, v in sorted(zip(m2_names, m2_lgb_b.feature_importances_, strict=True), key=lambda kv: -kv[1])[:15]}
    m3_imp_6 = {n: int(v) for n, v in sorted(zip(m3_names, m3_lgb_6.feature_importances_, strict=True), key=lambda kv: -kv[1])[:15]}

    # Print key headline held-out metrics
    for tname, key in [("burning_now", "burning_now"), ("affected_now", "affected_now"), ("new_affected_3", "new_affected_3"), ("new_affected_6", "new_affected_6")]:
        sp_h = spatial_results["all_cells"][key]["hybrid"]
        sp_s = spatial_results["all_cells"][key]["smc_posterior" if key in ("burning_now", "affected_now") else "smc_forward"]
        te_h = temporal_results["locked_test_66"][key]["hybrid_consistent"]
        print(f"    [{tname}] Test66 Hybrid: PR-AUC={te_h['pr_auc']} ROC={te_h['roc_auc']} Brier={te_h['brier']} | Spatial4F Hybrid Brier={sp_h['brier']} (SMC={sp_s['brier']})")

    cnn_params_m2 = sum(p.numel() for p in m2_cnn.parameters())
    cnn_params_m3 = sum(p.numel() for p in m3_cnn.parameters())

    return {
        "temporal_holdout": temporal_results,
        "rolling_origin_cv": rolling,
        "spatial_block_cv": spatial_results,
        "model_sizes": {"model2_cnn_params": int(cnn_params_m2), "model3_cnn_params": int(cnn_params_m3)},
        "top_features": {"model2_burning_lgb": m2_imp_b, "model3_new60_lgb": m3_imp_6},
    }


def main() -> None:
    t0 = time.time()
    for d in (MODEL_DIR, METRICS_DIR, CONFIG_DIR, FEAT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    set_all_seeds(SEED)

    terrain_df = pd.read_csv(PROC_DIR / "terrain_clean.csv")
    thermal_df = pd.read_csv(PROC_DIR / "thermal_packets_clean.csv")
    wx_df = pd.read_csv(PROC_DIR / "weather_packets_clean.csv")
    ht_df = pd.read_csv(PROC_DIR / "historical_transitions_clean.csv")
    cal_df = pd.read_csv(PROC_DIR / "calibration_truth_clean.csv")
    static = prepare_static_terrain_arrays(terrain_df)

    burn_oof, burn_std, burn_metrics = train_burnability(terrain_df, cal_df)
    hazard_fn, m1_metrics, _ = train_transition_hazard(ht_df)

    obs_params = fit_thermal_obs_params_train_only(thermal_df, cal_df, [18, 30, 42])
    smc_cfg = tune_smc_params_train_only(static, terrain_df, thermal_df, wx_df, cal_df, burn_oof, hazard_fn, obs_params)
    smc_cfg["obs_params"] = obs_params

    feat_names, X, ys, refs, audits = build_cal01_dataset(
        static, terrain_df, thermal_df, wx_df, cal_df, burn_oof, hazard_fn, smc_cfg, obs_params,
    )
    m23_metrics = train_models_2_and_3(feat_names, X, ys, refs, burn_oof)

    # Save locked configs
    locked_cfg = {
        "mission": "KAIROS — THE BLACKOUT",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "device": "cpu",
        "torch_version": torch.__version__,
        "lightgbm_version": lgb.__version__,
        "xgboost_version": xgb.__version__,
        "ignition_rc": list(IGNITION_RC),
        "cutoffs": CUTOFFS,
        "smc_config": smc_cfg,
        "blend_weights_val54": m23_metrics["temporal_holdout"]["blend_weights_val54"],
        "model1_selected": m1_metrics["selected_model"],
        "coordinate_convention": "raw CSV row = y_m/100 (North), col = x_m/100 (East); North-up display flips row vertically.",
        "blind_data_used_in_training": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CONFIG_DIR / "blackout_locked_config.json").write_text(json.dumps(locked_cfg, indent=2), encoding="utf-8")

    all_metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "torch_version": torch.__version__,
        "burnability": burn_metrics,
        "model1_transition_hazard": m1_metrics,
        "models_2_and_3": m23_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (METRICS_DIR / "blackout_training_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    # Record SHA-256 checksums for every saved model artifact
    hashes = {}
    for p in sorted(MODEL_DIR.rglob("*")):
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "artifact_manifest.json") and not p.name.endswith(".md"):
            rel = p.relative_to(MODEL_DIR).as_posix()
            hashes[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (MODEL_DIR / "SHA256SUMS.txt").write_text(
        "\n".join(f"{v['sha256']}  {k}" for k, v in hashes.items()) + "\n",
        encoding="utf-8",
    )
    (MODEL_DIR / "artifact_manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"[4/4] Done in {time.time() - t0:.1f}s! Checkpoints + SHA256SUMS written -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
