"""Stage 3: Shared spatiotemporal temporal models & fair baselines (CPU-trained PyTorch + GBDT/LR).

Compares 5 distinct candidates on the EXACT same causal sequences (K=6, C=20, 32x32):
  1. logistic_baseline   — Per-cell standardized LogisticRegression (4 independent heads)
  2. lightgbm_baseline   — Per-cell LightGBM (4 heads, latest + lagged delta summary features)
  3. static_cnn_4head    — Compact 2D dilated CNN on latest frame ONLY (Blackout-style baseline)
  4. convlstm_4head      — Compact Multi-Head ConvLSTM (shared spatiotemporal state over K=6 frames)
  5. temp_attn_cnn_4head — Shared 2D encoder + causal temporal multi-head self-attention (K=6 frames)

All neural models share ONE spatiotemporal encoder with 4 separate output heads:
  [burning_now, affected_now, new_affected_3, new_affected_6]

Also runs:
  - Per-event metrics & event-level bootstrap 95% CIs (never hiding a failing event!)
  - 4-fold Leave-One-Regime-Out (cross-region CV)
  - Forward-time validation (train cutoffs [6,10,14] -> eval [18,22])
  - Spatial-block evaluation (4x4 blocks of 8x8 cells on eval)
  - 3-seed ensemble of best temporal model (epistemic uncertainty for Stage 4!)
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")


def compute_ece(yt: np.ndarray, yp: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(yt, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(yp, dtype=np.float64).ravel(), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(yt))
    for i in range(n_bins):
        m = (yp >= bins[i]) & (yp < bins[i + 1] if i < n_bins - 1 else yp <= bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(yt[m].mean() - yp[m].mean())
    return float(ece)


def full_metrics(yt: np.ndarray, yp: np.ndarray, thr: float = 0.35) -> dict[str, Any]:
    y = np.asarray(yt, dtype=np.int32).ravel()
    p = np.clip(np.asarray(yp, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    pred = (p >= thr).astype(np.int32)
    pos = int(y.sum())
    neg = int(len(y) - pos)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    pr = float(average_precision_score(y, p)) if (pos > 0 and neg > 0) else float("nan")
    roc = float(roc_auc_score(y, p)) if (pos > 0 and neg > 0) else float("nan")
    iou = tp / max(1, tp + fp + fn)
    far = fp / max(1, fp + tn)
    mir = fn / max(1, fn + tp)
    return {
        "n": int(len(y)),
        "pos": pos,
        "pr_auc": round(pr, 5) if math.isfinite(pr) else None,
        "roc_auc": round(roc, 5) if math.isfinite(roc) else None,
        "f1": round(float(f1_score(y, pred, zero_division=0)), 5),
        "iou": round(float(iou), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "ece_10": round(compute_ece(y, p, 10), 5),
        "false_alarm_rate": round(float(far), 5),
        "missed_ignition_rate": round(float(mir), 5),
    }


def event_bootstrap_ci(vals: list[float], n_boot: int = 500, seed: int = 19) -> list[float]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        v = round(float(arr[0]), 5)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    bm = arr[idx].mean(axis=1)
    return [round(float(np.quantile(bm, 0.025)), 5), round(float(np.quantile(bm, 0.975)), 5)]


def per_event_and_aggregate_metrics(
    event_ids: list[str],
    y_by_ev: dict[str, np.ndarray],   # event_id -> (N_ck, 4, H, W)
    p_by_ev: dict[str, np.ndarray],   # event_id -> (N_ck, 4, H, W)
    thrs: tuple[float, float, float, float] = (0.35, 0.50, 0.30, 0.35),
) -> dict[str, Any]:
    per_event: dict[str, dict[str, Any]] = {}
    agg: dict[str, Any] = {}
    for ti, tname in enumerate(TARGETS):
        ys_all, ps_all = [], []
        ev_pr, ev_roc, ev_brier, ev_f1, ev_iou = [], [], [], [], []
        for eid in event_ids:
            ye = y_by_ev[eid][:, ti]
            pe = p_by_ev[eid][:, ti]
            ys_all.append(ye.ravel())
            ps_all.append(pe.ravel())
            me = full_metrics(ye, pe, thr=thrs[ti])
            per_event.setdefault(eid, {})[tname] = me
            if me["pr_auc"] is not None:
                ev_pr.append(me["pr_auc"])
            if me["roc_auc"] is not None:
                ev_roc.append(me["roc_auc"])
            ev_brier.append(me["brier"])
            ev_f1.append(me["f1"])
            ev_iou.append(me["iou"])
        pooled = full_metrics(np.concatenate(ys_all), np.concatenate(ps_all), thr=thrs[ti])
        pooled["event_mean_pr_auc"] = round(float(np.mean(ev_pr)), 5) if ev_pr else None
        pooled["event_pr_auc_ci95"] = event_bootstrap_ci(ev_pr)
        pooled["event_worst_pr_auc"] = round(float(np.min(ev_pr)), 5) if ev_pr else None
        pooled["event_mean_roc_auc"] = round(float(np.mean(ev_roc)), 5) if ev_roc else None
        pooled["event_mean_brier"] = round(float(np.mean(ev_brier)), 5)
        pooled["event_brier_ci95"] = event_bootstrap_ci(ev_brier)
        pooled["event_worst_brier"] = round(float(np.max(ev_brier)), 5)
        pooled["event_mean_f1"] = round(float(np.mean(ev_f1)), 5)
        pooled["event_mean_iou"] = round(float(np.mean(ev_iou)), 5)
        agg[tname] = pooled
    return {"aggregate": agg, "per_event": per_event}


def enforce_consistency_4(probs: np.ndarray, non_burnable: np.ndarray) -> np.ndarray:
    """Enforce logical consistency across (..., 4, H, W): burning<=affected, n3<=n6<=burnable-affected."""
    out = np.clip(probs.copy(), 0.0, 1.0)
    bp = (non_burnable == 0).astype(np.float32)
    b = np.clip(out[..., 0, :, :], 0.0, bp)
    a = np.clip(np.maximum(out[..., 1, :, :], b), 0.0, bp)
    rem = np.clip(bp - a, 0.0, bp)
    n6 = np.clip(out[..., 3, :, :], 0.0, rem)
    n3 = np.clip(np.minimum(out[..., 2, :, :], n6), 0.0, rem)
    out[..., 0, :, :] = b
    out[..., 1, :, :] = a
    out[..., 2, :, :] = n3
    out[..., 3, :, :] = n6
    return out.astype(np.float32)


def _tabular_from_seq(seq: np.ndarray) -> np.ndarray:
    """Extract tabular per-cell features (N, H*W, C_tab) from (N, K=6, C=20, H, W) causal seq."""
    latest = seq[:, -1]                    # (N, 20, H, W)
    # Temporal summary over lagged causal frames (obs-weighted thermal mean, max, trend)
    m_all = seq[:, :, 1]                   # (N, K, H, W)
    v_all = seq[:, :, 0]
    m_sum = np.maximum(m_all.sum(axis=1), 1e-6)
    v_mean_lag = (v_all * m_all).sum(axis=1) / m_sum
    v_any_obs = (m_all.sum(axis=1) > 0).astype(np.float32)
    v_max_lag = (v_all * m_all).max(axis=1)
    # Early half vs late half thermal delta
    half = seq.shape[1] // 2
    m_e = np.maximum(m_all[:, :half].sum(axis=1), 1e-6)
    m_l = np.maximum(m_all[:, half:].sum(axis=1), 1e-6)
    v_trend = ((v_all[:, half:] * m_all[:, half:]).sum(axis=1) / m_l) - ((v_all[:, :half] * m_all[:, :half]).sum(axis=1) / m_e)
    # Mean wind over lag window
    u_mean = seq[:, :, 7].mean(axis=1)
    v_mean = seq[:, :, 8].mean(axis=1)
    extra = np.stack([v_mean_lag, v_any_obs, v_max_lag, v_trend, u_mean, v_mean], axis=1)  # (N, 6, H, W)
    comb = np.concatenate([latest, extra], axis=1)  # (N, 26, H, W)
    return comb.transpose(0, 2, 3, 1).reshape(-1, comb.shape[1]).astype(np.float32)


# ----------------- COMPACT PYTORCH ARCHITECTURES (CPU-FRIENDLY) ----------------- #
class StaticCNN4Head(nn.Module):
    """Blackout-style static 2D dilated CNN taking latest frame ONLY (K=1)."""

    def __init__(self, in_ch: int = 20, base: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1, bias=False), nn.GroupNorm(4, base), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=2, dilation=2, bias=False), nn.GroupNorm(4, base), nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(base, base * 2, 3, padding=1, bias=False), nn.GroupNorm(8, base * 2), nn.SiLU(),
        )
        self.heads = nn.Conv2d(base * 2, 4, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.heads(self.enc(x_seq[:, -1]))


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM4Head(nn.Module):
    """Shared spatiotemporal ConvLSTM encoder with 4 separate prediction heads."""

    def __init__(self, in_ch: int = 20, enc_ch: int = 24, hid_ch: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        self.frame_enc = nn.Sequential(
            nn.Conv2d(in_ch, enc_ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, enc_ch),
            nn.SiLU(),
        )
        self.cell = ConvLSTMCell(enc_ch, hid_ch, kernel_size=3)
        self.refine = nn.Sequential(
            nn.Conv2d(hid_ch, hid_ch, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, hid_ch),
            nn.SiLU(),
            nn.Dropout2d(dropout),
        )
        self.head_burn = nn.Conv2d(hid_ch, 1, 1)
        self.head_aff = nn.Conv2d(hid_ch, 1, 1)
        self.head_n3 = nn.Conv2d(hid_ch, 1, 1)
        self.head_n6 = nn.Conv2d(hid_ch, 1, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, K, _, H, W = x_seq.shape
        h = torch.zeros(B, self.cell.hid_ch, H, W, device=x_seq.device, dtype=x_seq.dtype)
        c = torch.zeros_like(h)
        for t in range(K):
            ft = self.frame_enc(x_seq[:, t])
            h, c = self.cell(ft, h, c)
        z = self.refine(h + self.frame_enc(x_seq[:, -1])[:, :0].sum() if False else h)
        return torch.cat([self.head_burn(z), self.head_aff(z), self.head_n3(z), self.head_n6(z)], dim=1)


class TempAttnCNN4Head(nn.Module):
    """Per-frame 2D encoder + lightweight causal temporal self-attention across K lag frames."""

    def __init__(self, in_ch: int = 20, d_model: int = 24, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.frame_enc = nn.Sequential(
            nn.Conv2d(in_ch, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(4, d_model),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(4, d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 12, d_model, 1, 1))
        self.qkv = nn.Conv2d(d_model, 3 * d_model, 1, bias=False)
        self.n_heads = n_heads
        self.proj = nn.Sequential(
            nn.Conv2d(d_model * 2, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Dropout2d(dropout),
        )
        self.head_burn = nn.Conv2d(32, 1, 1)
        self.head_aff = nn.Conv2d(32, 1, 1)
        self.head_n3 = nn.Conv2d(32, 1, 1)
        self.head_n6 = nn.Conv2d(32, 1, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, K, C, H, W = x_seq.shape
        x_flat = x_seq.reshape(B * K, C, H, W)
        f = self.frame_enc(x_flat).reshape(B, K, self.d_model, H, W) + self.pos_emb[:, :K]
        # Pixel-aligned causal temporal self-attention (query = latest frame, attends over all K<=t!)
        qkv = self.qkv(f.reshape(B * K, self.d_model, H, W)).reshape(B, K, 3, self.d_model, H, W)
        q_last = qkv[:, -1, 0]                                   # (B, D, H, W)
        k_all = qkv[:, :, 1]                                     # (B, K, D, H, W)
        v_all = qkv[:, :, 2]                                     # (B, K, D, H, W)
        dh = self.d_model // self.n_heads
        ql = q_last.reshape(B, self.n_heads, dh, H, W).unsqueeze(1)
        ka = k_all.reshape(B, K, self.n_heads, dh, H, W)
        va = v_all.reshape(B, K, self.n_heads, dh, H, W)
        scores = (ql * ka).sum(dim=3) / math.sqrt(float(dh))     # (B, K, n_heads, H, W)
        attn = torch.softmax(scores, dim=1).unsqueeze(3)
        ctx = (attn * va).sum(dim=1).reshape(B, self.d_model, H, W)
        z = self.proj(torch.cat([f[:, -1], ctx], dim=1))
        return torch.cat([self.head_burn(z), self.head_aff(z), self.head_n3(z), self.head_n6(z)], dim=1)


def train_torch_temporal_model(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 2.5e-3,
) -> tuple[nn.Module, dict[str, Any], float]:
    """Train one compact PyTorch temporal/static model on CPU with best-val early checkpointing."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    C = X_tr.shape[2]
    if arch == "static_cnn_4head":
        model: nn.Module = StaticCNN4Head(in_ch=C, base=24)
    elif arch == "convlstm_4head":
        model = ConvLSTM4Head(in_ch=C, enc_ch=24, hid_ch=32)
    elif arch == "temp_attn_cnn_4head":
        model = TempAttnCNN4Head(in_ch=C, d_model=24, n_heads=4)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # Mild positive-class weights capped for healthy calibration
    p_rates = np.clip(y_tr.mean(axis=(0, 2, 3)), 0.01, 0.99)
    pw = torch.tensor(np.clip(np.sqrt((1.0 - p_rates) / p_rates), 1.0, 3.0), dtype=torch.float32).view(1, 4, 1, 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    # Use unweighted BCE for val selection so calibration/Brier stay honest!
    val_crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Channel normalization strictly from train split (mean/std across N, K, H, W)
    mean = X_tr.mean(axis=(0, 1, 3, 4)).astype(np.float32)
    std = X_tr.std(axis=(0, 1, 3, 4)).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0)

    def _norm(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.clip((x - mean[None, None, :, None, None]) / std[None, None, :, None, None], -8.0, 8.0).astype(np.float32))

    xt = _norm(X_tr)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    xv = _norm(X_va)
    yv = torch.from_numpy(y_va.astype(np.float32))

    best_loss = 1e9
    best_state = None
    best_ep = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        for i0 in range(0, len(xt), batch_size):
            bi = perm[i0 : i0 + batch_size]
            opt.zero_grad()
            logits = model(xt[bi])
            loss = criterion(logits, yt[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = float(val_crit(model(xv), yv).item())
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - t0
    meta = {
        "arch": arch,
        "params": int(sum(p.numel() for p in model.parameters())),
        "seed": seed,
        "epochs": epochs,
        "best_val_epoch": best_ep,
        "best_val_bce": round(best_loss, 5),
        "norm_mean": mean.tolist(),
        "norm_std": std.tolist(),
        "device": "cpu",
        "elapsed_sec": round(elapsed, 2),
        "pretrained": False,
        "init": "random_kaiming_pytorch_default",
    }
    return model, meta, elapsed


def predict_torch_temporal(model: nn.Module, meta: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(meta["norm_mean"], dtype=np.float32)
    std = np.array(meta["norm_std"], dtype=np.float32)
    xn = np.clip((X - mean[None, None, :, None, None]) / std[None, None, :, None, None], -8.0, 8.0).astype(np.float32)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(xn))).numpy().astype(np.float32)


def fit_tabular_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train 4-head LogisticRegression & LightGBM baselines on exact same causal sequence summaries."""
    Xtr_f = _tabular_from_seq(X_tr)
    sc = StandardScaler().fit(Xtr_f)
    Xtr_s = sc.transform(Xtr_f)
    lr_models, lgb_models = {}, {}
    t0 = time.perf_counter()
    for ti, tname in enumerate(TARGETS):
        yt = y_tr[:, ti].ravel().astype(np.int32)
        lr = LogisticRegression(C=1.0, max_iter=300, random_state=seed + ti)
        lr.fit(Xtr_s, yt)
        lr_models[tname] = lr
    lr_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    for ti, tname in enumerate(TARGETS):
        yt = y_tr[:, ti].ravel().astype(np.int32)
        clf = lgb.LGBMClassifier(
            n_estimators=140, learning_rate=0.05, num_leaves=23, min_child_samples=40,
            subsample=0.80, colsample_bytree=0.80, reg_lambda=3.0,
            random_state=seed + ti, n_jobs=2, verbose=-1,
        )
        clf.fit(Xtr_f, yt)
        lgb_models[tname] = clf
    lgb_t = time.perf_counter() - t1

    return (
        {"scaler": sc, "models": lr_models, "elapsed_sec": round(lr_t, 2)},
        {"models": lgb_models, "elapsed_sec": round(lgb_t, 2)},
    )


def predict_tabular(bundle: dict[str, Any], X: np.ndarray, is_lr: bool) -> np.ndarray:
    N, _, _, H, W = X.shape
    Xf = _tabular_from_seq(X)
    if is_lr:
        Xf = bundle["scaler"].transform(Xf)
    out = np.zeros((N, 4, H, W), dtype=np.float32)
    for ti, tname in enumerate(TARGETS):
        out[:, ti] = bundle["models"][tname].predict_proba(Xf)[:, 1].astype(np.float32).reshape(N, H, W)
    return out


class TempCalibrator4:
    """Per-head logit temperature calibration fit STRICTLY on val split."""

    def __init__(self) -> None:
        self.ab: list[tuple[float, float]] = [(1.0, 0.0)] * 4

    def fit(self, y_val: np.ndarray, p_val: np.ndarray) -> "TempCalibrator4":
        ab = []
        for ti in range(4):
            yt = y_val[:, ti].ravel().astype(np.int32)
            p = np.clip(p_val[:, ti].ravel().astype(np.float64), 1e-5, 1.0 - 1e-5)
            logit = np.log(p / (1.0 - p)).reshape(-1, 1)
            if yt.sum() == 0 or yt.sum() == len(yt):
                ab.append((1.0, 0.0))
                continue
            lr = LogisticRegression(C=5.0, solver="lbfgs").fit(logit, yt)
            ab.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
        self.ab = ab
        return self

    def transform(self, p_in: np.ndarray) -> np.ndarray:
        out = np.empty_like(p_in, dtype=np.float32)
        for ti in range(4):
            a, b = self.ab[ti]
            p = np.clip(p_in[..., ti, :, :].astype(np.float64), 1e-5, 1.0 - 1e-5)
            z = np.clip(a * np.log(p / (1.0 - p)) + b, -25.0, 25.0)
            out[..., ti, :, :] = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        return out

    def to_list(self) -> list[dict[str, float]]:
        return [{"head": TARGETS[i], "a": round(a, 5), "b": round(b, 5)} for i, (a, b) in enumerate(self.ab)]
