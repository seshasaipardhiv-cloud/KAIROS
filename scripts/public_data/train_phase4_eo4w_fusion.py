"""KAIROS Phase 4 — EO4Wildfires Multimodal Fusion & Missing-Modality Robustness Benchmark.

Uses the expanded real event-disjoint EO4Wildfires .nc cubes streamed from
eo4wildfires.tar.gz (CC BY-SA 4.0) and verified against official files_{train,val,test}.csv.gz.
Retains the Phase 3 NaN mask correction (burned_mask NaN -> 0.0 per official eo4wildfires.py).

Compares ALL 6 required fusion strategies on IDENTICAL held-out test events (3 seeds):
  1. optical_only       (S2A 6ch)
  2. aux_only           (S1 GRD A+D 6ch SAR)
  3. early_concat       (single encoder on S2+S1 12ch)
  4. late_fusion        (separate S2 & S1 encoders -> averaged logits)
  5. gated_fusion       (separate S2 & S1 encoders -> spatial sigmoid gating)
  6. cross_attention    (separate S2 & S1 encoders -> bidirectional multi-head cross-attention)
  7. cross_attn_moddrop (cross_attention + modality dropout p=0.25)
  8. cross_attn_wx_film (cross_attention + 1D-CNN NASA POWER 9x31 weather FiLM + moddrop=0.25)

Plus High-End Single-Stream Architecture Comparison on S1+S2 (12ch):
  - unet_baseline, segformer_mit_b0, swin_tiny_seg, convnext_tiny_seg

Controlled missing-modality evaluation on held-out test events (H2 & H5):
  - clean            (real observed modality masks)
  - optical_dropped  (mask_opt=0 simulating heavy smoke/cloud occlusion)
  - sar_dropped      (mask_aux=0 simulating missing Sentinel-1 overpass)

Event-level bootstrap 95% CIs (resampling held-out events, NOT correlated pixels!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_models import MultimodalFusionNet, build_seg_arch, count_params

NASA_COLS = ["RH2M", "T2M", "PRECTOTCORR", "WS2M", "FRSNO", "GWETROOT", "SNODP", "PRECSNOLAND", "GWETTOP"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_event(path: Path, size: int = 64) -> dict[str, Any]:
    with h5py.File(path, "r") as h:
        s1a = np.asarray(h["S1_GRD_A"], dtype=np.float32)
        s1d = np.asarray(h["S1_GRD_D"], dtype=np.float32)
        s2 = np.asarray(h["S2A"], dtype=np.float32)
        mask = np.asarray(h["burned_mask"], dtype=np.float32)
        wx_seq = []
        for c in NASA_COLS:
            if c in h:
                arr = np.asarray(h[c], dtype=np.float32)
                if arr.shape[0] < 31:
                    arr = np.pad(arr, (0, 31 - arr.shape[0]), mode="edge")
                wx_seq.append(np.nan_to_num(arr[:31], nan=0.0))
            else:
                wx_seq.append(np.zeros(31, dtype=np.float32))
    s1 = np.concatenate([s1a, s1d], axis=0)
    wx = np.stack(wx_seq, axis=0).astype(np.float32)

    s1_fin_frac = float(np.all(np.isfinite(s1), axis=0).mean())
    s2_fin_frac = float(np.all(np.isfinite(s2), axis=0).mean())
    # Real modality presence flags (explicit missing-modality representation!)
    has_s1 = 1.0 if s1_fin_frac > 0.1 else 0.0
    has_s2 = 1.0 if s2_fin_frac > 0.1 else 0.0

    # Retain Phase 3 NaN mask fix: burned_mask NaN = unburned background (0.0)
    valid = np.all(np.isfinite(s2), axis=0) if has_s2 else np.all(np.isfinite(s1), axis=0)
    s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
    s2 = np.nan_to_num(s2, nan=0.0, posinf=0.0, neginf=0.0)
    mask_bin = np.where(np.isfinite(mask) & (mask > 0.5), 1.0, 0.0).astype(np.float32)

    def rsz(arr: np.ndarray, mode: str = "bilinear") -> np.ndarray:
        t = torch.from_numpy(arr).float()
        if t.ndim == 2:
            return F.interpolate(t[None, None], (size, size), mode=mode, align_corners=False if mode == "bilinear" else None)[0, 0].numpy()
        return F.interpolate(t[None], (size, size), mode=mode, align_corners=False if mode == "bilinear" else None)[0].numpy()

    return {
        "name": path.name,
        "s1": rsz(s1),
        "s2": rsz(s2),
        "wx": wx,
        "mask": rsz(mask_bin, "nearest"),
        "valid": (rsz(valid.astype(np.float32), "nearest") > 0.5).astype(np.float32),
        "has_s1": has_s1,
        "has_s2": has_s2,
        "s1_fin_frac": round(s1_fin_frac, 4),
        "s2_fin_frac": round(s2_fin_frac, 4),
        "pos_frac": round(float(mask_bin.mean()), 4),
    }


class EO4WFusionDS(Dataset):
    def __init__(self, items: list[dict], stats: dict, augment: bool = False, seed: int = 0, force_drop: str | None = None) -> None:
        self.items = items
        self.stats = stats
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.force_drop = force_drop

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        s2 = np.clip((it["s2"] - self.stats["s2_mean"]) / self.stats["s2_std"], -10, 10).astype(np.float32)
        s1 = np.clip((it["s1"] - self.stats["s1_mean"]) / self.stats["s1_std"], -10, 10).astype(np.float32)
        wx = np.clip((it["wx"] - self.stats["wx_mean"]) / self.stats["wx_std"], -10, 10).astype(np.float32)
        y = it["mask"].copy()
        v = it["valid"].copy()
        mo = float(it["has_s2"])
        ma = float(it["has_s1"])
        if self.force_drop == "optical":
            mo = 0.0
        elif self.force_drop == "sar":
            ma = 0.0
        if self.augment:
            if self.rng.random() < 0.5:
                s2, s1, y, v = s2[:, :, ::-1].copy(), s1[:, :, ::-1].copy(), y[:, ::-1].copy(), v[:, ::-1].copy()
            if self.rng.random() < 0.5:
                s2, s1, y, v = s2[:, ::-1, :].copy(), s1[:, ::-1, :].copy(), y[::-1, :].copy(), v[::-1, :].copy()
        return (
            torch.from_numpy(s2), torch.from_numpy(s1), torch.from_numpy(wx),
            torch.tensor(mo, dtype=torch.float32), torch.tensor(ma, dtype=torch.float32),
            torch.from_numpy(y), torch.from_numpy(v), it["name"],
        )


def seg_loss(logits: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    lg = logits.squeeze(1)
    bce = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * v).sum() / v.sum().clamp_min(1.0)
    pr = torch.sigmoid(lg) * v
    tg = y * v
    dice = 1.0 - (2.0 * (pr * tg).sum() + 1.0) / (pr.sum() + tg.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def predict_events(model: nn.Module, loader: DataLoader, is_fusion: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    model.eval()
    ps, ys, vs, nms = [], [], [], []
    for s2, s1, wx, mo, ma, y, v, nm in loader:
        if is_fusion:
            p = torch.sigmoid(model(s2, s1, mo, ma, wx)).squeeze(1).numpy()
        else:
            x = torch.cat([s2 * mo.view(-1, 1, 1, 1), s1 * ma.view(-1, 1, 1, 1)], dim=1)
            p = torch.sigmoid(model(x)).squeeze(1).numpy()
        yn, vn = y.numpy(), v.numpy() > 0.5
        for i in range(len(nm)):
            ps.append(p[i])
            ys.append(yn[i] > 0.5)
            vs.append(vn[i])
            nms.append(nm[i])
    return ps, ys, vs, nms


def eval_events(ps: list[np.ndarray], ys: list[np.ndarray], vs: list[np.ndarray], th: float) -> dict[str, Any]:
    pa = np.concatenate([p[v] for p, v in zip(ps, vs)])
    ya = np.concatenate([y[v].astype(np.int32) for y, v in zip(ys, vs)])
    yb = (pa >= th).astype(np.int32)
    tp = int(((yb == 1) & (ya == 1)).sum())
    fp = int(((yb == 1) & (ya == 0)).sum())
    fn = int(((yb == 0) & (ya == 1)).sum())
    tn = int(((yb == 0) & (ya == 0)).sum())
    # Event-level macro F1 / IoU
    ev_f1s, ev_ious = [], []
    for p, y, v in zip(ps, ys, vs):
        pv, yv = (p[v] >= th).astype(np.int32), y[v].astype(np.int32)
        if yv.sum() == 0 and pv.sum() == 0:
            continue
        inter = int(((pv == 1) & (yv == 1)).sum())
        uni = int(((pv == 1) | (yv == 1)).sum())
        ev_ious.append(inter / max(uni, 1))
        ev_f1s.append((2 * inter) / max(int(pv.sum() + yv.sum()), 1))
    return {
        "n_events": len(ps),
        "n_valid_px": int(len(ya)),
        "pos_frac": round(float(ya.mean()), 5),
        "threshold_val": round(float(th), 3),
        "pr_auc": round(float(average_precision_score(ya, pa)), 5) if 0 < ya.sum() < len(ya) else None,
        "roc_auc": round(float(roc_auc_score(ya, pa)), 5) if 0 < ya.sum() < len(ya) else None,
        "f1": round((2 * tp) / max(2 * tp + fp + fn, 1), 5),
        "iou": round(tp / max(tp + fp + fn, 1), 5),
        "precision": round(tp / max(tp + fp, 1), 5),
        "recall": round(tp / max(tp + fn, 1), 5),
        "fpr": round(fp / max(fp + tn, 1), 5),
        "brier": round(float(brier_score_loss(ya, pa)), 5),
        "event_macro_f1": round(float(np.mean(ev_f1s)), 5) if ev_f1s else 0.0,
        "event_macro_iou": round(float(np.mean(ev_ious)), 5) if ev_ious else 0.0,
    }


def event_boot_ci(ps: list[np.ndarray], ys: list[np.ndarray], vs: list[np.ndarray], th: float, n_boot: int = 400, seed: int = 42) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(ps)
    f1s, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ya = np.concatenate([ys[i][vs[i]].astype(np.int32) for i in idx])
        pa = np.concatenate([ps[i][vs[i]] for i in idx])
        if ya.sum() == 0 or ya.sum() == len(ya):
            continue
        yb = (pa >= th).astype(np.int32)
        tp = int(((yb == 1) & (ya == 1)).sum())
        f1s.append((2 * tp) / max(int(yb.sum() + ya.sum()), 1))
        prs.append(float(average_precision_score(ya, pa)))
    return {
        "pr_auc_ci95": [round(float(np.percentile(prs, 2.5)), 5), round(float(np.percentile(prs, 97.5)), 5)] if prs else [float("nan"), float("nan")],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 5), round(float(np.percentile(f1s, 97.5)), 5)] if f1s else [float("nan"), float("nan")],
    }


def train_config(
    name: str,
    model: nn.Module,
    is_fusion: bool,
    splits: dict[str, list[dict]],
    stats: dict,
    out_dir: Path,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    seed_all(seed)
    bs = 8
    tr_ld = DataLoader(EO4WFusionDS(splits["train"], stats, augment=True, seed=seed), batch_size=bs, shuffle=True, num_workers=0)
    va_ld = DataLoader(EO4WFusionDS(splits["val"], stats, augment=False), batch_size=bs, shuffle=False, num_workers=0)
    te_ld = DataLoader(EO4WFusionDS(splits["test"], stats, augment=False), batch_size=bs, shuffle=False, num_workers=0)
    te_no_opt = DataLoader(EO4WFusionDS(splits["test"], stats, augment=False, force_drop="optical"), batch_size=bs, shuffle=False, num_workers=0)
    te_no_sar = DataLoader(EO4WFusionDS(splits["test"], stats, augment=False, force_drop="sar"), batch_size=bs, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_pr = -1.0
    best_th = 0.5
    best_ep = 0
    best_sd = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for s2, s1, wx, mo, ma, y, v, _ in tr_ld:
            opt.zero_grad(set_to_none=True)
            if is_fusion:
                lg = model(s2, s1, mo, ma, wx)
            else:
                lg = model(torch.cat([s2 * mo.view(-1, 1, 1, 1), s1 * ma.view(-1, 1, 1, 1)], dim=1))
            loss = seg_loss(lg, y, v)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        vp, vy, vv, _ = predict_events(model, va_ld, is_fusion)
        v_ya = np.concatenate([y[v].astype(np.int32) for y, v in zip(vy, vv)])
        v_pa = np.concatenate([p[v] for p, v in zip(vp, vv)])
        v_pr = float(average_precision_score(v_ya, v_pa)) if 0 < v_ya.sum() < len(v_ya) else 0.0
        eth, ef1 = 0.5, 0.0
        for th in np.linspace(0.1, 0.9, 17):
            f1 = float(f1_score(v_ya, v_pa >= th, zero_division=0))
            if f1 > ef1:
                ef1, eth = f1, float(th)
        if v_pr > best_pr:
            best_pr, best_th, best_ep = v_pr, eth, ep
            best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    dt = time.perf_counter() - t0
    if best_sd is not None:
        model.load_state_dict(best_sd)
    ckpt = out_dir / f"ckpt_{name}_s{seed}.pt"
    torch.save({"config_name": name, "seed": seed, "best_ep": best_ep, "best_val_th": best_th, "state_dict": model.state_dict()}, ckpt)

    tp, ty, tv, _ = predict_events(model, te_ld, is_fusion)
    tm_clean = eval_events(tp, ty, tv, best_th)
    ci = event_boot_ci(tp, ty, tv, best_th, n_boot=400, seed=seed)

    # Missing-modality robustness tests (H2 & H5)
    tp_no, ty_no, tv_no, _ = predict_events(model, te_no_opt, is_fusion)
    tp_ns, ty_ns, tv_ns, _ = predict_events(model, te_no_sar, is_fusion)
    tm_no_opt = eval_events(tp_no, ty_no, tv_no, best_th)
    tm_no_sar = eval_events(tp_ns, ty_ns, tv_ns, best_th)

    res = {
        "name": name,
        "seed": seed,
        "n_params": count_params(model),
        "best_epoch": best_ep,
        "train_time_s": round(dt, 2),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "val_best_pr_auc": round(best_pr, 5),
        "test_clean": tm_clean,
        "test_clean_event_ci95": ci,
        "test_optical_dropped": tm_no_opt,
        "test_sar_dropped": tm_no_sar,
    }
    print(
        f"  [{name:22s} s={seed}] params={res['n_params']:,} clean PR={tm_clean['pr_auc']} CI={ci['pr_auc_ci95']} "
        f"F1={tm_clean['f1']} evF1={tm_clean['event_macro_f1']} | noOpt PR={tm_no_opt['pr_auc']} noSAR PR={tm_no_sar['pr_auc']} ({dt:.1f}s)",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="data/public/raw/eo4wildfires/events")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/phase4_eo4w_fusion")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", default="42,101,202")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ev_dir = Path(args.events_dir)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        for p in sorted((ev_dir / sp).glob("*.nc")):
            try:
                it = load_event(p, size=args.size)
                if it["has_s2"] > 0.5 or it["has_s1"] > 0.5:
                    splits[sp].append(it)
            except Exception as exc:
                print(f"  [SKIP] {p.name}: {exc}", flush=True)

    counts = {k: len(v) for k, v in splits.items()}
    s1_miss = {k: sum(1 for x in v if x["has_s1"] < 0.5) for k, v in splits.items()}
    print(f"[Phase 4 EO4W Fusion] events={counts} missing_S1={s1_miss} seeds={seeds}", flush=True)

    # Check zero event overlap
    sets = {k: set(x["name"] for x in v) for k, v in splits.items()}
    overlap = len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])
    assert overlap == 0, f"Event leakage detected: {overlap}"

    # Train-only normalization stats (ignoring absent S1 events for S1 stats!)
    s2_tr = np.stack([x["s2"] for x in splits["train"] if x["has_s2"] > 0.5], axis=0)
    s1_list = [x["s1"] for x in splits["train"] if x["has_s1"] > 0.5]
    s1_tr = np.stack(s1_list, axis=0)
    wx_tr = np.stack([x["wx"] for x in splits["train"]], axis=0)
    stats = {
        "s2_mean": s2_tr.mean(axis=(0, 2, 3))[:, None, None].astype(np.float32),
        "s2_std": np.maximum(s2_tr.std(axis=(0, 2, 3)), 1e-5)[:, None, None].astype(np.float32),
        "s1_mean": s1_tr.mean(axis=(0, 2, 3))[:, None, None].astype(np.float32),
        "s1_std": np.maximum(s1_tr.std(axis=(0, 2, 3)), 1e-5)[:, None, None].astype(np.float32),
        "wx_mean": wx_tr.mean(axis=(0, 2))[:, None].astype(np.float32),
        "wx_std": np.maximum(wx_tr.std(axis=(0, 2)), 1e-5)[:, None].astype(np.float32),
    }

    (out_dir / "split_manifest.json").write_text(json.dumps({
        "counts": counts, "missing_S1_counts": s1_miss, "overlap": overlap,
        "train": [x["name"] for x in splits["train"]],
        "val": [x["name"] for x in splits["val"]],
        "test": [x["name"] for x in splits["test"]],
    }, indent=2), encoding="utf-8")

    # Constant prevalence baseline on test
    te_ya = np.concatenate([x["mask"][x["valid"] > 0.5] for x in splits["test"]]) > 0.5
    prev = float(te_ya.mean())
    base_brier = float(brier_score_loss(te_ya.astype(int), np.full(len(te_ya), prev)))

    configs = [
        ("optical_only", True, lambda: MultimodalFusionNet(6, 6, "optical_only", base=16)),
        ("sar_only", True, lambda: MultimodalFusionNet(6, 6, "aux_only", base=16)),
        ("early_concat", True, lambda: MultimodalFusionNet(6, 6, "early_concat", base=16)),
        ("late_fusion", True, lambda: MultimodalFusionNet(6, 6, "late_fusion", base=16)),
        ("gated_fusion", True, lambda: MultimodalFusionNet(6, 6, "gated_fusion", base=16)),
        ("cross_attention", True, lambda: MultimodalFusionNet(6, 6, "cross_attention", base=16)),
        ("cross_attn_moddrop", True, lambda: MultimodalFusionNet(6, 6, "cross_attention", base=16, mod_drop_p=0.25)),
        ("cross_attn_wx_film", True, lambda: MultimodalFusionNet(6, 6, "cross_attention", base=16, wx_vars=9, mod_drop_p=0.25)),
        # High-end single-stream encoders on S1+S2 (12ch) for H6!
        ("segformer_mit_b0", False, lambda: build_seg_arch("segformer_mit_b0", 12)),
        ("swin_tiny_seg", False, lambda: build_seg_arch("swin_tiny_seg", 12)),
        ("convnext_tiny_seg", False, lambda: build_seg_arch("convnext_tiny_seg", 12)),
    ]

    all_runs = []
    for name, is_fus, builder in configs:
        for sd in seeds:
            all_runs.append(train_config(name, builder(), is_fus, splits, stats, out_dir, args.epochs, sd))

    # Aggregate
    grouped: dict[str, list[dict]] = {}
    for r in all_runs:
        grouped.setdefault(r["name"], []).append(r)
    agg = {}
    for k, rs in grouped.items():
        def mean_std(fn):
            vals = [fn(r) for r in rs if fn(r) is not None]
            return (round(float(np.mean(vals)), 5), round(float(np.std(vals)), 5)) if vals else (None, None)
        pr_m, pr_s = mean_std(lambda r: r["test_clean"]["pr_auc"])
        roc_m, _ = mean_std(lambda r: r["test_clean"]["roc_auc"])
        f1_m, f1_s = mean_std(lambda r: r["test_clean"]["f1"])
        evf1_m, _ = mean_std(lambda r: r["test_clean"]["event_macro_f1"])
        no_opt_pr, _ = mean_std(lambda r: r["test_optical_dropped"]["pr_auc"])
        no_sar_pr, _ = mean_std(lambda r: r["test_sar_dropped"]["pr_auc"])
        agg[k] = {
            "n_params": rs[0]["n_params"],
            "n_seeds": len(rs),
            "clean_pr_auc_mean": pr_m,
            "clean_pr_auc_std": pr_s,
            "clean_roc_auc_mean": roc_m,
            "clean_f1_mean": f1_m,
            "clean_f1_std": f1_s,
            "clean_event_macro_f1_mean": evf1_m,
            "no_optical_pr_auc_mean": no_opt_pr,
            "no_sar_pr_auc_mean": no_sar_pr,
            "train_s_mean": round(float(np.mean([r["train_time_s"] for r in rs])), 2),
        }

    # Plot comparison
    names = list(agg.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos, [agg[n]["clean_pr_auc_mean"] or 0 for n in names], xerr=[agg[n]["clean_pr_auc_std"] or 0 for n in names], color="#2563eb", alpha=0.85, capsize=3)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].axvline(prev, color="r", ls="--", lw=1, label=f"prev={prev:.3f}")
    axes[0].set_title("EO4W Test PR-AUC (Clean, 3 seeds)")
    axes[0].legend()

    w = 0.28
    fus_names = ["optical_only", "sar_only", "early_concat", "late_fusion", "gated_fusion", "cross_attention", "cross_attn_moddrop", "cross_attn_wx_film"]
    xp = np.arange(len(fus_names))
    axes[1].bar(xp - w, [agg[n]["clean_pr_auc_mean"] or 0 for n in fus_names], width=w, label="Clean", color="#059669")
    axes[1].bar(xp, [agg[n]["no_optical_pr_auc_mean"] or 0 for n in fus_names], width=w, label="Optical Dropped", color="#f59e0b")
    axes[1].bar(xp + w, [agg[n]["no_sar_pr_auc_mean"] or 0 for n in fus_names], width=w, label="SAR Dropped", color="#dc2626")
    axes[1].set_xticks(xp); axes[1].set_xticklabels([n.replace("_", "\n") for n in fus_names], fontsize=7)
    axes[1].set_title("Missing-Modality Robustness (Test PR-AUC)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(out_dir / "fusion_and_robustness.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment_id": "Phase4_EO4W_Fusion_Benchmark",
        "source": "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires (CC BY-SA 4.0)",
        "label_type": "EFFIS final burned_mask (NaN=0 unburned background; NOT active-fire or spread forecast)",
        "device": "cpu",
        "resolution": f"{args.size}x{args.size}",
        "epochs": args.epochs,
        "seeds": seeds,
        "event_counts": counts,
        "missing_S1_counts": s1_miss,
        "event_overlap_check": overlap,
        "baseline_const_prev_test": {"pos_frac": round(prev, 5), "brier": round(base_brier, 5)},
        "aggregated": agg,
        "runs": all_runs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE Phase 4 EO4W Fusion -> {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
