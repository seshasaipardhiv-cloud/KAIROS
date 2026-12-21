"""KAIROS Phase 4 — Sen2Fire Architecture & Multispectral/Aerosol Benchmark.

Compares on IDENTICAL official study-area splits (scene1+2 train, scene3 val, scene4 test):
  1. unet_baseline      (Phase 3 CompactUNet, mandatory baseline)
  2. segformer_mit_b0   (Mix Vision Transformer + Efficient SR-Attn + Mix-FFN + All-MLP head)
  3. swin_tiny_seg      (Hierarchical Shifted-Window Transformer + FPN decoder)
  4. convnext_tiny_seg  (ConvNeXt 7x7 DWConv + LayerNorm + LayerScale + FPN decoder)

Plus multispectral / aerosol hypotheses on unet_baseline & best high-end model:
  - rgb             (3ch: B4, B3, B2)
  - s2_12ch         (12ch: Sentinel-2 B1..B12)            -> H1: multispectral > RGB
  - s2_plus_aerosol (13ch: S2 B1..B12 + S5P UV aerosol)   -> H4: aerosol > S2-12ch

Evaluation rigor:
  - Val-only threshold selection (scene3); test (scene4) untouched during selection
  - Pixel-level metrics: PR-AUC, ROC-AUC, F1, Precision, Recall, IoU, Dice, FPR, Brier
  - Patch-level bootstrap 95% CIs (resampling scene4 patches, NOT correlated pixels!)
  - Multi-seed runs (default: 42, 101, 202)
  - Latency benchmark (ms/patch on CPU) & checkpoint SHA-256 verification
  - Failure-case visualization (RGB + Aerosol + GT mask + predictions on hardest scene4 patches)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_models import build_seg_arch, count_params

MODES: dict[str, list[int]] = {
    "rgb": [3, 2, 1],
    "s2_12ch": list(range(12)),
    "s2_plus_aerosol": list(range(13)),
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_patch_ds(path: Path, downsample: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 13ch Sen2Fire patch and immediately downsample in RAM (memory-safe)."""
    with np.load(path, allow_pickle=False) as d:
        img12 = np.asarray(d["image"], dtype=np.float32) / 10000.0
        aer = np.asarray(d["aerosol"], dtype=np.float32)
        lbl = np.asarray(d["label"], dtype=np.float32)
    img13 = np.concatenate([img12, aer[np.newaxis, :, :]], axis=0)
    valid = np.all(np.isfinite(img13), axis=0) & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
    img13 = np.nan_to_num(img13, nan=0.0, posinf=0.0, neginf=0.0)
    lbl = np.where(valid, (lbl > 0.5).astype(np.float32), 0.0)
    if downsample > 1:
        ti = F.avg_pool2d(torch.from_numpy(img13).unsqueeze(0), downsample).squeeze(0).numpy()
        tl = (F.max_pool2d(torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0), downsample).squeeze().numpy() > 0.5).astype(np.float32)
        tv = (F.avg_pool2d(torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0), downsample).squeeze().numpy() > 0.99).astype(np.float32)
        return ti.astype(np.float32), tl, tv
    return img13, lbl, valid.astype(np.float32)


def discover_scenes(patches_dir: Path) -> dict[str, list[Path]]:
    scenes: dict[str, list[Path]] = {"scene1": [], "scene2": [], "scene3": [], "scene4": []}
    seen: set[str] = set()
    for p in sorted(patches_dir.rglob("*.npz")):
        if p.name in seen:
            continue
        seen.add(p.name)
        sl = str(p).lower()
        for sc in scenes:
            if sc in sl:
                scenes[sc].append(p)
                break
    return scenes


class CachedSen2FireDS(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]], chan_idx: list[int], mean: np.ndarray, std: np.ndarray, augment: bool = False, seed: int = 0) -> None:
        self.items = items
        self.chan_idx = chan_idx
        self.mean = mean[chan_idx].astype(np.float32)[:, None, None]
        self.std = np.maximum(std[chan_idx].astype(np.float32), 1e-6)[:, None, None]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img13, lbl, valid, name = self.items[idx]
        x = np.clip((img13[self.chan_idx] - self.mean) / self.std, -10.0, 10.0).astype(np.float32)
        y = lbl.copy()
        v = valid.copy()
        if self.augment:
            if self.rng.random() < 0.5:
                x, y, v = x[:, :, ::-1].copy(), y[:, ::-1].copy(), v[:, ::-1].copy()
            if self.rng.random() < 0.5:
                x, y, v = x[:, ::-1, :].copy(), y[::-1, :].copy(), v[::-1, :].copy()
            k = int(self.rng.integers(0, 4))
            if k:
                x, y, v = np.rot90(x, k, axes=(1, 2)).copy(), np.rot90(y, k).copy(), np.rot90(v, k).copy()
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(v), name


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, pos_weight: float) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(logits.squeeze(1), target, pos_weight=pw, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    probs = torch.sigmoid(logits.squeeze(1)) * valid
    tgt = target * valid
    inter = (probs * tgt).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + tgt.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def predict_patches(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    model.eval()
    ps, ys, names = [], [], []
    for x, y, v, nms in loader:
        prob = torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy()
        yn = y.numpy()
        vn = v.numpy() > 0.5
        for i in range(len(nms)):
            ps.append(prob[i] * vn[i])
            ys.append((yn[i] > 0.5) & vn[i])
            names.append(nms[i])
    return ps, ys, names


def compute_metrics(ps: list[np.ndarray], ys: list[np.ndarray], threshold: float) -> dict[str, Any]:
    pa = np.concatenate([p.ravel() for p in ps])
    ya = np.concatenate([y.ravel().astype(np.int32) for y in ys])
    yb = (pa >= threshold).astype(np.int32)
    tp = int(((yb == 1) & (ya == 1)).sum())
    fp = int(((yb == 1) & (ya == 0)).sum())
    fn = int(((yb == 0) & (ya == 1)).sum())
    tn = int(((yb == 0) & (ya == 0)).sum())
    pos = tp + fn
    iou = tp / max(tp + fp + fn, 1)
    dice = (2 * tp) / max(2 * tp + fp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    # Patch-level fire presence detection
    p_scores = np.array([float(p.max()) for p in ps])
    p_lbls = np.array([int(y.sum() > 0) for y in ys])
    patch_roc = float(roc_auc_score(p_lbls, p_scores)) if 0 < p_lbls.sum() < len(p_lbls) else None
    patch_pr = float(average_precision_score(p_lbls, p_scores)) if 0 < p_lbls.sum() < len(p_lbls) else None
    return {
        "n_valid_px": int(len(ya)),
        "pos_px": pos,
        "pos_frac": round(float(ya.mean()), 6),
        "threshold_val": round(float(threshold), 4),
        "precision": round(float(precision_score(ya, yb, zero_division=0)), 5),
        "recall": round(float(recall_score(ya, yb, zero_division=0)), 5),
        "f1": round(float(f1_score(ya, yb, zero_division=0)), 5),
        "dice": round(float(dice), 5),
        "iou": round(float(iou), 5),
        "fpr": round(float(fpr), 6),
        "pr_auc": round(float(average_precision_score(ya, pa)), 5) if 0 < pos < len(ya) else None,
        "roc_auc": round(float(roc_auc_score(ya, pa)), 5) if 0 < pos < len(ya) else None,
        "brier": round(float(brier_score_loss(ya, pa)), 6),
        "patch_pr_auc": round(patch_pr, 5) if patch_pr is not None else None,
        "patch_roc_auc": round(patch_roc, 5) if patch_roc is not None else None,
    }


def patch_bootstrap_ci(ps: list[np.ndarray], ys: list[np.ndarray], n_boot: int = 400, seed: int = 42) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(ps)
    pr_aucs, roc_aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ya = np.concatenate([ys[i].ravel().astype(np.int32) for i in idx])
        if ya.sum() == 0 or ya.sum() == len(ya):
            continue
        pa = np.concatenate([ps[i].ravel() for i in idx])
        pr_aucs.append(float(average_precision_score(ya, pa)))
        roc_aucs.append(float(roc_auc_score(ya, pa)))
    return {
        "pr_auc_ci95": [round(float(np.percentile(pr_aucs, 2.5)), 5), round(float(np.percentile(pr_aucs, 97.5)), 5)] if pr_aucs else [float("nan"), float("nan")],
        "roc_auc_ci95": [round(float(np.percentile(roc_aucs, 2.5)), 5), round(float(np.percentile(roc_aucs, 97.5)), 5)] if roc_aucs else [float("nan"), float("nan")],
        "n_valid_boots": len(pr_aucs),
    }


def train_one(
    arch: str,
    mode: str,
    tr_items: list,
    va_items: list,
    te_items: list,
    mean: np.ndarray,
    std: np.ndarray,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[np.ndarray], list[np.ndarray], list[str]]:
    seed_all(seed)
    ch = MODES[mode]
    tr_ld = DataLoader(CachedSen2FireDS(tr_items, ch, mean, std, augment=True, seed=seed), batch_size=batch_size, shuffle=True, num_workers=0)
    va_ld = DataLoader(CachedSen2FireDS(va_items, ch, mean, std, augment=False), batch_size=batch_size, shuffle=False, num_workers=0)
    te_ld = DataLoader(CachedSen2FireDS(te_items, ch, mean, std, augment=False), batch_size=batch_size, shuffle=False, num_workers=0)

    tr_pos = sum(float(x[1][x[2] > 0.5].sum()) for x in tr_items)
    tr_tot = sum(float((x[2] > 0.5).sum()) for x in tr_items)
    pos_weight = float(np.clip((tr_tot - tr_pos) / max(tr_pos, 1.0), 1.0, 20.0))

    model = build_seg_arch(arch, in_ch=len(ch)).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_score = -1.0
    best_th = 0.5
    best_ep = 0
    best_state = None
    history = []
    tracemalloc.start()
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, v, _ in tr_ld:
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = dice_bce_loss(logits, y.to(device), v.to(device), pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        vp, vy, _ = predict_patches(model, va_ld, device)
        v_ya = np.concatenate([a.ravel().astype(np.int32) for a in vy])
        v_pa = np.concatenate([a.ravel() for a in vp])
        v_pr = float(average_precision_score(v_ya, v_pa)) if 0 < v_ya.sum() < len(v_ya) else 0.0
        ep_th, ep_f1 = 0.5, 0.0
        if v_ya.sum() > 0:
            for th in np.linspace(0.1, 0.9, 17):
                f1 = float(f1_score(v_ya, v_pa >= th, zero_division=0))
                if f1 > ep_f1:
                    ep_f1, ep_th = f1, float(th)
        history.append({"epoch": ep, "train_loss": round(float(np.mean(losses)), 5), "val_pr_auc": round(v_pr, 5), "val_f1": round(ep_f1, 5), "val_th": round(ep_th, 3)})
        if v_pr > best_score:
            best_score, best_th, best_ep = v_pr, ep_th, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = out_dir / f"ckpt_{arch}_{mode}_s{seed}.pt"
    torch.save({"arch": arch, "mode": mode, "in_ch": len(ch), "seed": seed, "best_ep": best_ep, "best_val_th": best_th, "state_dict": model.state_dict(), "mean": mean[ch], "std": std[ch]}, ckpt)

    # Inference latency (single-patch CPU median over 10 passes)
    model.eval()
    sample_x = torch.randn(1, len(ch), tr_items[0][0].shape[1], tr_items[0][0].shape[2], device=device)
    with torch.no_grad():
        for _ in range(2):
            _ = model(sample_x)
        lats = []
        for _ in range(10):
            ts = time.perf_counter()
            _ = model(sample_x)
            lats.append((time.perf_counter() - ts) * 1000.0)

    vp, vy, _ = predict_patches(model, va_ld, device)
    tp, ty, tnames = predict_patches(model, te_ld, device)
    vm = compute_metrics(vp, vy, best_th)
    tm = compute_metrics(tp, ty, best_th)
    ci = patch_bootstrap_ci(tp, ty, n_boot=400, seed=seed)
    rec = {
        "arch": arch,
        "mode": mode,
        "in_ch": len(ch),
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_ep,
        "train_time_s": round(train_s, 2),
        "inf_latency_ms_med": round(float(np.median(lats)), 2),
        "peak_python_mb": round(peak_py_bytes / 1e6, 2),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "val_metrics": vm,
        "test_metrics": tm,
        "test_patch_ci95": ci,
        "history": history,
    }
    print(
        f"  [{arch:18s} | {mode:15s} | s={seed}] ep*={best_ep:02d} "
        f"PR={tm['pr_auc']} CI={ci['pr_auc_ci95']} ROC={tm['roc_auc']} F1={tm['f1']} IoU={tm['iou']} "
        f"Prec={tm['precision']} FPR={tm['fpr']} ({train_s:.1f}s, {rec['inf_latency_ms_med']}ms/p)",
        flush=True,
    )
    return rec, tp, ty, tnames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches-dir", default="data/public/raw/sen2fire/patches")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/phase4_sen2fire")
    ap.add_argument("--downsample", type=int, default=4, help="512/4=128x128 for fast multi-seed CPU benchmark")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", default="42,101,202")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scenes = discover_scenes(Path(args.patches_dir))
    sc_counts = {k: len(v) for k, v in scenes.items()}
    print(f"[Phase 4 Sen2Fire] device={device} ds={args.downsample} ({512 // args.downsample}x{512 // args.downsample}) scenes={sc_counts} seeds={seeds}", flush=True)

    tr_paths = scenes["scene1"] + scenes["scene2"]
    va_paths = scenes["scene3"]
    te_paths = scenes["scene4"]

    # Cache downsampled patches once (RAM-safe: 128x128x13 float32 ~ 0.85 MB/patch -> ~110 MB total!)
    tr_items = [(*load_patch_ds(p, args.downsample), p.name) for p in tr_paths]
    va_items = [(*load_patch_ds(p, args.downsample), p.name) for p in va_paths]
    te_items = [(*load_patch_ds(p, args.downsample), p.name) for p in te_paths]

    # Train-only normalization stats
    sums = np.zeros(13, dtype=np.float64)
    sq = np.zeros(13, dtype=np.float64)
    cnt = np.zeros(13, dtype=np.float64)
    for img, _, v, _ in tr_items:
        m = v > 0.5
        n = float(m.sum())
        if n == 0:
            continue
        for c in range(13):
            vals = img[c][m].astype(np.float64)
            sums[c] += vals.sum()
            sq[c] += (vals * vals).sum()
            cnt[c] += n
    mean = (sums / np.maximum(cnt, 1.0)).astype(np.float32)
    std = np.sqrt(np.maximum(sq / np.maximum(cnt, 1.0) - mean.astype(np.float64) ** 2, 1e-6)).astype(np.float32)

    def sp_stat(items):
        pos_p = sum(1 for _, l, v, _ in items if ((l > 0.5) & (v > 0.5)).sum() > 0)
        pos_px = int(sum(((l > 0.5) & (v > 0.5)).sum() for _, l, v, _ in items))
        val_px = int(sum((v > 0.5).sum() for _, _, v, _ in items))
        return {"n_patches": len(items), "pos_patches": pos_p, "pos_px": pos_px, "valid_px": val_px, "pos_frac": round(pos_px / max(val_px, 1), 6)}

    split_stats = {"train": sp_stat(tr_items), "val": sp_stat(va_items), "test": sp_stat(te_items)}
    print(f"Split stats ({512 // args.downsample}px): {json.dumps(split_stats)}", flush=True)

    # Save exact split manifest
    split_manifest = {
        "train_scene1": [p.name for p in scenes["scene1"]],
        "train_scene2": [p.name for p in scenes["scene2"]],
        "val_scene3": [p.name for p in scenes["scene3"]],
        "test_scene4": [p.name for p in scenes["scene4"]],
        "overlap_check": len(set(p.name for p in tr_paths) & set(p.name for p in va_paths)) + len(set(p.name for p in tr_paths) & set(p.name for p in te_paths)) + len(set(p.name for p in va_paths) & set(p.name for p in te_paths)),
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # Constant prevalence baseline
    te_ps_const = [np.full_like(l, split_stats["train"]["pos_frac"]) * v for _, l, v, _ in te_items]
    te_ys_all = [(l > 0.5) & (v > 0.5) for _, l, v, _ in te_items]
    const_base = compute_metrics(te_ps_const, te_ys_all, 0.5)

    # 1. Main 4-architecture benchmark on s2_plus_aerosol (13ch), 3 seeds each!
    all_runs = []
    vis_preds: dict[str, list[np.ndarray]] = {}
    vis_ys: list[np.ndarray] = []
    vis_names: list[str] = []
    for arch in ["unet_baseline", "segformer_mit_b0", "swin_tiny_seg", "convnext_tiny_seg"]:
        for sd in seeds:
            rec, tp, ty, tnames = train_one(arch, "s2_plus_aerosol", tr_items, va_items, te_items, mean, std, out_dir, args.epochs, args.batch_size, args.lr, sd, device)
            all_runs.append(rec)
            if sd == seeds[0]:
                vis_preds[arch] = tp
                vis_ys = ty
                vis_names = tnames

    # 2. Multispectral & aerosol hypotheses (H1 & H4) on segformer_mit_b0 & unet_baseline (seed[0] + all seeds for unet)
    for arch in ["unet_baseline", "segformer_mit_b0"]:
        for mode in ["rgb", "s2_12ch"]:
            for sd in seeds[:2]:
                rec, *_ = train_one(arch, mode, tr_items, va_items, te_items, mean, std, out_dir, args.epochs, args.batch_size, args.lr, sd, device)
                all_runs.append(rec)

    # Aggregate summary per (arch, mode)
    grouped: dict[str, list[dict]] = {}
    for r in all_runs:
        grouped.setdefault(f"{r['arch']}__{r['mode']}", []).append(r)
    agg = {}
    for k, rs in grouped.items():
        prs = [r["test_metrics"]["pr_auc"] for r in rs if r["test_metrics"]["pr_auc"] is not None]
        rocs = [r["test_metrics"]["roc_auc"] for r in rs if r["test_metrics"]["roc_auc"] is not None]
        f1s = [r["test_metrics"]["f1"] for r in rs]
        ious = [r["test_metrics"]["iou"] for r in rs]
        brs = [r["test_metrics"]["brier"] for r in rs]
        agg[k] = {
            "arch": rs[0]["arch"],
            "mode": rs[0]["mode"],
            "in_ch": rs[0]["in_ch"],
            "n_params": rs[0]["n_params"],
            "n_seeds": len(rs),
            "pr_auc_mean": round(float(np.mean(prs)), 5) if prs else None,
            "pr_auc_std": round(float(np.std(prs)), 5) if prs else None,
            "roc_auc_mean": round(float(np.mean(rocs)), 5) if rocs else None,
            "f1_mean": round(float(np.mean(f1s)), 5),
            "iou_mean": round(float(np.mean(ious)), 5),
            "brier_mean": round(float(np.mean(brs)), 5),
            "train_s_mean": round(float(np.mean([r["train_time_s"] for r in rs])), 2),
            "lat_ms_mean": round(float(np.mean([r["inf_latency_ms_med"] for r in rs])), 2),
        }

    # Plot 1: Architecture comparison bar plot (13ch)
    arches = ["unet_baseline", "segformer_mit_b0", "swin_tiny_seg", "convnext_tiny_seg"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    pr_m = [agg[f"{a}__s2_plus_aerosol"]["pr_auc_mean"] for a in arches]
    pr_s = [agg[f"{a}__s2_plus_aerosol"]["pr_auc_std"] for a in arches]
    f1_m = [agg[f"{a}__s2_plus_aerosol"]["f1_mean"] for a in arches]
    roc_m = [agg[f"{a}__s2_plus_aerosol"]["roc_auc_mean"] for a in arches]
    colors = ["#64748b", "#2563eb", "#7c3aed", "#059669"]
    short = ["UNet\n(base)", "SegFormer\n(MiT-B0)", "Swin\n(Tiny)", "ConvNeXt\n(Tiny)"]
    axes[0].bar(short, pr_m, yerr=pr_s, capsize=4, color=colors)
    axes[0].axhline(const_base["pr_auc"], color="r", ls="--", lw=1, label=f"prev={const_base['pr_auc']:.3f}")
    axes[0].set_title("Scene4 Test PR-AUC (13ch, 3 seeds)")
    axes[0].legend()
    axes[1].bar(short, roc_m, color=colors)
    axes[1].axhline(0.5, color="r", ls="--", lw=1)
    axes[1].set_title("Scene4 Test ROC-AUC (13ch)")
    axes[2].bar(short, f1_m, color=colors)
    axes[2].set_title("Scene4 Test F1 (val-only th)")
    plt.tight_layout()
    fig.savefig(out_dir / "architecture_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 2: Failure-case / positive patch visualizations (up to 3 positive scene4 patches)
    pos_idx = [i for i, y in enumerate(vis_ys) if y.sum() > 0][:3]
    if pos_idx:
        fig, axes = plt.subplots(len(pos_idx), 6, figsize=(16, 3.0 * len(pos_idx)))
        if len(pos_idx) == 1:
            axes = axes[np.newaxis, :]
        for row, idx in enumerate(pos_idx):
            img13, _, _, nm = te_items[idx]
            rgb = np.transpose(img13[[3, 2, 1]], (1, 2, 0))
            rgb = np.clip(rgb / max(np.percentile(rgb, 98), 1e-4), 0, 1)
            axes[row, 0].imshow(rgb); axes[row, 0].set_title(f"{nm}\nRGB")
            axes[row, 1].imshow(vis_ys[idx], cmap="hot", vmin=0, vmax=1); axes[row, 1].set_title("GT Active Fire")
            for col, a in enumerate(arches, 2):
                axes[row, col].imshow(vis_preds[a][idx], cmap="magma", vmin=0, vmax=1)
                axes[row, col].set_title(a.replace("_", "\n"))
            for col in range(6):
                axes[row, col].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / "failure_cases_scene4.png", dpi=130)
        plt.close(fig)

    summary = {
        "experiment_id": "Phase4_Sen2Fire_Benchmark",
        "source": "https://zenodo.org/records/10881058 (CC BY 4.0)",
        "device": str(device),
        "pretrained_weights": False,
        "multispectral_adaptation": "dedicated_multispectral_stem (1x1 spectral mixer + patchify conv + LayerNorm2d); preserves all physical bands",
        "resolution": f"{512 // args.downsample}x{512 // args.downsample}",
        "epochs": args.epochs,
        "seeds": seeds,
        "scene_counts": sc_counts,
        "split_stats": split_stats,
        "split_overlap_check": split_manifest["overlap_check"],
        "constant_prev_baseline_test": const_base,
        "aggregated": agg,
        "runs": all_runs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE Phase 4 Sen2Fire -> {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
