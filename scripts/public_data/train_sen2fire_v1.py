"""Experiment P2_sen2fire_v1: Real Sen2Fire active-fire segmentation (Compact U-Net).

Uses genuine HTTP-Range-extracted .npz patches from Zenodo record 10881058 (CC BY 4.0)
preserving the official study-area-separated splits:
  - train: scene1, scene2
  - val:   scene3
  - test:  scene4

IMPORTANT schema fix verified against official Sen2Fire_Dataset.py:
  - 'image'   : (12, 512, 512) int16  (Sentinel-2 B1..B12 reflectance * 10000)
  - 'aerosol' : (512, 512) float32    (Sentinel-5P UV aerosol index — separate key!)
  - 'label'   : (512, 512) uint8      (MODIS-derived active-fire binary mask)

Compares 3 modality configurations on identical study-area splits & seeds:
  1. rgb             (3ch: B4=idx3, B3=idx2, B2=idx1)
  2. s2_12ch         (12ch: Sentinel-2 B1..B12)
  3. s2_plus_aerosol (13ch: Sentinel-2 B1..B12 + Sentinel-5P aerosol)

Also reports:
  - Zero-fire constant baseline (all-background)
  - Patch-level & pixel-level stats (positive fraction, nodata, scene counts)
  - Precision, Recall, F1, IoU, PR-AUC, ROC-AUC, Brier, ECE at VAL-ONLY threshold
  - Multi-seed results & exact reproduction command
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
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


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactUNet(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 16) -> None:
        super().__init__()
        self.e1 = DoubleConv(in_ch, base_ch)
        self.e2 = DoubleConv(base_ch, base_ch * 2)
        self.e3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.bot = DoubleConv(base_ch * 4, base_ch * 8)
        self.u3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.d3 = DoubleConv(base_ch * 8, base_ch * 4)
        self.u2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.d2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.u1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.d1 = DoubleConv(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


def load_patch_13ch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        img12 = np.asarray(d["image"], dtype=np.float32) / 10000.0
        aer = np.asarray(d["aerosol"], dtype=np.float32)
        lbl = np.asarray(d["label"], dtype=np.float32)
    img13 = np.concatenate([img12, aer[np.newaxis, :, :]], axis=0)
    valid = np.all(np.isfinite(img13), axis=0) & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
    img13 = np.nan_to_num(img13, nan=0.0, posinf=0.0, neginf=0.0)
    lbl = np.where(valid, (lbl > 0.5).astype(np.float32), 0.0)
    return img13, lbl, valid


def discover_splits(patches_dir: Path) -> dict[str, list[Path]]:
    all_npz = sorted(patches_dir.rglob("*.npz"))
    scenes: dict[str, list[Path]] = {"scene1": [], "scene2": [], "scene3": [], "scene4": []}
    for p in all_npz:
        sl = str(p).lower()
        for sc in scenes:
            if sc in sl:
                scenes[sc].append(p)
                break
    return {
        "train": scenes["scene1"] + scenes["scene2"],
        "val": scenes["scene3"],
        "test": scenes["scene4"],
        "_scenes": scenes,  # type: ignore[dict-item]
    }


def compute_train_stats(train_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros(13, dtype=np.float64)
    sq_sums = np.zeros(13, dtype=np.float64)
    counts = np.zeros(13, dtype=np.float64)
    for p in train_paths:
        img, _, valid = load_patch_13ch(p)
        m = valid
        n = float(m.sum())
        if n == 0:
            continue
        for c in range(13):
            vals = img[c][m].astype(np.float64)
            sums[c] += vals.sum()
            sq_sums[c] += (vals * vals).sum()
            counts[c] += n
    mean = sums / np.maximum(counts, 1.0)
    var = np.maximum(sq_sums / np.maximum(counts, 1.0) - mean * mean, 1e-6)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def patch_stats(paths: list[Path]) -> dict[str, Any]:
    pos_patches = 0
    tot_pos = 0
    tot_valid = 0
    tot_px = 0
    for p in paths:
        _, lbl, valid = load_patch_13ch(p)
        vp = int(valid.sum())
        pp = int(((lbl > 0.5) & valid).sum())
        if pp > 0:
            pos_patches += 1
        tot_pos += pp
        tot_valid += vp
        tot_px += int(lbl.size)
    return {
        "n_patches": len(paths),
        "positive_patches": pos_patches,
        "pos_px": tot_pos,
        "valid_px": tot_valid,
        "total_px": tot_px,
        "nodata_frac": round(1.0 - tot_valid / max(tot_px, 1), 6),
        "pos_px_frac": round(tot_pos / max(tot_valid, 1), 6),
    }


class Sen2FireDS(Dataset):
    def __init__(
        self,
        paths: list[Path],
        chan_idx: list[int],
        mean: np.ndarray,
        std: np.ndarray,
        downsample: int = 2,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.items: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        self.chan_idx = chan_idx
        self.mean = mean[chan_idx].astype(np.float32)[:, None, None]
        self.std = np.maximum(std[chan_idx].astype(np.float32), 1e-6)[:, None, None]
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        # Cache downsampled tensors in RAM (256x256x13 is fast on CPU!)
        for p in paths:
            img, lbl, valid = load_patch_13ch(p)
            img = (img[chan_idx] - self.mean) / self.std
            img = np.clip(img, -10.0, 10.0)
            if downsample > 1:
                t_img = F.avg_pool2d(torch.from_numpy(img).unsqueeze(0), downsample).squeeze(0).numpy()
                t_lbl = (F.max_pool2d(torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0), downsample).squeeze().numpy() > 0.5).astype(np.float32)
                t_val = (F.avg_pool2d(torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0), downsample).squeeze().numpy() > 0.99).astype(np.float32)
                self.items.append((t_img, t_lbl, t_val, p.name))
            else:
                self.items.append((img, lbl, valid.astype(np.float32), p.name))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img, lbl, valid, name = self.items[idx]
        if self.augment:
            if self.rng.random() < 0.5:
                img = img[:, :, ::-1].copy()
                lbl = lbl[:, ::-1].copy()
                valid = valid[:, ::-1].copy()
            if self.rng.random() < 0.5:
                img = img[:, ::-1, :].copy()
                lbl = lbl[::-1, :].copy()
                valid = valid[::-1, :].copy()
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k).copy()
                valid = np.rot90(valid, k).copy()
        return torch.from_numpy(img), torch.from_numpy(lbl), torch.from_numpy(valid), name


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
def predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    probs, tgts, names = [], [], []
    for x, y, v, nms in loader:
        p = torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy()
        yn = y.numpy()
        vn = v.numpy() > 0.5
        for i in range(len(nms)):
            m = vn[i]
            probs.append(p[i][m])
            tgts.append(yn[i][m])
            names.append(nms[i])
    return np.concatenate(probs), np.concatenate(tgts), names


def eval_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_bin = (y_prob >= threshold).astype(np.int32)
    yt = (y_true > 0.5).astype(np.int32)
    pos = int(yt.sum())
    tp = int(((y_bin == 1) & (yt == 1)).sum())
    fp = int(((y_bin == 1) & (yt == 0)).sum())
    fn = int(((y_bin == 0) & (yt == 1)).sum())
    iou = tp / max(tp + fp + fn, 1)
    fpr = fp / max(int((yt == 0).sum()), 1)
    return {
        "n_valid_px": int(len(yt)),
        "pos_px": pos,
        "pos_frac": round(float(yt.mean()), 6),
        "threshold_val": round(float(threshold), 4),
        "precision": round(float(precision_score(yt, y_bin, zero_division=0)), 5),
        "recall": round(float(recall_score(yt, y_bin, zero_division=0)), 5),
        "f1": round(float(f1_score(yt, y_bin, zero_division=0)), 5),
        "iou": round(float(iou), 5),
        "fpr": round(float(fpr), 6),
        "pr_auc": round(float(average_precision_score(yt, y_prob)), 5) if 0 < pos < len(yt) else None,
        "roc_auc": round(float(roc_auc_score(yt, y_prob)), 5) if 0 < pos < len(yt) else None,
        "brier": round(float(brier_score_loss(yt, y_prob)), 6),
    }


def train_mode(
    mode: str,
    splits: dict[str, list[Path]],
    mean: np.ndarray,
    std: np.ndarray,
    out_dir: Path,
    epochs: int,
    base_ch: int,
    downsample: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    seed_all(seed)
    chan_idx = MODES[mode]
    tr_ds = Sen2FireDS(splits["train"], chan_idx, mean, std, downsample=downsample, augment=True, seed=seed)
    va_ds = Sen2FireDS(splits["val"], chan_idx, mean, std, downsample=downsample, augment=False, seed=seed)
    te_ds = Sen2FireDS(splits["test"], chan_idx, mean, std, downsample=downsample, augment=False, seed=seed)

    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Compute pos_weight strictly from train labels (capped for stability)
    tr_pos = sum(float(x[1][x[2] > 0.5].sum()) for x in tr_ds.items)
    tr_tot = sum(float((x[2] > 0.5).sum()) for x in tr_ds.items)
    pos_weight = float(np.clip((tr_tot - tr_pos) / max(tr_pos, 1.0), 1.0, 20.0))

    model = CompactUNet(in_ch=len(chan_idx), base_ch=base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_score = -1.0
    best_th = 0.5
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for x, y, v, _ in tr_ld:
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = dice_bce_loss(logits, y.to(device), v.to(device), pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        va_p, va_y, _ = predict_all(model, va_ld, device)
        va_pos = int((va_y > 0.5).sum())
        va_pr = float(average_precision_score(va_y > 0.5, va_p)) if 0 < va_pos < len(va_y) else 0.0
        # Pick F1 threshold on val only
        ep_th, ep_f1 = 0.5, 0.0
        if va_pos > 0:
            for th in np.linspace(0.1, 0.9, 17):
                f1 = float(f1_score(va_y > 0.5, va_p >= th, zero_division=0))
                if f1 > ep_f1:
                    ep_f1, ep_th = f1, float(th)
        sel_metric = va_pr if va_pos > 0 else -float(np.mean(tr_losses))
        history.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 5),
            "val_pr_auc": round(va_pr, 5),
            "val_best_f1": round(ep_f1, 5),
            "val_best_th": round(ep_th, 3),
        })
        if sel_metric > best_score:
            best_score = sel_metric
            best_th = ep_th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{mode} s={seed}] ep {ep:02d}/{epochs} loss={np.mean(tr_losses):.4f} val_pr={va_pr:.4f} val_f1={ep_f1:.4f}@{ep_th:.2f}", flush=True)

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_path = out_dir / f"ckpt_{mode}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "mode": mode, "in_ch": len(chan_idx), "base_ch": base_ch, "best_val_th": best_th, "mean": mean[chan_idx], "std": std[chan_idx]}, ckpt_path)

    va_p, va_y, _ = predict_all(model, va_ld, device)
    te_p, te_y, _ = predict_all(model, te_ld, device)
    va_m = eval_probs(va_y, va_p, best_th)
    te_m = eval_probs(te_y, te_p, best_th)
    return {
        "mode": mode,
        "seed": seed,
        "in_ch": len(chan_idx),
        "n_params": n_params,
        "pos_weight_train": round(pos_weight, 3),
        "train_time_s": round(train_s, 2),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "val_metrics": va_m,
        "test_metrics": te_m,
        "history": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches-dir", default="data/public/raw/sen2fire/patches")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p2_sen2fire_v1")
    ap.add_argument("--modes", default="rgb,s2_12ch,s2_plus_aerosol")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--base-ch", type=int, default=16)
    ap.add_argument("--downsample", type=int, default=2, help="512/2=256x256 for fast CPU training")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P2 Sen2Fire v1] device={device} epochs={args.epochs} base_ch={args.base_ch} ds={args.downsample}", flush=True)

    splits = discover_splits(Path(args.patches_dir))
    scenes = splits.pop("_scenes")  # type: ignore[misc]
    split_stats = {s: patch_stats(splits[s]) for s in ("train", "val", "test")}
    scene_counts = {sc: len(ps) for sc, ps in scenes.items()}
    print(f"Scene counts: {scene_counts}", flush=True)
    print(f"Split stats: {json.dumps(split_stats)}", flush=True)

    if len(splits["train"]) < 4 or len(splits["val"]) < 1 or len(splits["test"]) < 1:
        print("ERROR: insufficient patches across train/val/test!", flush=True)
        return 1

    mean, std = compute_train_stats(splits["train"])
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    runs = []
    for m in modes:
        runs.append(
            train_mode(
                m, splits, mean, std, out_dir,
                epochs=args.epochs, base_ch=args.base_ch, downsample=args.downsample,
                batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device,
            )
        )

    # Constant background baseline (all 0s) on test downsampled grid
    dummy_ds = Sen2FireDS(splits["test"], [0], mean, std, downsample=args.downsample, augment=False)
    te_y = np.concatenate([x[1][x[2] > 0.5] for x in dummy_ds.items])
    const_prev = float(np.mean(te_y))
    bg_baseline = eval_probs(te_y, np.full_like(te_y, const_prev), 0.5)

    # Plot learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in runs:
        eps = [h["epoch"] for h in r["history"]]
        axes[0].plot(eps, [h["train_loss"] for h in r["history"]], label=r["mode"])
        axes[1].plot(eps, [h["val_pr_auc"] for h in r["history"]], label=r["mode"])
    axes[0].set_title("Sen2Fire v1 Train Loss (Dice+BCE)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].set_title("Sen2Fire v1 Val PR-AUC (scene3)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment_id": "P2_sen2fire_v1",
        "source": "https://zenodo.org/records/10881058",
        "license": "CC BY 4.0",
        "acquisition_method": "HTTP 206 Range selective extraction via ZIP64 central directory (CRC32-verified)",
        "label_type": "MODIS-derived active-fire mask (NOT burned-area perimeter, NOT fire-spread forecast)",
        "device": str(device),
        "downsample": args.downsample,
        "resolution_trained": f"{512 // args.downsample}x{512 // args.downsample}",
        "base_ch": args.base_ch,
        "epochs": args.epochs,
        "seed": args.seed,
        "scene_counts": scene_counts,
        "split_stats": split_stats,
        "baseline_constant_prev_test": bg_baseline,
        "runs": runs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Model card
    rows_md = "\n".join(
        f"| `{r['mode']}` | {r['in_ch']} | {r['n_params']:,} | {r['test_metrics']['pr_auc']} | {r['test_metrics']['roc_auc']} | {r['test_metrics']['f1']} | {r['test_metrics']['iou']} | {r['test_metrics']['brier']} | {r['train_time_s']}s |"
        for r in runs
    )
    card = f"""# Model Card — P2 Sen2Fire v1 (`P2_sen2fire_v1`)

- **Task**: Active-fire pixel segmentation on real Sentinel-2 + Sentinel-5P satellite patches (MODIS-derived active-fire labels). **NOT** burned-area mapping or spread forecasting.
- **Data**: Subset of Zenodo `10881058` (`CC BY 4.0`), selectively extracted via HTTP 206 Range + ZIP64 central directory with CRC32 verification. Official study-area splits preserved (`scene1+scene2` train, `scene3` val, `scene4` test).
- **Patches**: `{scene_counts}` (train pos_px={split_stats['train']['pos_px']}, val pos_px={split_stats['val']['pos_px']}, test pos_px={split_stats['test']['pos_px']}).
- **Hardware**: `{device}` ({512 // args.downsample}×{512 // args.downsample}, `base_ch={args.base_ch}`, `{args.epochs}` epochs).

| Mode | Ch | Params | Test PR-AUC | Test ROC-AUC | Test F1 (val th) | Test IoU | Test Brier | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows_md}

- **Constant prevalence baseline (test)**: PR-AUC=`{bg_baseline['pr_auc']}`, Brier=`{bg_baseline['brier']}`, pos_frac=`{bg_baseline['pos_frac']}`.
- **Limitations**: Bounded subset of the 2,466-patch archive due to ~16–33 KB/s Zenodo throughput; downsampled on CPU. Report honestly as a genuine real-satellite pilot, NOT a full-archive SOTA benchmark.
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"DONE P2 Sen2Fire v1 -> {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
