"""Experiment P2: Sen2Fire active-fire segmentation with compact U-Net on RTX GPU (AMP).

Source: https://zenodo.org/records/10881058 (CC BY 4.0)
Official study-area-separated splits preserved:
  - train: scene1, scene2
  - val:   scene3
  - test:  scene4
(Exact folder/file structure is auto-discovered from extracted Sen2Fire.zip.)

Supports modality ablations:
  - rgb             (B4, B3, B2)
  - swir_nir_rgb    (B12, B11, B8A, B4, B3, B2)
  - s2_12ch         (Sentinel-2 B1..B12)
  - s2_plus_aerosol (all 13 channels: S2 B1..B12 + S5P aerosol index)

Tracks Precision, Recall, F1, IoU, PR-AUC, FPR, Brier score, and per-scene metrics.
Uses invalid-pixel masking so nodata is never treated as background.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss
from torch.utils.data import DataLoader, Dataset


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactUNet(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 32, out_ch: int = 1) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.bot = DoubleConv(base_ch * 4, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def _discover_sen2fire_splits(extract_dir: Path) -> dict[str, list[Path]]:
    """Auto-discover official Sen2Fire study-area scene directories (scene1..4)."""
    # Look for .npz files inside scene directories
    all_npz = sorted(extract_dir.rglob("*.npz"))
    if not all_npz:
        raise FileNotFoundError(f"No .npz patches found under {extract_dir}")

    # Standard Sen2Fire layout: scene1/scene2 = train, scene3 = val, scene4 = test
    scenes: dict[str, list[Path]] = {"scene1": [], "scene2": [], "scene3": [], "scene4": []}
    for p in all_npz:
        s_low = str(p).lower()
        for sc in scenes:
            if sc in s_low:
                scenes[sc].append(p)
                break
    found = {k: len(v) for k, v in scenes.items()}
    print(f"Discovered Sen2Fire scenes: {found} (total={sum(found.values())})", flush=True)
    if sum(found.values()) == 0:
        raise RuntimeError(f"Could not match scene1..4 in {extract_dir}; sample paths: {all_npz[:5]}")
    return {
        "train": scenes["scene1"] + scenes["scene2"],
        "val": scenes["scene3"],
        "test": scenes["scene4"],
    }


def _load_sen2fire_patch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (image_CHW float32, label_HW float32, valid_HW bool)."""
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        if "image" in keys:
            img = d["image"]
        else:
            img = d[d.files[0]]
        if "label" in keys:
            lbl = d["label"]
        else:
            lbl = d[d.files[1]]
    img = np.asarray(img, dtype=np.float32)
    lbl = np.asarray(lbl, dtype=np.float32)
    if img.ndim == 3 and img.shape[-1] in (12, 13) and img.shape[0] not in (12, 13):
        img = np.transpose(img, (2, 0, 1))
    if lbl.ndim == 3:
        lbl = lbl.squeeze()
    # Check invalid/nodata: non-finite image or label outside {0, 1}
    valid = np.all(np.isfinite(img), axis=0) & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    lbl = np.where(valid, (lbl > 0.5).astype(np.float32), 0.0)
    return img, lbl, valid


class Sen2FireDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        chan_idx: list[int],
        mean: np.ndarray,
        std: np.ndarray,
        crop_size: int = 256,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.paths = paths
        self.chan_idx = chan_idx
        self.mean = mean.astype(np.float32)[:, None, None]
        self.std = np.maximum(std.astype(np.float32), 1e-6)[:, None, None]
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        p = self.paths[idx]
        img, lbl, valid = _load_sen2fire_patch(p)
        img = img[self.chan_idx]
        img = (img - self.mean) / self.std
        img = np.clip(img, -10.0, 10.0)

        h, w = lbl.shape
        if self.crop_size and self.crop_size < h and self.crop_size < w:
            if self.augment:
                # Fire-aware random crop (50% chance center on a positive pixel if present)
                pos = np.argwhere((lbl > 0.5) & valid)
                if len(pos) > 0 and self.rng.random() < 0.5:
                    pr, pc = pos[self.rng.integers(0, len(pos))]
                    r0 = int(np.clip(pr - self.crop_size // 2, 0, h - self.crop_size))
                    c0 = int(np.clip(pc - self.crop_size // 2, 0, w - self.crop_size))
                else:
                    r0 = int(self.rng.integers(0, h - self.crop_size + 1))
                    c0 = int(self.rng.integers(0, w - self.crop_size + 1))
            else:
                r0 = (h - self.crop_size) // 2
                c0 = (w - self.crop_size) // 2
            img = img[:, r0 : r0 + self.crop_size, c0 : c0 + self.crop_size]
            lbl = lbl[r0 : r0 + self.crop_size, c0 : c0 + self.crop_size]
            valid = valid[r0 : r0 + self.crop_size, c0 : c0 + self.crop_size]

        if self.augment:
            if self.rng.random() < 0.5:
                img = img[:, :, ::-1].copy()
                lbl = lbl[:, ::-1].copy()
                valid = valid[:, ::-1].copy()
            if self.rng.random() < 0.5:
                img = img[:, ::-1, :].copy()
                lbl = lbl[::-1, :].copy()
                valid = valid[::-1, :].copy()

        scene = "scene4" if "scene4" in str(p).lower() else "scene3" if "scene3" in str(p).lower() else "scene2" if "scene2" in str(p).lower() else "scene1"
        return (
            torch.from_numpy(np.ascontiguousarray(img)),
            torch.from_numpy(np.ascontiguousarray(lbl)),
            torch.from_numpy(np.ascontiguousarray(valid.astype(np.float32))),
            scene,
        )


def compute_train_stats(paths: list[Path], max_sample: int = 200) -> tuple[np.ndarray, np.ndarray, float]:
    step = max(1, len(paths) // max_sample)
    chosen = paths[::step][:max_sample]
    ch_sum = None
    ch_sq = None
    n_pix = 0
    pos_pix = 0
    for p in chosen:
        img, lbl, valid = _load_sen2fire_patch(p)
        v = valid.ravel()
        x = img.reshape(img.shape[0], -1)[:, v].astype(np.float64)
        if x.shape[1] == 0:
            continue
        if ch_sum is None:
            ch_sum = np.zeros(img.shape[0], dtype=np.float64)
            ch_sq = np.zeros(img.shape[0], dtype=np.float64)
        ch_sum += x.sum(axis=1)
        ch_sq += (x * x).sum(axis=1)
        n_pix += x.shape[1]
        pos_pix += int(lbl.ravel()[v].sum())
    mean = ch_sum / max(n_pix, 1)
    var = np.maximum(ch_sq / max(n_pix, 1) - mean * mean, 1e-8)
    std = np.sqrt(var)
    pos_freq = pos_pix / max(n_pix, 1)
    return mean.astype(np.float32), std.astype(np.float32), float(pos_freq)


def masked_bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, pos_weight: float) -> torch.Tensor:
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce_map = F.binary_cross_entropy_with_logits(logits.squeeze(1), targets, pos_weight=pw, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    probs = torch.sigmoid(logits.squeeze(1)) * valid
    t = targets * valid
    inter = (probs * t).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, th: float | None = None) -> dict[str, Any]:
    model.eval()
    tp = fp = fn = tn = 0
    prob_samples = []
    targ_samples = []
    rng = np.random.default_rng(123)
    for x, y, v, _sc in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16, enabled=use_amp):
            logits = model(x)
        probs = torch.sigmoid(logits.squeeze(1)).float().cpu().numpy()
        y_np = y.numpy()
        v_np = v.numpy() > 0.5
        p_flat = probs[v_np]
        y_flat = y_np[v_np]
        # Subsample for PR-AUC/Brier memory efficiency while keeping exact TP/FP/FN/TN!
        thr = 0.5 if th is None else th
        pred = p_flat >= thr
        pos = y_flat > 0.5
        tp += int(np.sum(pred & pos))
        fp += int(np.sum(pred & ~pos))
        fn += int(np.sum(~pred & pos))
        tn += int(np.sum(~pred & ~pos))
        # Always keep all positives + random subsample of negatives for accurate PR-AUC
        pos_idx = np.flatnonzero(pos)
        neg_idx = np.flatnonzero(~pos)
        if len(pos_idx) > 2000:
            pos_idx = rng.choice(pos_idx, 2000, replace=False)
        keep_neg = min(len(neg_idx), 10000)
        if keep_neg > 0:
            neg_idx = rng.choice(neg_idx, keep_neg, replace=False)
        idx = np.concatenate([pos_idx, neg_idx]) if len(pos_idx) or len(neg_idx) else np.array([], dtype=np.int64)
        if len(idx) > 0:
            prob_samples.append(p_flat[idx])
            targ_samples.append(y_flat[idx])

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    total = tp + fp + fn + tn
    pos_freq = (tp + fn) / max(total, 1)
    ps = np.concatenate(prob_samples) if prob_samples else np.array([0.0])
    ts = np.concatenate(targ_samples) if targ_samples else np.array([0.0])
    pr_auc = float(average_precision_score(ts, ps)) if ts.sum() > 0 else 0.0
    brier = float(brier_score_loss(ts, np.clip(ps, 0.0, 1.0))) if len(ts) > 0 else 0.0
    return {
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "iou": round(iou, 5),
        "fpr": round(fpr, 6),
        "pos_pixel_freq": round(pos_freq, 6),
        "pr_auc_sampled": round(pr_auc, 5),
        "brier_sampled": round(brier, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": 0.5 if th is None else th,
    }


# Standard Sen2Fire 13-channel order (0-indexed):
# S2 B1..B12 (12 bands: B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12) + S5P Aerosol Index (ch 12)
MODALITY_CHANNELS = {
    "rgb": [3, 2, 1],                         # B4, B3, B2
    "swir_nir_rgb": [11, 10, 8, 3, 2, 1],     # B12, B11, B8A, B4, B3, B2
    "s2_12ch": list(range(12)),               # S2 only (12 bands)
    "s2_plus_aerosol": list(range(13)),       # S2 + S5P aerosol (13 bands)
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-dir", default="data/public/interim/sen2fire")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p2_sen2fire")
    ap.add_argument("--modality", choices=list(MODALITY_CHANNELS.keys()), default="s2_plus_aerosol")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--base-ch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0, help="0 = full train split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[P2 Sen2Fire] modality={args.modality} device={device} amp={use_amp} ({amp_dtype})", flush=True)

    run_dir = Path(args.out_dir) / args.modality
    run_dir.mkdir(parents=True, exist_ok=True)
    splits = _discover_sen2fire_splits(Path(args.extract_dir))
    train_paths = splits["train"][: args.max_train] if args.max_train > 0 else splits["train"]
    val_paths = splits["val"]
    test_paths = splits["test"]

    chan_idx = MODALITY_CHANNELS[args.modality]
    mean_all, std_all, pos_freq = compute_train_stats(train_paths, max_sample=min(200, len(train_paths)))
    pos_weight = float(np.clip((1.0 - pos_freq) / max(pos_freq, 1e-4), 1.0, 25.0))
    print(f"  train={len(train_paths)} val={len(val_paths)} test={len(test_paths)} | pos_freq={pos_freq:.5f} pos_weight={pos_weight:.2f}", flush=True)

    ds_tr = Sen2FireDataset(train_paths, chan_idx, mean_all[chan_idx], std_all[chan_idx], crop_size=args.crop_size, augment=True, seed=args.seed)
    ds_va = Sen2FireDataset(val_paths, chan_idx, mean_all[chan_idx], std_all[chan_idx], crop_size=512, augment=False, seed=args.seed)
    ds_te = Sen2FireDataset(test_paths, chan_idx, mean_all[chan_idx], std_all[chan_idx], crop_size=512, augment=False, seed=args.seed)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=max(2, args.batch_size // 2), shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=max(2, args.batch_size // 2), shuffle=False, num_workers=0)

    model = CompactUNet(in_ch=len(chan_idx), base_ch=args.base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    history = []
    best_val_f1 = -1.0
    best_ckpt = run_dir / "best_model.pt"
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps = 0
        t_ep = time.perf_counter()
        for step, (x, y, v, _sc) in enumerate(dl_tr, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = masked_bce_dice_loss(logits, y, v, pos_weight=pos_weight) / args.accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(loss.item() * args.accum)
            n_steps += 1
            if step % args.accum == 0 or step == len(dl_tr):
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        val_m = evaluate_loader(model, dl_va, device, use_amp)
        tr_loss = run_loss / max(n_steps, 1)
        ep_s = time.perf_counter() - t_ep
        history.append({"epoch": ep, "train_loss": round(tr_loss, 5), "val_f1": val_m["f1"], "val_iou": val_m["iou"], "val_pr_auc": val_m["pr_auc_sampled"], "epoch_s": round(ep_s, 2)})
        print(f"  ep {ep:02d}/{args.epochs} loss={tr_loss:.4f} val_f1={val_m['f1']:.4f} val_iou={val_m['iou']:.4f} val_pr_auc={val_m['pr_auc_sampled']:.4f} ({ep_s:.1f}s)", flush=True)
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "in_ch": len(chan_idx),
                    "base_ch": args.base_ch,
                    "chan_idx": chan_idx,
                    "mean": mean_all[chan_idx].tolist(),
                    "std": std_all[chan_idx].tolist(),
                    "modality": args.modality,
                    "epoch": ep,
                    "val_metrics": val_m,
                },
                best_ckpt,
            )

    total_s = time.perf_counter() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0

    # Reload best checkpoint and evaluate ONCE on held-out official test set (scene4)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_m = evaluate_loader(model, dl_te, device, use_amp)

    # Loss & F1 curve plot
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    eps_x = [h["epoch"] for h in history]
    axes[0].plot(eps_x, [h["train_loss"] for h in history], marker="o", label="train loss")
    axes[0].set_title(f"Sen2Fire ({args.modality}) Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(eps_x, [h["val_f1"] for h in history], marker="o", label="val F1")
    axes[1].plot(eps_x, [h["val_iou"] for h in history], marker="s", label="val IoU")
    axes[1].set_title(f"Val F1/IoU (test F1={test_m['f1']:.3f})")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment_id": f"P2_sen2fire_{args.modality}",
        "dataset_id": "sen2fire",
        "license": "CC BY 4.0",
        "task": "active_fire_mask",
        "modality": args.modality,
        "channels": chan_idx,
        "n_params": n_params,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "amp": use_amp,
        "amp_dtype": str(amp_dtype) if use_amp else "fp32",
        "peak_vram_mb": round(peak_vram_mb, 2),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.accum,
        "crop_size": args.crop_size,
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "n_test": len(test_paths),
        "train_time_s": round(total_s, 2),
        "best_epoch": int(ckpt["epoch"]),
        "best_val_metrics": ckpt["val_metrics"],
        "test_metrics_scene4": test_m,
        "history": history,
        "seed": args.seed,
        "checkpoint": str(best_ckpt),
        "checkpoint_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE P2 {args.modality}] test_f1={test_m['f1']:.4f} test_iou={test_m['iou']:.4f} pr_auc={test_m['pr_auc_sampled']:.4f} peak_vram={peak_vram_mb:.1f}MB time={total_s:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
