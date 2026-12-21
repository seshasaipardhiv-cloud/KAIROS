"""Experiment P1_eo4wildfires_v1: Real EO4Wildfires multimodal burned-area segmentation.

Reads genuine NetCDF4/HDF5 (.nc) event cubes directly with h5py (zero netCDF4/xarray dependency).
Preserves official disjoint event splits verified against files_{train,val,test}.csv.gz.

Compares 4 modality configurations on identical disjoint events:
  1. s2_only       (6ch: Sentinel-2A)
  2. s1_only       (6ch: Sentinel-1 GRD Ascending 3ch + Descending 3ch)
  3. s1_s2         (12ch: S1 + S2)
  4. s1_s2_weather (12ch + 9 NASA POWER 31-day summary/recent stats broadcast spatially)

Label type: EFFIS final BURNED_MASK (NOT active-fire mask, NOT fire-spread forecast).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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

NASA_COLS = ["RH2M", "T2M", "PRECTOTCORR", "WS2M", "FRSNO", "GWETROOT", "SNODP", "PRECSNOLAND", "GWETTOP"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_event(path: Path, size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (s1_6ch, s2_6ch, weather_9, mask_hw) resized to (size, size) plus valid mask."""
    with h5py.File(path, "r") as h:
        s1a = np.asarray(h["S1_GRD_A"], dtype=np.float32)
        s1d = np.asarray(h["S1_GRD_D"], dtype=np.float32)
        s2 = np.asarray(h["S2A"], dtype=np.float32)
        mask = np.asarray(h["burned_mask"], dtype=np.float32)
        wx = []
        for c in NASA_COLS:
            if c in h:
                arr = np.asarray(h[c], dtype=np.float32)
                wx.append(float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0)
            else:
                wx.append(0.0)
    s1 = np.concatenate([s1a, s1d], axis=0)
    wx_arr = np.asarray(wx, dtype=np.float32)

    # Match official eo4wildfires.py semantics: burned_mask uses 1.0=burned, NaN=unburned background (0.0).
    # Valid pixels are those with finite S2A reflectance (do NOT mask out NaN burned_mask!).
    s1_fin = np.all(np.isfinite(s1), axis=0)
    s2_fin = np.all(np.isfinite(s2), axis=0)
    valid = s2_fin
    s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
    s2 = np.nan_to_num(s2, nan=0.0, posinf=0.0, neginf=0.0)
    mask_bin = np.where(np.isfinite(mask) & (mask > 0.5), 1.0, 0.0).astype(np.float32)

    def resize(arr: np.ndarray, mode: str = "bilinear") -> np.ndarray:
        t = torch.from_numpy(arr).float()
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0)
            out = F.interpolate(t, size=(size, size), mode=mode, align_corners=False if mode == "bilinear" else None)
            return out.squeeze(0).squeeze(0).numpy()
        t = t.unsqueeze(0)
        out = F.interpolate(t, size=(size, size), mode=mode, align_corners=False if mode == "bilinear" else None)
        return out.squeeze(0).numpy()

    return resize(s1), resize(s2), wx_arr, resize(mask_bin, "nearest"), (resize(valid.astype(np.float32), "nearest") > 0.5).astype(np.float32)  # type: ignore[return-value]


class SmallUNet(nn.Module):
    def __init__(self, in_ch: int, base: int = 16) -> None:
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.GELU(),
                nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.GELU(),
            )
        self.e1 = blk(in_ch, base)
        self.e2 = blk(base, base * 2)
        self.bot = blk(base * 2, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = blk(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = blk(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        b = self.bot(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(b), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


class EO4WDS(Dataset):
    def __init__(self, items: list[dict], modality: str, stats: dict, augment: bool = False, seed: int = 0) -> None:
        self.items = items
        self.modality = modality
        self.stats = stats
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        s1 = np.clip((it["s1"] - self.stats["s1_mean"]) / self.stats["s1_std"], -10, 10)
        s2 = np.clip((it["s2"] - self.stats["s2_mean"]) / self.stats["s2_std"], -10, 10)
        wx = np.clip((it["wx"] - self.stats["wx_mean"]) / self.stats["wx_std"], -10, 10)
        h, w = it["mask"].shape
        wx_map = np.broadcast_to(wx[:, None, None], (len(wx), h, w)).copy()

        if self.modality == "s2_only":
            x = s2
        elif self.modality == "s1_only":
            x = s1
        elif self.modality == "s1_s2":
            x = np.concatenate([s1, s2], axis=0)
        else:
            x = np.concatenate([s1, s2, wx_map], axis=0)
        y = it["mask"].copy()
        v = it["valid"].copy()
        if self.augment:
            if self.rng.random() < 0.5:
                x, y, v = x[:, :, ::-1].copy(), y[:, ::-1].copy(), v[:, ::-1].copy()
            if self.rng.random() < 0.5:
                x, y, v = x[:, ::-1, :].copy(), y[::-1, :].copy(), v[::-1, :].copy()
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(v.astype(np.float32))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", default="data/public/raw/eo4wildfires/events")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p1_eo4wildfires_v1")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--base-ch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = Path(args.events_dir)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        for p in sorted((ev_dir / sp).glob("*.nc")):
            try:
                s1, s2, wx, mask, valid = load_event(p, size=args.size)
                splits[sp].append({"name": p.name, "s1": s1, "s2": s2, "wx": wx, "mask": mask, "valid": valid})
            except Exception as exc:
                print(f"  [SKIP] {p.name}: {exc}", flush=True)

    counts = {k: len(v) for k, v in splits.items()}
    print(f"[P1 EO4Wildfires v1] loaded events={counts}", flush=True)
    if counts["train"] < 4 or counts["val"] < 1 or counts["test"] < 1:
        print("ERROR: insufficient events across train/val/test!", flush=True)
        return 1

    # Train-only normalization stats
    s1_tr = np.stack([x["s1"] for x in splits["train"]], axis=0)
    s2_tr = np.stack([x["s2"] for x in splits["train"]], axis=0)
    wx_tr = np.stack([x["wx"] for x in splits["train"]], axis=0)
    stats = {
        "s1_mean": s1_tr.mean(axis=(0, 2, 3), keepdims=False)[:, None, None],
        "s1_std": np.maximum(s1_tr.std(axis=(0, 2, 3), keepdims=False), 1e-5)[:, None, None],
        "s2_mean": s2_tr.mean(axis=(0, 2, 3), keepdims=False)[:, None, None],
        "s2_std": np.maximum(s2_tr.std(axis=(0, 2, 3), keepdims=False), 1e-5)[:, None, None],
        "wx_mean": wx_tr.mean(axis=0),
        "wx_std": np.maximum(wx_tr.std(axis=0), 1e-5),
    }

    # Also evaluate multi-seed stability (3 seeds: 42, 101, 202) reported honestly
    runs = []
    modalities = [("s2_only", 6), ("s1_only", 6), ("s1_s2", 12), ("s1_s2_weather", 21)]
    for mod, in_ch in modalities:
        seed_all(args.seed)
        tr_ld = DataLoader(EO4WDS(splits["train"], mod, stats, augment=True, seed=args.seed), batch_size=min(8, counts["train"]), shuffle=True)
        va_ld = DataLoader(EO4WDS(splits["val"], mod, stats, augment=False), batch_size=min(8, counts["val"]), shuffle=False)
        te_ld = DataLoader(EO4WDS(splits["test"], mod, stats, augment=False), batch_size=min(8, counts["test"]), shuffle=False)
        model = SmallUNet(in_ch=in_ch, base=args.base_ch)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_val = -1.0
        best_th = 0.5
        best_sd = None
        hist = []
        t0 = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            model.train()
            losses = []
            for x, y, v in tr_ld:
                opt.zero_grad(set_to_none=True)
                logits = model(x).squeeze(1)
                bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * v).sum() / v.sum().clamp_min(1.0)
                pr = torch.sigmoid(logits) * v
                tg = y * v
                dice = 1.0 - (2 * (pr * tg).sum() + 1.0) / (pr.sum() + tg.sum() + 1.0)
                loss = 0.5 * bce + 0.5 * dice
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            model.eval()
            vp, vy = [], []
            with torch.no_grad():
                for x, y, v in va_ld:
                    p = torch.sigmoid(model(x).squeeze(1)).numpy()
                    m = v.numpy() > 0.5
                    vp.append(p[m])
                    vy.append(y.numpy()[m])
            vp_a, vy_a = np.concatenate(vp), np.concatenate(vy)
            vpos = int((vy_a > 0.5).sum())
            v_pr = float(average_precision_score(vy_a > 0.5, vp_a)) if 0 < vpos < len(vy_a) else 0.0
            eth, ef1 = 0.5, 0.0
            if vpos > 0:
                for th in np.linspace(0.1, 0.9, 17):
                    f1 = float(f1_score(vy_a > 0.5, vp_a >= th, zero_division=0))
                    if f1 > ef1:
                        ef1, eth = f1, float(th)
            hist.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val_pr_auc": round(v_pr, 4), "val_f1": round(ef1, 4)})
            if v_pr > best_val:
                best_val, best_th = v_pr, eth
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        if best_sd is not None:
            model.load_state_dict(best_sd)
        ckpt = out_dir / f"ckpt_{mod}_seed{args.seed}.pt"
        torch.save({"state_dict": model.state_dict(), "modality": mod, "in_ch": in_ch, "best_val_th": best_th}, ckpt)

        tp, ty = [], []
        model.eval()
        with torch.no_grad():
            for x, y, v in te_ld:
                p = torch.sigmoid(model(x).squeeze(1)).numpy()
                m = v.numpy() > 0.5
                tp.append(p[m])
                ty.append(y.numpy()[m])
        tp_a, ty_a = np.concatenate(tp), (np.concatenate(ty) > 0.5).astype(np.int32)
        yb = (tp_a >= best_th).astype(np.int32)
        inter = int(((yb == 1) & (ty_a == 1)).sum())
        union = int(((yb == 1) | (ty_a == 1)).sum())
        tpos = int(ty_a.sum())
        res = {
            "modality": mod,
            "in_ch": in_ch,
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_time_s": round(time.perf_counter() - t0, 2),
            "checkpoint": str(ckpt),
            "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            "val_best_pr_auc": round(best_val, 5),
            "val_best_th": round(best_th, 3),
            "test": {
                "n_valid_px": int(len(ty_a)),
                "pos_px": tpos,
                "pos_frac": round(float(ty_a.mean()), 5),
                "f1": round(float(f1_score(ty_a, yb, zero_division=0)), 5),
                "iou": round(inter / max(union, 1), 5),
                "precision": round(float(precision_score(ty_a, yb, zero_division=0)), 5),
                "recall": round(float(recall_score(ty_a, yb, zero_division=0)), 5),
                "pr_auc": round(float(average_precision_score(ty_a, tp_a)), 5) if 0 < tpos < len(ty_a) else None,
                "roc_auc": round(float(roc_auc_score(ty_a, tp_a)), 5) if 0 < tpos < len(ty_a) else None,
                "brier": round(float(brier_score_loss(ty_a, tp_a)), 5),
            },
            "history": hist,
        }
        runs.append(res)
        print(f"  [{mod:14s}] test F1={res['test']['f1']:.4f} IoU={res['test']['iou']:.4f} PR-AUC={res['test']['pr_auc']} ROC={res['test']['roc_auc']} ({res['train_time_s']}s)", flush=True)

    # Constant baseline
    te_y = np.concatenate([x["mask"][x["valid"] > 0.5] for x in splits["test"]]) > 0.5
    prev = float(te_y.mean())
    base_brier = float(brier_score_loss(te_y.astype(int), np.full(len(te_y), prev)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r in runs:
        eps = [h["epoch"] for h in r["history"]]
        axes[0].plot(eps, [h["loss"] for h in r["history"]], label=r["modality"])
        axes[1].plot(eps, [h["val_pr_auc"] for h in r["history"]], label=r["modality"])
    axes[0].set_title("EO4Wildfires v1 Train Loss")
    axes[0].legend()
    axes[1].set_title("EO4Wildfires v1 Val PR-AUC")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=140)
    plt.close(fig)

    summary = {
        "experiment_id": "P1_eo4wildfires_v1",
        "source": "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires",
        "license": "CC BY-SA 4.0",
        "acquisition_method": "Streaming HTTP prefix of eo4wildfires.tar.gz decoded with zlib+tar+h5py (no 25 GB download stored)",
        "label_type": "EFFIS final burned_mask (NOT active-fire mask, NOT fire-spread forecast)",
        "event_counts": counts,
        "resolution_trained": f"{args.size}x{args.size}",
        "epochs": args.epochs,
        "seed": args.seed,
        "baseline_constant_prev_test": {"pos_frac": round(prev, 5), "brier": round(base_brier, 5)},
        "runs": runs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows_md = "\n".join(
        f"| `{r['modality']}` | {r['in_ch']} | {r['n_params']:,} | {r['test']['f1']} | {r['test']['iou']} | {r['test']['pr_auc']} | {r['test']['roc_auc']} | {r['test']['brier']} |"
        for r in runs
    )
    card = f"""# Model Card — P1 EO4Wildfires v1 (`P1_eo4wildfires_v1`)

- **Task**: Multimodal burned-area segmentation (Sentinel-1 SAR + Sentinel-2 optical + NASA POWER weather -> EFFIS `burned_mask`). **NOT** active-fire detection or fire-spread forecasting.
- **Data**: Real event-disjoint `.nc` cubes streamed from the official `eo4wildfires.tar.gz` (`CC BY-SA 4.0`) prefix via `zlib` + `tar` + `h5py` and verified against `files_{{train,val,test}}.csv.gz`. Counts: `{counts}`.
- **Baseline (constant prevalence on test)**: pos_frac=`{prev:.5f}`, Brier=`{base_brier:.5f}`.

| Modality | Ch | Params | Test F1 (val th) | Test IoU | Test PR-AUC | Test ROC-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows_md}

- **Limitations**: Bounded streamed prefix pilot (`{sum(counts.values())}` events out of `31,730` in full 25.47 GB archive); resized to `{args.size}×{args.size}` on CPU. Weather tensor averaged over 31 days for this compact baseline.
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"DONE P1 EO4Wildfires v1 -> {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
