"""Experiment P1: EO4Wildfires multimodal burned-area segmentation (GPU AMP-ready).

Source: https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires (CC BY-SA 4.0)
Requires: datasets==3.6.0 (or extracted .nc files read directly with xarray/netCDF4).

Supports exact modality ablation requested:
  - s2_only           (S2A: 6 bands)
  - s1_only           (S1_GRD_A + S1_GRD_D: 6 bands)
  - s1_s2             (S1 + S2: 12 bands)
  - s1_s2_weather     (S1 + S2 + NASA POWER 9x31 meteorological context broadcast/fused)

Splits: official event-disjoint files_{train,val,test}.csv.gz (20,307 / 5,077 / 6,346 = 31,730,
zero overlap verified).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NASA_COLS = [
    "RH2M", "T2M", "PRECTOTCORR", "WS2M",
    "FRSNO", "GWETROOT", "SNODP", "PRECSNOLAND", "GWETTOP",
]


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


class MultimodalUNet(nn.Module):
    """Compact U-Net with optional FiLM/linear fusion of 9-var NASA POWER weather summary."""

    def __init__(self, in_ch: int, base_ch: int = 24, weather_dim: int = 0) -> None:
        super().__init__()
        self.weather_dim = weather_dim
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.bot = DoubleConv(base_ch * 4, base_ch * 8)
        if weather_dim > 0:
            self.weather_proj = nn.Sequential(
                nn.Linear(weather_dim, base_ch * 8),
                nn.GELU(),
                nn.Linear(base_ch * 8, base_ch * 8),
            )
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))
        if self.weather_dim > 0 and w is not None:
            b = b + self.weather_proj(w).unsqueeze(-1).unsqueeze(-1)
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class EO4NetCDFDataset(Dataset):
    def __init__(self, nc_paths: list[Path], modality: str, patch_size: int = 224) -> None:
        self.paths = nc_paths
        self.modality = modality
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import xarray as xr

        ds = xr.open_dataset(self.paths[idx], decode_coords="all")
        s1a = np.nan_to_num(ds["S1_GRD_A"].to_numpy().astype(np.float32), 0.0)
        s1d = np.nan_to_num(ds["S1_GRD_D"].to_numpy().astype(np.float32), 0.0)
        s2a = np.nan_to_num(ds["S2A"].to_numpy().astype(np.float32), 0.0)
        mask = np.nan_to_num(ds["burned_mask"].to_numpy().astype(np.float32), 0.0)
        nasa = np.array([ds[c].to_numpy().astype(np.float32) for c in NASA_COLS])
        ds.close()

        # Center crop or pad to patch_size x patch_size
        def fit_hw(arr: np.ndarray) -> np.ndarray:
            ps = self.patch_size
            h, w = arr.shape[-2], arr.shape[-1]
            if h < ps or w < ps:
                ph = max(0, ps - h)
                pw = max(0, ps - w)
                pad = ((0, 0), (0, ph), (0, pw)) if arr.ndim == 3 else ((0, ph), (0, pw))
                arr = np.pad(arr, pad, mode="constant")
            return arr[..., :ps, :ps]

        s1 = np.concatenate([fit_hw(s1a), fit_hw(s1d)], axis=0)
        s2 = fit_hw(s2a)
        m = (fit_hw(mask) > 0.5).astype(np.float32)
        if self.modality == "s2_only":
            x = s2
        elif self.modality == "s1_only":
            x = s1
        else:
            x = np.concatenate([s1, s2], axis=0)
        # Weather summary: mean and std over 31-day window for 9 variables (18 dims)
        w_vec = np.concatenate([np.nanmean(nasa, axis=-1), np.nanstd(nasa, axis=-1)]).astype(np.float32)
        w_vec = np.nan_to_num(w_vec, 0.0)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(w_vec), torch.from_numpy(np.ascontiguousarray(m))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/public/raw/eo4wildfires")
    ap.add_argument("--nc-root", default="data/public/interim/eo4wildfires/eo4wildfires")
    ap.add_argument("--modality", choices=["s2_only", "s1_only", "s1_s2", "s1_s2_weather"], default="s1_s2_weather")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=512)
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p1_eo4wildfires")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    nc_root = Path(args.nc_root)
    raw_dir = Path(args.raw_dir)
    if not nc_root.is_dir():
        print(
            f"[BLOCKED] Extracted NetCDF directory not found at {nc_root}. "
            "Download eo4wildfires.tar.gz (25.47 GB, CC BY-SA 4.0) first when broadband is available.",
            flush=True,
        )
        return 2

    def read_split(name: str) -> list[Path]:
        with gzip.open(raw_dir / f"files_{name}.csv.gz", "rt", encoding="utf-8") as f:
            return [nc_root / l.strip() for l in f if l.strip() and (nc_root / l.strip()).is_file()]

    tr_paths = read_split("train")[: args.max_train]
    va_paths = read_split("val")[: max(64, args.max_train // 4)]
    te_paths = read_split("test")[: max(64, args.max_train // 4)]
    if not tr_paths:
        print("[BLOCKED] Zero .nc files found matching split lists.", flush=True)
        return 2

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_ch = 6 if args.modality in ("s2_only", "s1_only") else 12
    w_dim = 18 if args.modality == "s1_s2_weather" else 0
    model = MultimodalUNet(in_ch=in_ch, base_ch=24, weather_dim=w_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl_tr = DataLoader(EO4NetCDFDataset(tr_paths, args.modality), batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_va = DataLoader(EO4NetCDFDataset(va_paths, args.modality), batch_size=args.batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(EO4NetCDFDataset(te_paths, args.modality), batch_size=args.batch_size, shuffle=False, num_workers=0)

    out_dir = Path(args.out_dir) / args.modality
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    best_f1 = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, w, y in dl_tr:
            x, w, y = x.to(device), w.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x, w if w_dim else None).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            opt.step()
            tot += float(loss.item())
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for x, w, y in dl_va:
                p = torch.sigmoid(model(x.to(device), w.to(device) if w_dim else None).squeeze(1)).cpu().numpy() >= 0.5
                t = y.numpy() > 0.5
                tp += int((p & t).sum())
                fp += int((p & ~t).sum())
                fn += int((~p & t).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"[P1 {args.modality}] ep {ep}/{args.epochs} loss={tot/max(len(dl_tr),1):.4f} val_f1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), out_dir / "best_model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
