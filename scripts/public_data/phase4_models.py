"""KAIROS Phase 4 — Genuine High-End Deep Learning & Multimodal Fusion Architectures.

All models are pure PyTorch (100% offline reproducible, zero fragile hub downloads,
multispectral-native stems that NEVER silently drop bands) and support:
  - arbitrary input channel counts (e.g., 3ch RGB, 6ch S2/S1, 12ch S2, 13ch S2+aerosol)
  - validation-friendly configurable widths so multi-seed CPU & GPU runs stay RAM-safe
  - clean parameter accounting & forward-shape parity on multiples of 32 (e.g. 64, 128, 256)

Architectures implemented:
  1. UNetBaseline        — Exact Phase 3 CompactUNet baseline (retained unchanged)
  2. SegFormerMiT        — Mix Vision Transformer (overlapping patch embed + spatial-reduction
                           efficient self-attention + Mix-FFN depthwise conv + All-MLP decoder)
  3. SwinSegNet          — Hierarchical Shifted-Window Transformer (W-MSA / SW-MSA with cyclic
                           shift + relative position bias + PatchMerging + FPN decoder)
  4. ConvNeXtSeg         — ConvNeXt (7x7 depthwise conv + LayerNorm + 4x inverted MLP +
                           LayerScale + FPN decoder)
  5. MultimodalFusionNet — Separate modality encoders + explicit modality masks + modality
                           dropout + all 6 fusion modes:
                             optical_only | aux_only | early_concat | late_fusion |
                             gated_fusion | cross_attention
                           plus optional 1D temporal encoder for NASA POWER weather (9x31).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class SpectralStem(nn.Module):
    """Dedicated multispectral input projection preserving all physical bands."""

    def __init__(self, in_ch: int, out_ch: int, patch_size: int = 4) -> None:
        super().__init__()
        self.kind = "dedicated_multispectral_stem"
        # First 1x1 spectral mixer learns band ratios (like NDVI/NBR/SWIR differences)
        # before spatial patchification.
        self.mix = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        stride = patch_size
        k = patch_size + 1 if patch_size > 1 else 3
        pad = k // 2
        self.proj = nn.Conv2d(out_ch, out_ch, kernel_size=k, stride=stride, padding=pad, bias=False)
        self.norm = LayerNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(self.mix(x)))


class FPNDecoder(nn.Module):
    """Lightweight Feature Pyramid Network segmentation decoder over 4 stages."""

    def __init__(self, dims: list[int], dec_dim: int = 64, out_ch: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(d, dec_dim, 1, bias=False) for d in dims])
        self.smooths = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dec_dim, dec_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(dec_dim),
                nn.GELU(),
            )
            for _ in dims
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(dec_dim * len(dims), dec_dim, 1, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(dec_dim, out_ch, 1),
        )

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        p = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="bilinear", align_corners=False)
        target = p[0].shape[-2:]
        up = [
            F.interpolate(sm(pi), size=target, mode="bilinear", align_corners=False)
            if pi.shape[-2:] != target
            else sm(pi)
            for sm, pi in zip(self.smooths, p)
        ]
        logits = self.fuse(torch.cat(up, dim=1))
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 1. Phase 3 Mandatory Baseline: Compact U-Net
# ---------------------------------------------------------------------------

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


class UNetBaseline(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 16, out_ch: int = 1) -> None:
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
        self.head = nn.Conv2d(base_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------------------
# 2. Architecture A: SegFormer (Mix Vision Transformer + All-MLP Decoder)
# ---------------------------------------------------------------------------

class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.LayerNorm(dim)
        else:
            self.sr = None

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.sr is not None and h >= self.sr_ratio and w >= self.sr_ratio:
            x_2d = x.transpose(1, 2).reshape(b, c, h, w)
            x_sr = self.sr(x_2d).flatten(2).transpose(1, 2)
            x_sr = self.sr_norm(x_sr)
            kv = self.kv(x_sr).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.drop(self.proj(out))


class MixFFN(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid)
        self.dw = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
        self.fc2 = nn.Linear(hid, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        x = self.fc1(x)
        x = self.dw(x.transpose(1, 2).reshape(b, -1, h, w)).flatten(2).transpose(1, 2)
        x = self.drop(F.gelu(x))
        return self.drop(self.fc2(x))


class MiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), h, w)
        x = x + self.ffn(self.norm2(x), h, w)
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, h, w = x.shape
        tok = self.norm(x.flatten(2).transpose(1, 2))
        return tok, h, w


class SegFormerMiT(nn.Module):
    """SegFormer (MiT-B0-style) with dedicated multispectral stem and All-MLP decoder."""

    def __init__(
        self,
        in_ch: int,
        dims: tuple[int, int, int, int] = (24, 48, 96, 160),
        depths: tuple[int, int, int, int] = (1, 1, 2, 1),
        heads: tuple[int, int, int, int] = (1, 2, 4, 5),
        sr_ratios: tuple[int, int, int, int] = (4, 2, 2, 1),
        dec_dim: int = 64,
        out_ch: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = SpectralStem(in_ch, dims[0], patch_size=4)
        self.stage1 = nn.ModuleList([MiTBlock(dims[0], heads[0], sr_ratios[0], 3.0, dropout) for _ in range(depths[0])])
        self.norm1 = nn.LayerNorm(dims[0])
        self.down2 = OverlapPatchEmbed(dims[0], dims[1], 3, 2)
        self.stage2 = nn.ModuleList([MiTBlock(dims[1], heads[1], sr_ratios[1], 3.0, dropout) for _ in range(depths[1])])
        self.norm2 = nn.LayerNorm(dims[1])
        self.down3 = OverlapPatchEmbed(dims[1], dims[2], 3, 2)
        self.stage3 = nn.ModuleList([MiTBlock(dims[2], heads[2], sr_ratios[2], 3.0, dropout) for _ in range(depths[2])])
        self.norm3 = nn.LayerNorm(dims[2])
        self.down4 = OverlapPatchEmbed(dims[2], dims[3], 3, 2)
        self.stage4 = nn.ModuleList([MiTBlock(dims[3], heads[3], sr_ratios[3], 3.0, dropout) for _ in range(depths[3])])
        self.norm4 = nn.LayerNorm(dims[3])

        # All-MLP SegFormer head
        self.mlps = nn.ModuleList([nn.Conv2d(d, dec_dim, 1) for d in dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(dec_dim * 4, dec_dim, 1, bias=False),
            nn.BatchNorm2d(dec_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(dec_dim, out_ch, 1),
        )

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        s = self.stem(x)
        b, c, h, w = s.shape
        t = s.flatten(2).transpose(1, 2)
        for blk in self.stage1:
            t = blk(t, h, w)
        f1 = self.norm1(t).transpose(1, 2).reshape(b, c, h, w)

        t, h2, w2 = self.down2(f1)
        for blk in self.stage2:
            t = blk(t, h2, w2)
        f2 = self.norm2(t).transpose(1, 2).reshape(b, -1, h2, w2)

        t, h3, w3 = self.down3(f2)
        for blk in self.stage3:
            t = blk(t, h3, w3)
        f3 = self.norm3(t).transpose(1, 2).reshape(b, -1, h3, w3)

        t, h4, w4 = self.down4(f3)
        for blk in self.stage4:
            t = blk(t, h4, w4)
        f4 = self.norm4(t).transpose(1, 2).reshape(b, -1, h4, w4)
        return [f1, f2, f3, f4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        feats = self.forward_features(x)
        t_sz = feats[0].shape[-2:]
        ups = [
            F.interpolate(m(f), size=t_sz, mode="bilinear", align_corners=False) if f.shape[-2:] != t_sz else m(f)
            for m, f in zip(self.mlps, feats)
        ]
        logits = self.fuse(torch.cat(ups, dim=1))
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 3. Architecture B: Swin Transformer (Hierarchical W-MSA / SW-MSA + FPN)
# ---------------------------------------------------------------------------

def _window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)


def _window_reverse(wins: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    b = int(wins.shape[0] / (h * w / ws / ws))
    x = wins.view(b, h // ws, w // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        # Learnable relative position bias table
        self.rel_bias = nn.Parameter(torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        coords_flat = coords.flatten(1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size - 1
        rel[:, :, 1] += window_size - 1
        rel[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("rel_idx", rel.sum(-1))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn, n, c = x.shape
        qkv = self.qkv(x).reshape(bn, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        rb = self.rel_bias[self.rel_idx.view(-1)].view(n, n, -1).permute(2, 0, 1).unsqueeze(0)
        attn = attn + rb
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(bn, n, c)
        return self.drop(self.proj(out))


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 4, shift_size: int = 0, mlp_ratio: float = 3.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.ws = window_size
        self.shift = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C)
        b, h, w, c = x.shape
        shortcut = x
        x = self.norm1(x)
        # Pad if h/w not divisible by window_size
        pad_r = (self.ws - w % self.ws) % self.ws
        pad_b = (self.ws - h % self.ws) % self.ws
        if pad_r or pad_b:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = x.shape[1], x.shape[2]
        if self.shift > 0 and hp > self.shift and wp > self.shift:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
        wins = _window_partition(x, self.ws)
        wins = self.attn(wins)
        x = _window_reverse(wins, self.ws, hp, wp)
        if self.shift > 0 and hp > self.shift and wp > self.shift:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))
        if pad_r or pad_b:
            x = x[:, :h, :w, :]
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        x = self.conv(x_bhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.norm(x)


class SwinSegNet(nn.Module):
    """Hierarchical Shifted-Window Transformer (Swin-Tiny style) + FPN decoder."""

    def __init__(
        self,
        in_ch: int,
        dims: tuple[int, int, int, int] = (24, 48, 96, 160),
        depths: tuple[int, int, int, int] = (2, 2, 2, 2),
        heads: tuple[int, int, int, int] = (2, 4, 4, 8),
        window_size: int = 4,
        dec_dim: int = 64,
        out_ch: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = SpectralStem(in_ch, dims[0], patch_size=4)
        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        for i in range(4):
            blks = nn.ModuleList([
                SwinBlock(dims[i], heads[i], window_size, shift_size=0 if j % 2 == 0 else window_size // 2, dropout=dropout)
                for j in range(depths[i])
            ])
            self.stages.append(blks)
            if i < 3:
                self.merges.append(PatchMerging(dims[i], dims[i + 1]))
        self.decoder = FPNDecoder(list(dims), dec_dim=dec_dim, out_ch=out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        s = self.stem(x).permute(0, 2, 3, 1)  # (B, H/4, W/4, C)
        feats = []
        for i, blks in enumerate(self.stages):
            for blk in blks:
                s = blk(s)
            feats.append(s.permute(0, 3, 1, 2).contiguous())
            if i < 3:
                s = self.merges[i](s)
        return self.decoder(feats, out_size)


# ---------------------------------------------------------------------------
# 4. Architecture C: ConvNeXt-Tiny-style + FPN Decoder
# ---------------------------------------------------------------------------

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, layer_scale_init: float = 1e-3, dropout: float = 0.0) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 4)
        self.pw2 = nn.Linear(dim * 4, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dw(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pw2(self.drop(F.gelu(self.pw1(x))))
        x = (self.gamma * x).permute(0, 3, 1, 2)
        return shortcut + x


class ConvNeXtSeg(nn.Module):
    """ConvNeXt-Tiny-style encoder with dedicated multispectral stem + FPN decoder."""

    def __init__(
        self,
        in_ch: int,
        dims: tuple[int, int, int, int] = (24, 48, 96, 160),
        depths: tuple[int, int, int, int] = (2, 2, 3, 2),
        dec_dim: int = 64,
        out_ch: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = SpectralStem(in_ch, dims[0], patch_size=4)
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(4):
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(dims[i], dropout=dropout) for _ in range(depths[i])]))
            if i < 3:
                self.downs.append(nn.Sequential(LayerNorm2d(dims[i]), nn.Conv2d(dims[i], dims[i + 1], 2, stride=2)))
        self.decoder = FPNDecoder(list(dims), dec_dim=dec_dim, out_ch=out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        s = self.stem(x)
        feats = []
        for i, stg in enumerate(self.stages):
            s = stg(s)
            feats.append(s)
            if i < 3:
                s = self.downs[i](s)
        return self.decoder(feats, out_size)


# ---------------------------------------------------------------------------
# 5. Architecture D: Multimodal Cross-Attention & Gated Fusion Network
# ---------------------------------------------------------------------------

class ModalityEncoder(nn.Module):
    """Compact 3-scale encoder for a single sensor modality (optical, SAR, or aerosol)."""

    def __init__(self, in_ch: int, base: int = 24) -> None:
        super().__init__()
        self.e1 = DoubleConv(in_ch, base)           # H
        self.e2 = DoubleConv(base, base * 2)        # H/2
        self.e3 = DoubleConv(base * 2, base * 4)    # H/4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.e1(x)
        f2 = self.e2(F.max_pool2d(f1, 2))
        f3 = self.e3(F.max_pool2d(f2, 2))
        return f1, f2, f3


class WeatherTemporalEncoder(nn.Module):
    """1D-CNN encoder over 31-day NASA POWER meteorological sequences (B, 9, 31) -> (B, emb)."""

    def __init__(self, in_vars: int = 9, emb_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_vars, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, emb_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, wx: torch.Tensor) -> torch.Tensor:
        return self.net(wx).squeeze(-1)


class CrossModalAttentionBlock(nn.Module):
    """Bidirectional multi-head cross-attention between optical and aux/SAR feature maps."""

    def __init__(self, dim: int, num_heads: int = 4, pool_size: int = 8) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.attn_a2b = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_b2a = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.gate = nn.Sequential(nn.Conv2d(dim * 2, dim, 1), nn.Sigmoid())

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, mask_a: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        # Pool spatially to keep attention O((pool_size^2)^2) and RAM-safe on CPU/8GB GPU
        h, w = fa.shape[-2:]
        ps = min(self.pool_size, h, w)
        pa = F.adaptive_avg_pool2d(fa, (ps, ps)).flatten(2).transpose(1, 2)
        pb = F.adaptive_avg_pool2d(fb, (ps, ps)).flatten(2).transpose(1, 2)
        qa, qb = self.norm_a(pa), self.norm_b(pb)
        a_upd, _ = self.attn_a2b(qa, qb, qb)
        b_upd, _ = self.attn_b2a(qb, qa, qa)
        a_map = F.interpolate(a_upd.transpose(1, 2).reshape(fa.shape[0], -1, ps, ps), size=(h, w), mode="bilinear", align_corners=False)
        b_map = F.interpolate(b_upd.transpose(1, 2).reshape(fb.shape[0], -1, ps, ps), size=(h, w), mode="bilinear", align_corners=False)

        ma = mask_a.view(-1, 1, 1, 1)
        mb = mask_b.view(-1, 1, 1, 1)
        # Mask out absent modalities strictly so missing sensors never pollute features
        a_enh = (fa + a_map * mb) * ma
        b_enh = (fb + b_map * ma) * mb
        # Weighted combination if one modality is missing
        g = self.gate(torch.cat([a_enh, b_enh], dim=1))
        denom = (ma + mb).clamp_min(1.0)
        fused = (ma * mb) * (g * a_enh + (1.0 - g) * b_enh) + (ma * (1.0 - mb)) * a_enh + ((1.0 - ma) * mb) * b_enh
        return fused if (denom > 0).all() else fused


class GatedFusionBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor, mask_a: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        ma = mask_a.view(-1, 1, 1, 1)
        mb = mask_b.view(-1, 1, 1, 1)
        fa_m, fb_m = fa * ma, fb * mb
        g = self.gate(torch.cat([fa_m, fb_m], dim=1))
        return (ma * mb) * (g * fa_m + (1.0 - g) * fb_m) + (ma * (1.0 - mb)) * fa_m + ((1.0 - ma) * mb) * fb_m


class MultimodalFusionNet(nn.Module):
    """Modular multimodal segmentation model supporting all 6 fusion strategies.

    Inputs:
      opt     : (B, C_opt, H, W)   e.g. Sentinel-2 optical (6 or 12 ch)
      aux     : (B, C_aux, H, W)   e.g. Sentinel-1 SAR (6 ch) or S5P Aerosol (1 ch)
      mask_opt: (B,) float32       1.0 if optical present, 0.0 if missing
      mask_aux: (B,) float32       1.0 if aux/SAR present, 0.0 if missing
      weather : (B, 9, 31) opt     optional NASA POWER 31-day time series
    """

    def __init__(
        self,
        opt_ch: int,
        aux_ch: int,
        fusion_mode: str = "cross_attention",
        base: int = 20,
        wx_vars: int = 0,
        mod_drop_p: float = 0.0,
        out_ch: int = 1,
    ) -> None:
        super().__init__()
        assert fusion_mode in ("optical_only", "aux_only", "early_concat", "late_fusion", "gated_fusion", "cross_attention")
        self.fusion_mode = fusion_mode
        self.mod_drop_p = mod_drop_p
        self.use_wx = wx_vars > 0

        if fusion_mode == "early_concat":
            self.enc_cat = ModalityEncoder(opt_ch + aux_ch, base)
        elif fusion_mode == "optical_only":
            self.enc_opt = ModalityEncoder(opt_ch, base)
        elif fusion_mode == "aux_only":
            self.enc_aux = ModalityEncoder(aux_ch, base)
        else:
            self.enc_opt = ModalityEncoder(opt_ch, base)
            self.enc_aux = ModalityEncoder(aux_ch, base)

        if fusion_mode == "late_fusion":
            self.dec_opt = self._make_decoder(base, out_ch)
            self.dec_aux = self._make_decoder(base, out_ch)
        else:
            if fusion_mode == "gated_fusion":
                self.f1 = GatedFusionBlock(base)
                self.f2 = GatedFusionBlock(base * 2)
                self.f3 = GatedFusionBlock(base * 4)
            elif fusion_mode == "cross_attention":
                self.f1 = GatedFusionBlock(base)
                self.f2 = GatedFusionBlock(base * 2)
                self.f3 = CrossModalAttentionBlock(base * 4, num_heads=4, pool_size=8)
            self.dec = self._make_decoder(base, out_ch)

        if self.use_wx:
            self.wx_enc = WeatherTemporalEncoder(wx_vars, base * 4)
            # FiLM modulation (gamma, beta) at bottleneck
            self.wx_film = nn.Linear(base * 4, base * 8)

    @staticmethod
    def _make_decoder(base: int, out_ch: int) -> nn.ModuleDict:
        return nn.ModuleDict({
            "u2": nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2),
            "d2": DoubleConv(base * 4, base * 2),
            "u1": nn.ConvTranspose2d(base * 2, base, 2, stride=2),
            "d1": DoubleConv(base * 2, base),
            "head": nn.Conv2d(base, out_ch, 1),
        })

    def _run_dec(self, dec: nn.ModuleDict, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        d2 = dec["d2"](torch.cat([dec["u2"](f3), f2], dim=1))
        d1 = dec["d1"](torch.cat([dec["u1"](d2), f1], dim=1))
        return dec["head"](d1)

    def _apply_wx_film(self, f3: torch.Tensor, wx: torch.Tensor | None) -> torch.Tensor:
        if self.use_wx and wx is not None:
            emb = self.wx_enc(wx)
            gb = self.wx_film(emb)
            gamma, beta = gb.chunk(2, dim=1)
            f3 = f3 * (1.0 + 0.1 * torch.tanh(gamma)[:, :, None, None]) + 0.1 * beta[:, :, None, None]
        return f3

    def forward(
        self,
        opt: torch.Tensor,
        aux: torch.Tensor,
        mask_opt: torch.Tensor | None = None,
        mask_aux: torch.Tensor | None = None,
        weather: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = opt.shape[0]
        if mask_opt is None:
            mask_opt = torch.ones(b, device=opt.device, dtype=opt.dtype)
        if mask_aux is None:
            mask_aux = torch.ones(b, device=opt.device, dtype=opt.dtype)

        # Modality dropout during training (never drop BOTH simultaneously)
        if self.training and self.mod_drop_p > 0.0 and self.fusion_mode in ("gated_fusion", "cross_attention", "late_fusion"):
            drop_r = torch.rand(b, device=opt.device)
            drop_aux = (drop_r < self.mod_drop_p) & (mask_opt > 0.5)
            drop_opt = (drop_r >= self.mod_drop_p) & (drop_r < 2 * self.mod_drop_p) & (mask_aux > 0.5)
            mask_aux = torch.where(drop_aux, torch.zeros_like(mask_aux), mask_aux)
            mask_opt = torch.where(drop_opt, torch.zeros_like(mask_opt), mask_opt)

        if self.fusion_mode == "optical_only":
            f1, f2, f3 = self.enc_opt(opt)
            f3 = self._apply_wx_film(f3, weather)
            return self._run_dec(self.dec, f1, f2, f3)
        if self.fusion_mode == "aux_only":
            f1, f2, f3 = self.enc_aux(aux)
            f3 = self._apply_wx_film(f3, weather)
            return self._run_dec(self.dec, f1, f2, f3)
        if self.fusion_mode == "early_concat":
            x = torch.cat([opt * mask_opt.view(-1, 1, 1, 1), aux * mask_aux.view(-1, 1, 1, 1)], dim=1)
            f1, f2, f3 = self.enc_cat(x)
            f3 = self._apply_wx_film(f3, weather)
            return self._run_dec(self.dec, f1, f2, f3)

        o1, o2, o3 = self.enc_opt(opt * mask_opt.view(-1, 1, 1, 1))
        a1, a2, a3 = self.enc_aux(aux * mask_aux.view(-1, 1, 1, 1))
        if self.fusion_mode == "late_fusion":
            o3 = self._apply_wx_film(o3, weather)
            a3 = self._apply_wx_film(a3, weather)
            lo = self._run_dec(self.dec_opt, o1, o2, o3)
            la = self._run_dec(self.dec_aux, a1, a2, a3)
            mo, ma = mask_opt.view(-1, 1, 1, 1), mask_aux.view(-1, 1, 1, 1)
            return (lo * mo + la * ma) / (mo + ma).clamp_min(1.0)

        f1 = self.f1(o1, a1, mask_opt, mask_aux)
        f2 = self.f2(o2, a2, mask_opt, mask_aux)
        f3 = self.f3(o3, a3, mask_opt, mask_aux)
        f3 = self._apply_wx_film(f3, weather)
        return self._run_dec(self.dec, f1, f2, f3)


def build_seg_arch(name: str, in_ch: int) -> nn.Module:
    if name == "unet_baseline":
        return UNetBaseline(in_ch=in_ch, base_ch=16)
    if name == "segformer_mit_b0":
        return SegFormerMiT(in_ch=in_ch, dims=(24, 48, 96, 160), depths=(1, 1, 2, 1), heads=(1, 2, 4, 5), sr_ratios=(4, 2, 2, 1), dec_dim=64)
    if name == "swin_tiny_seg":
        return SwinSegNet(in_ch=in_ch, dims=(24, 48, 96, 160), depths=(2, 2, 2, 2), heads=(2, 4, 4, 8), window_size=4, dec_dim=64)
    if name == "convnext_tiny_seg":
        return ConvNeXtSeg(in_ch=in_ch, dims=(24, 48, 96, 160), depths=(2, 2, 3, 2), dec_dim=64)
    raise ValueError(f"Unknown arch: {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Quick shape & param smoke test
    x = torch.randn(2, 13, 128, 128)
    for nm in ["unet_baseline", "segformer_mit_b0", "swin_tiny_seg", "convnext_tiny_seg"]:
        m = build_seg_arch(nm, 13)
        y = m(x)
        assert y.shape == (2, 1, 128, 128), f"{nm}: {y.shape}"
        print(f"OK {nm:20s}: params={count_params(m):,} out={tuple(y.shape)}")
    opt = torch.randn(2, 6, 64, 64)
    aux = torch.randn(2, 6, 64, 64)
    wx = torch.randn(2, 9, 31)
    for fm in ["optical_only", "aux_only", "early_concat", "late_fusion", "gated_fusion", "cross_attention"]:
        m = MultimodalFusionNet(6, 6, fusion_mode=fm, base=16, wx_vars=9, mod_drop_p=0.2)
        y = m(opt, aux, weather=wx)
        assert y.shape == (2, 1, 64, 64), f"{fm}: {y.shape}"
        print(f"OK fusion/{fm:16s}: params={count_params(m):,} out={tuple(y.shape)}")
