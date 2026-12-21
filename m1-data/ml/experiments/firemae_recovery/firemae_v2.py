"""Isolated FireMAE Recovery v2 — true asymmetric visible-only MAE (no leakage).

Key improvements motivated by diagnosis of original FireMAE:
1. True He et al. (2022) asymmetric encoder: ONLY visible tokens enter the encoder
   (zero target leakage AND zero fake zero-token shift at downstream inference).
2. Train-only per-channel standardization buffer (`chan_mean`, `chan_std`) to remove
   the 10x variance imbalance between wind_sin/cos (std~0.70) and fuel/moist (std~0.25).
3. Optional channel-balanced normalized reconstruction loss (+ light fire BCE).
4. Optional learned decoder width/depth and flexible patch_t / patch_h / patch_w.
5. Preserves contract-compatible `encode()` API returning (tokens (N, D), cell_feats (D, r, c)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MaskStrategy = Literal["random", "block", "whole_time_slice", "sensor_coarse", "unobserved_region"]


@dataclass
class FireMAEV2Config:
    in_chans: int = 8
    patch_t: int = 3
    patch_h: int = 8
    patch_w: int = 8
    embed_dim: int = 64
    depth: int = 2
    num_heads: int = 4
    decoder_dim: int = 64
    decoder_depth: int = 2
    mlp_ratio: float = 2.0
    mask_ratio: float = 0.60
    loss_mode: str = "normalized"  # "raw" | "normalized"
    obs_channel_weight: float = 1.0  # can downweight temporally random obs_mask (ch7) during training
    fire_channel: int = 6
    fire_bce_weight: float = 0.25
    compute_tier: str = "T0"


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = max(dim, int(dim * mlp_ratio))
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        ao, _ = self.attn(h, h, h, need_weights=False)
        x = x + ao
        return x + self.mlp(self.norm2(x))


class FireMAEV2(nn.Module):
    """True asymmetric spatiotemporal MAE: encoder sees visible tokens ONLY."""

    def __init__(self, cfg: FireMAEV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_dim = cfg.in_chans * cfg.patch_t * cfg.patch_h * cfg.patch_w
        self.patch_embed = nn.Conv3d(
            cfg.in_chans,
            cfg.embed_dim,
            kernel_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w),
            stride=(cfg.patch_t, cfg.patch_h, cfg.patch_w),
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, cfg.embed_dim), nn.GELU(), nn.Linear(cfg.embed_dim, cfg.embed_dim)
        )
        self.encoder = nn.ModuleList([_Block(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.enc_norm = nn.LayerNorm(cfg.embed_dim)

        self.enc_to_dec = nn.Linear(cfg.embed_dim, cfg.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.dec_pos_mlp = nn.Sequential(
            nn.Linear(3, cfg.decoder_dim), nn.GELU(), nn.Linear(cfg.decoder_dim, cfg.decoder_dim)
        )
        self.decoder = nn.ModuleList(
            [_Block(cfg.decoder_dim, max(1, cfg.num_heads // 2), cfg.mlp_ratio) for _ in range(cfg.decoder_depth)]
        )
        self.dec_norm = nn.LayerNorm(cfg.decoder_dim)
        self.head = nn.Linear(cfg.decoder_dim, self.patch_dim)

        # Train-only per-channel standardization buffers (never fit on val/test!)
        self.register_buffer("chan_mean", torch.zeros(cfg.in_chans))
        self.register_buffer("chan_std", torch.ones(cfg.in_chans))

    def set_train_norm(self, x_train: torch.Tensor) -> None:
        """Fit per-channel mean/std strictly on training tensor (B, T, C, H, W)."""
        mu = x_train.mean(dim=(0, 1, 3, 4))
        sd = x_train.std(dim=(0, 1, 3, 4)).clamp_min(1e-4)
        self.chan_mean.copy_(mu)
        self.chan_std.copy_(sd)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.chan_mean.view(1, 1, -1, 1, 1)) / self.chan_std.view(1, 1, -1, 1, 1)

    def _denorm_patches(self, patches: torch.Tensor) -> torch.Tensor:
        b, n, _ = patches.shape
        c = self.cfg.in_chans
        v = self.cfg.patch_t * self.cfg.patch_h * self.cfg.patch_w
        p = patches.view(b, n, c, v)
        p = p * self.chan_std.view(1, 1, c, 1) + self.chan_mean.view(1, 1, c, 1)
        return p.view(b, n, self.patch_dim)

    def _coord_embed(
        self, tp: int, hp: int, wp: int, device: torch.device, dtype: torch.dtype, mlp: nn.Module
    ) -> torch.Tensor:
        tz = torch.linspace(-1.0, 1.0, tp, device=device, dtype=dtype)
        hy = torch.linspace(-1.0, 1.0, hp, device=device, dtype=dtype)
        wx = torch.linspace(-1.0, 1.0, wp, device=device, dtype=dtype)
        grid = torch.stack(torch.meshgrid(tz, hy, wx, indexing="ij"), dim=-1).reshape(-1, 3)
        return mlp(grid).unsqueeze(0)

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        b, t, c, h, w = x.shape
        pt, ph, pw = self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w
        tp, hp, wp = t // pt, h // ph, w // pw
        xc = x[:, : tp * pt, :, : hp * ph, : wp * pw]
        xc = xc.reshape(b, tp, pt, c, hp, ph, wp, pw).permute(0, 1, 4, 6, 3, 2, 5, 7)
        return xc.reshape(b, tp * hp * wp, self.patch_dim), (tp, hp, wp)

    def make_random_mask(self, b: int, n: int, mask_ratio: float, device: torch.device) -> torch.Tensor:
        """Exact fixed-count random boolean mask (True = masked, False = visible)."""
        k = max(1, min(n - 1, int(round(n * mask_ratio))))
        mask = torch.zeros((b, n), dtype=torch.bool, device=device)
        for i in range(b):
            idx = torch.randperm(n, device=device)[:k]
            mask[i, idx] = True
        return mask

    def _embed_all_tokens(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        xc = x_norm.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        emb = self.patch_embed(xc)
        _, _, tp, hp, wp = emb.shape
        tok = emb.flatten(2).transpose(1, 2)
        tok = tok + self._coord_embed(tp, hp, wp, tok.device, tok.dtype, self.pos_mlp)
        return tok, (tp, hp, wp)

    def encode_visible(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """True asymmetric encoder: drops masked tokens strictly BEFORE self-attention.

        Requires identical number of visible tokens per item in batch (true for fixed mask_ratio).
        Returns (enc_vis (B, N_vis, D), (tp, hp, wp)).
        """
        x_norm = self._norm(x)
        tok, grid = self._embed_all_tokens(x_norm)
        b, n, d = tok.shape
        vis_idx = (~mask).nonzero(as_tuple=False)
        vis_counts = (~mask).sum(dim=1)
        if int(vis_counts.min().item()) == int(vis_counts.max().item()):
            n_vis = int(vis_counts[0].item())
            idx = vis_idx[:, 1].view(b, n_vis)
            tok_vis = torch.gather(tok, 1, idx.unsqueeze(-1).expand(-1, -1, d))
            for blk in self.encoder:
                tok_vis = blk(tok_vis)
            return self.enc_norm(tok_vis), grid
        # Variable-count fallback: process each item with its visible tokens only
        outs = []
        for i in range(b):
            ti = tok[i : i + 1, ~mask[i], :]
            for blk in self.encoder:
                ti = blk(ti)
            outs.append(self.enc_norm(ti)[0])
        return torch.stack(outs, dim=0), grid

    def encode_full(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Unmasked inference path (downstream probes / contract encode())."""
        tok, grid = self._embed_all_tokens(self._norm(x))
        for blk in self.encoder:
            tok = blk(tok)
        return self.enc_norm(tok), grid

    def forward_mae(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_ratio: float | None = None,
    ) -> dict[str, torch.Tensor]:
        mr = self.cfg.mask_ratio if mask_ratio is None else float(mask_ratio)
        target_raw, (tp, hp, wp) = self.patchify(x)
        b, n, _ = target_raw.shape
        if mask is None:
            mask = self.make_random_mask(b, n, mr, x.device)

        # Normalize target using TRAIN statistics only
        target_norm, _ = self.patchify(self._norm(x))

        # Encode ONLY visible tokens
        enc_vis, _ = self.encode_visible(x, mask)
        dec_vis = self.enc_to_dec(enc_vis)

        # Reassemble full sequence with learned mask tokens at masked positions
        d_dec = self.cfg.decoder_dim
        dec_full = self.mask_token.expand(b, n, d_dec).clone()
        vis_counts = (~mask).sum(dim=1)
        if int(vis_counts.min().item()) == int(vis_counts.max().item()):
            idx = (~mask).nonzero(as_tuple=False)[:, 1].view(b, int(vis_counts[0].item()))
            dec_full.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, d_dec), dec_vis)
        else:
            for i in range(b):
                dec_full[i, ~mask[i], :] = dec_vis[i]

        dec_full = dec_full + self._coord_embed(tp, hp, wp, x.device, x.dtype, self.dec_pos_mlp)
        for blk in self.decoder:
            dec_full = blk(dec_full)
        pred_out = self.head(self.dec_norm(dec_full))

        c = self.cfg.in_chans
        v = self.cfg.patch_t * self.cfg.patch_h * self.cfg.patch_w
        fc = self.cfg.fire_channel
        cont_idx = [i for i in range(c) if i != fc]
        m_exp = mask.unsqueeze(-1).unsqueeze(-1).float()
        denom = (m_exp.sum() * v).clamp_min(1.0)

        if self.cfg.loss_mode == "normalized":
            pred_n = pred_out.view(b, n, c, v)
            targ_n = target_norm.view(b, n, c, v)
            # Channel weights (optionally downweight random cloud mask ch7 during training)
            ch_w = torch.ones(c, device=x.device, dtype=x.dtype)
            if c > 7:
                ch_w[7] = float(self.cfg.obs_channel_weight)
            w_cont = ch_w[cont_idx].view(1, 1, -1, 1)
            mse_loss = (((pred_n[:, :, cont_idx, :] - targ_n[:, :, cont_idx, :]) ** 2) * w_cont * m_exp).sum() / (
                denom * w_cont.sum().clamp_min(1e-6)
            )
            # Convert continuous predictions back to raw scale for apples-to-apples MSE reporting
            pred_raw = self._denorm_patches(pred_out)
            # Keep fire channel logits in raw output for BCE
            pred_raw_v = pred_raw.view(b, n, c, v)
            pred_raw_v[:, :, fc, :] = pred_n[:, :, fc, :]
            pred_raw_full = pred_raw_v.view(b, n, self.patch_dim)
            targ_raw_v = target_raw.view(b, n, c, v)
            raw_mse = (((pred_raw_v[:, :, cont_idx, :] - targ_raw_v[:, :, cont_idx, :]) ** 2) * m_exp).sum() / (
                denom * len(cont_idx)
            )
            fire_logit = pred_n[:, :, fc, :]
        else:
            pred_raw_v = pred_out.view(b, n, c, v)
            targ_raw_v = target_raw.view(b, n, c, v)
            mse_loss = (((pred_raw_v[:, :, cont_idx, :] - targ_raw_v[:, :, cont_idx, :]) ** 2) * m_exp).sum() / (
                denom * len(cont_idx)
            )
            raw_mse = mse_loss
            pred_raw_full = pred_out
            fire_logit = pred_raw_v[:, :, fc, :]

        if fc < c:
            bce = F.binary_cross_entropy_with_logits(
                fire_logit, target_raw.view(b, n, c, v)[:, :, fc, :].clamp(0.0, 1.0), reduction="none"
            )
            fire_bce = (bce * m_exp.squeeze(2)).sum() / denom
        else:
            fire_bce = torch.tensor(0.0, device=x.device)

        total_loss = mse_loss + float(self.cfg.fire_bce_weight) * fire_bce
        return {
            "loss": total_loss,
            "mse_loss": mse_loss,
            "raw_mse": raw_mse,
            "bce": fire_bce,
            "pred_raw": pred_raw_full,
            "target_raw": target_raw,
            "mask": mask,
            "fire_logit": fire_logit,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Export-friendly forward returning pooled latent embedding (B, D)."""
        tok, _ = self.encode_full(x)
        return tok.mean(dim=1)

    @torch.no_grad()
    def encode(
        self,
        landscape_tensor: np.ndarray,
        weather_window: np.ndarray,
        fire_history: np.ndarray,
        obs_masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        _, r, c = landscape_tensor.shape
        t = weather_window.shape[0]
        x = np.zeros((1, t, self.cfg.in_chans, r, c), dtype=np.float32)
        for ti in range(t):
            x[0, ti, 0] = landscape_tensor[0]
            x[0, ti, 1] = landscape_tensor[1] if landscape_tensor.shape[0] > 1 else 0.0
            x[0, ti, 2] = landscape_tensor[2] if landscape_tensor.shape[0] > 2 else 0.0
            x[0, ti, 3] = float(weather_window[ti, 0]) / 15.0
            x[0, ti, 4] = float(weather_window[ti, 1]) if weather_window.shape[1] > 1 else 0.0
            x[0, ti, 5] = float(weather_window[ti, 2]) if weather_window.shape[1] > 2 else 0.0
            x[0, ti, 6] = (fire_history[ti] >= 1).astype(np.float32)
            x[0, ti, 7] = obs_masks[ti].astype(np.float32)
        tok, (tp, hp, wp) = self.encode_full(torch.from_numpy(x))
        grid = tok[0].view(tp, hp, wp, -1).mean(dim=0).permute(2, 0, 1).unsqueeze(0)
        cell = F.interpolate(grid, size=(r, c), mode="bilinear", align_corners=False)[0].cpu().numpy().astype(np.float32)
        return tok[0].cpu().numpy().astype(np.float32), cell
