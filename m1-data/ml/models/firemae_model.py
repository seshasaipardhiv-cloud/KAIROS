"""Model 1: FireMAE — spatiotemporal masked autoencoder (CPU/GPU tier-scalable)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MaskStrategy = Literal["random", "block", "whole_time_slice", "sensor_coarse", "unobserved_region"]


@dataclass
class FireMAEConfig:
    in_chans: int = 8
    patch_t: int = 3
    patch_h: int = 8
    patch_w: int = 8
    embed_dim: int = 256
    depth: int = 6
    num_heads: int = 8
    decoder_dim: int = 128
    decoder_depth: int = 2
    mlp_ratio: float = 4.0
    compute_tier: str = "T0"


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class FireMAE(nn.Module):
    """Spatiotemporal MAE operating on (B, T, C, H, W) tensors.

    Implements contract backbone interface:
      encode(landscape_tensor (C_l,r,c), weather_window (T,C_w), fire_history (T,r,c), obs_masks)
      -> (latent_tokens (N, D), cell_features (D, r, c))
    """

    def __init__(self, cfg: FireMAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_dim = cfg.in_chans * cfg.patch_t * cfg.patch_h * cfg.patch_w
        self.patch_embed = nn.Conv3d(
            cfg.in_chans,
            cfg.embed_dim,
            kernel_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w),
            stride=(cfg.patch_t, cfg.patch_h, cfg.patch_w),
        )
        self.pos_mlp = nn.Sequential(nn.Linear(3, cfg.embed_dim), nn.GELU(), nn.Linear(cfg.embed_dim, cfg.embed_dim))
        self.encoder = nn.ModuleList([_TransformerBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.enc_norm = nn.LayerNorm(cfg.embed_dim)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_dim))
        self.enc_to_dec = nn.Linear(cfg.embed_dim, cfg.decoder_dim)
        self.dec_pos_mlp = nn.Sequential(nn.Linear(3, cfg.decoder_dim), nn.GELU(), nn.Linear(3 if False else cfg.decoder_dim, cfg.decoder_dim))
        self.decoder = nn.ModuleList([_TransformerBlock(cfg.decoder_dim, max(1, cfg.num_heads // 2), 2.0) for _ in range(cfg.decoder_depth)])
        self.dec_norm = nn.LayerNorm(cfg.decoder_dim)
        self.head = nn.Linear(cfg.decoder_dim, self.patch_dim)
        self.proj = nn.Linear(cfg.embed_dim, 64)

    def _coord_embed(self, tp: int, hp: int, wp: int, device: torch.device, dtype: torch.dtype, mlp: nn.Module) -> torch.Tensor:
        tz = torch.linspace(-1.0, 1.0, tp, device=device, dtype=dtype)
        hy = torch.linspace(-1.0, 1.0, hp, device=device, dtype=dtype)
        wx = torch.linspace(-1.0, 1.0, wp, device=device, dtype=dtype)
        grid = torch.stack(torch.meshgrid(tz, hy, wx, indexing="ij"), dim=-1).reshape(-1, 3)
        return mlp(grid).unsqueeze(0)

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        pt, ph, pw = self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w
        tp, hp, wp = t // pt, h // ph, w // pw
        xc = x[:, : tp * pt, :, : hp * ph, : wp * pw]
        xc = xc.reshape(b, tp, pt, c, hp, ph, wp, pw).permute(0, 1, 4, 6, 3, 2, 5, 7)
        return xc.reshape(b, tp * hp * wp, self.patch_dim), (tp, hp, wp)

    def build_mask(
        self,
        b: int,
        tp: int,
        hp: int,
        wp: int,
        strategy: MaskStrategy,
        device: torch.device,
        mask_ratio: float = 0.6,
        obs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = tp * hp * wp
        mask = torch.zeros((b, n), dtype=torch.bool, device=device)
        if strategy == "random":
            k = max(1, int(n * mask_ratio))
            for i in range(b):
                idx = torch.randperm(n, device=device)[:k]
                mask[i, idx] = True
        elif strategy == "block":
            m3 = mask.view(b, tp, hp, wp)
            bh = max(1, hp // 2)
            bw = max(1, wp // 2)
            r0 = int(torch.randint(0, max(1, hp - bh + 1), (1,), device=device).item())
            c0 = int(torch.randint(0, max(1, wp - bw + 1), (1,), device=device).item())
            m3[:, :, r0 : r0 + bh, c0 : c0 + bw] = True
            mask = m3.reshape(b, n)
        elif strategy == "whole_time_slice":
            m3 = mask.view(b, tp, hp, wp)
            t0 = int(torch.randint(0, tp, (1,), device=device).item())
            m3[:, t0, :, :] = True
            mask = m3.reshape(b, n)
        elif strategy == "sensor_coarse":
            m3 = mask.view(b, tp, hp, wp)
            m3[:, :, ::2, ::2] = True
            mask = m3.reshape(b, n)
        elif strategy == "unobserved_region" and obs_mask is not None:
            # obs_mask: (B, T, H, W), 0 = unobserved
            pt, ph, pw = self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w
            pooled = F.avg_pool3d(
                obs_mask[:, : tp * pt, : hp * ph, : wp * pw].unsqueeze(1),
                kernel_size=(pt, ph, pw),
                stride=(pt, ph, pw),
            ).squeeze(1)
            mask = (pooled < 0.75).reshape(b, n)
            if not mask.any():
                mask[:, : max(1, n // 3)] = True
        else:
            mask[:, : max(1, n // 2)] = True
        return mask

    def encode_tokens(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        # x: (B, T, C, H, W) -> tokens (B, N, D)
        xc = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        emb = self.patch_embed(xc)
        b, d, tp, hp, wp = emb.shape
        tok = emb.flatten(2).transpose(1, 2)
        if mask is not None:
            # Replace masked patch embeddings BEFORE encoder self-attention (prevents target leakage)
            tok = torch.where(mask.unsqueeze(-1), torch.zeros_like(tok), tok)
        tok = tok + self._coord_embed(tp, hp, wp, tok.device, tok.dtype, self.pos_mlp)
        for blk in self.encoder:
            if mask is not None:
                tok = torch.where(mask.unsqueeze(-1), torch.zeros_like(tok), tok)
            tok = blk(tok)
        return self.enc_norm(tok), (tp, hp, wp)

    def forward_mae(
        self,
        x: torch.Tensor,
        strategy: MaskStrategy = "random",
        mask_ratio: float = 0.6,
        fire_channel: int = 6,
    ) -> dict[str, torch.Tensor]:
        target, (tp, hp, wp) = self.patchify(x)
        b, n, _ = target.shape
        obs_m = x[:, :, 7, :, :] if x.shape[2] > 7 else None
        mask = self.build_mask(b, tp, hp, wp, strategy, x.device, mask_ratio=mask_ratio, obs_mask=obs_m)

        # Zero masked patches strictly before encoder self-attention (no target leakage)
        tok, _ = self.encode_tokens(x, mask=mask)
        dec_in = self.enc_to_dec(tok)
        m_tok = self.mask_token.expand(b, n, -1)
        dec_in = torch.where(mask.unsqueeze(-1), m_tok, dec_in)
        dec_in = dec_in + self._coord_embed(tp, hp, wp, x.device, x.dtype, self.dec_pos_mlp)
        for blk in self.decoder:
            dec_in = blk(dec_in)
        pred = self.head(self.dec_norm(dec_in))

        # Split continuous vs fire-state channel loss on masked patches
        pt, ph, pw = self.cfg.patch_t, self.cfg.patch_h, self.cfg.patch_w
        c = self.cfg.in_chans
        pred_c = pred.view(b, n, c, pt * ph * pw)
        targ_c = target.view(b, n, c, pt * ph * pw)
        m_exp = mask.unsqueeze(-1).unsqueeze(-1)
        denom = m_exp.sum().clamp_min(1.0)

        cont_idx = [i for i in range(c) if i != fire_channel]
        mse = ((pred_c[:, :, cont_idx, :] - targ_c[:, :, cont_idx, :]) ** 2 * m_exp).sum() / (denom * len(cont_idx) * pt * ph * pw)
        if fire_channel < c:
            bce = F.binary_cross_entropy_with_logits(
                pred_c[:, :, fire_channel, :], targ_c[:, :, fire_channel, :].clamp(0.0, 1.0), reduction="none"
            )
            fire_bce = (bce * m_exp.squeeze(2)).sum() / (denom * pt * ph * pw)
        else:
            fire_bce = torch.tensor(0.0, device=x.device)

        emb_pool = F.normalize(self.proj(tok.mean(dim=1)), dim=-1)
        return {"loss": mse + 0.25 * fire_bce, "mse": mse, "bce": fire_bce, "pred": pred, "target": target, "mask": mask, "emb": emb_pool}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ONNX/TorchScript-friendly forward returning pooled latent representation (B, D)."""
        tok, _ = self.encode_tokens(x)
        return tok.mean(dim=1)

    @torch.no_grad()
    def encode(
        self,
        landscape_tensor: np.ndarray,
        weather_window: np.ndarray,
        fire_history: np.ndarray,
        obs_masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Contract backbone API returning (latent_tokens (N, D), cell_features (D, r, c))."""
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

        xt = torch.from_numpy(x)
        tok, (tp, hp, wp) = self.encode_tokens(xt)
        tokens_np = tok[0].cpu().numpy().astype(np.float32)
        grid = tok[0].view(tp, hp, wp, -1).mean(dim=0).permute(2, 0, 1).unsqueeze(0)  # (1, D, hp, wp)
        cell = F.interpolate(grid, size=(r, c), mode="bilinear", align_corners=False)[0].cpu().numpy().astype(np.float32)
        return tokens_np, cell
