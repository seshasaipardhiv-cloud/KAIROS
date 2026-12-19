"""Model 3: RegimeEncoder — TS2Vec-style contrastive weather-window encoder.

Contract:
  encode(weather_window) -> embedding (D,)
  regime(window) -> id (int)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DilatedResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int) -> None:
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=pad, dilation=dilation)
        self.norm = nn.GroupNorm(min(4, ch), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.conv1(x)))
        h = self.conv2(h)
        return F.gelu(x + h)


class RegimeEncoder(nn.Module):
    def __init__(self, in_chans: int = 6, hidden_dim: int = 48, embed_dim: int = 32, n_regimes: int = 4) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.n_regimes = n_regimes
        self.stem = nn.Conv1d(in_chans, hidden_dim, kernel_size=1)
        self.blocks = nn.Sequential(
            _DilatedResBlock(hidden_dim, dilation=1),
            _DilatedResBlock(hidden_dim, dilation=2),
            _DilatedResBlock(hidden_dim, dilation=4),
        )
        self.head = nn.Linear(hidden_dim, embed_dim)
        self.register_buffer("centroids", torch.zeros(n_regimes, embed_dim))
        self.register_buffer("feat_mean", torch.zeros(in_chans))
        self.register_buffer("feat_std", torch.ones(in_chans))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feat_mean.view(1, 1, -1)) / self.feat_std.view(1, 1, -1).clamp_min(1e-5)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        # window: (B, T, C) -> L2-normalized embedding (B, D)
        xn = self._normalize(window).transpose(1, 2)  # (B, C, T)
        h = self.blocks(self.stem(xn))
        pooled = h.mean(dim=-1)
        return F.normalize(self.head(pooled), dim=-1)

    @torch.no_grad()
    def encode(self, weather_window: np.ndarray) -> np.ndarray:
        self.eval()
        xt = torch.from_numpy(np.asarray(weather_window, dtype=np.float32)).unsqueeze(0)
        return self.forward(xt)[0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def regime(self, weather_window: np.ndarray) -> int:
        emb = torch.from_numpy(self.encode(weather_window)).unsqueeze(0)
        dists = torch.cdist(emb, self.centroids)
        return int(torch.argmin(dists, dim=1).item())


def augment_weather_window(x: torch.Tensor, noise_std: float = 0.12, amp_jitter: float = 0.08) -> torch.Tensor:
    """Regime-preserving augmentations: Gaussian noise, small time shift, amplitude jitter."""
    out = x.clone()
    out = out + torch.randn_like(out) * noise_std
    scale = 1.0 + (torch.rand((out.shape[0], 1, out.shape[2]), device=out.device) * 2.0 - 1.0) * amp_jitter
    out = out * scale
    shift = int(torch.randint(-1, 2, (1,)).item())
    if shift != 0:
        out = torch.roll(out, shifts=shift, dims=1)
    return out


def infonce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    logits = (z1 @ z2.t()) / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
