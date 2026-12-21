"""Model 4: FireNP — Attentive Conditional Neural Process for ROS multiplier.

Contract:
  adapt(context=[{cell_features, observed_arrival_min}], query_features)
  -> {mult_mean, mult_sigma}   (in-context, ZERO gradient steps at test time)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FireNP(nn.Module):
    def __init__(self, feat_dim: int = 4, hidden_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.ctx_enc = nn.Sequential(
            nn.Linear(feat_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.q_proj = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.k_proj = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(feat_dim + hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # mean residual + log_sigma
        )

    def forward(
        self,
        ctx_x: torch.Tensor,  # (B, K, F)
        ctx_y: torch.Tensor,  # (B, K, 1)
        qry_x: torch.Tensor,  # (B, Q, F)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.ctx_enc(torch.cat([ctx_x, ctx_y], dim=-1))  # (B, K, H)
        global_r = v.mean(dim=1, keepdim=True).expand(-1, qry_x.shape[1], -1)
        q = self.q_proj(qry_x)
        k = self.k_proj(ctx_x)
        local_r, _ = self.cross_attn(q, k, v, need_weights=False)
        out = self.decoder(torch.cat([qry_x, local_r, global_r], dim=-1))
        mult_mean = 1.0 + out[..., 0]  # residual centered on physics baseline 1.0
        mult_sigma = 0.05 + F.softplus(out[..., 1])
        return mult_mean, mult_sigma

    @torch.no_grad()
    def adapt(
        self,
        context: Sequence[dict[str, object]],
        query_features: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """In-context adaptation with zero gradient steps."""
        self.eval()
        qx = np.asarray(query_features, dtype=np.float32)
        if len(context) == 0:
            return {
                "mult_mean": np.ones(qx.shape[0], dtype=np.float32),
                "mult_sigma": np.full(qx.shape[0], 0.35, dtype=np.float32),
            }
        cx = np.stack([np.asarray(c["cell_features"], dtype=np.float32) for c in context], axis=0)
        cy = np.array([[float(c["observed_arrival_min"])] for c in context], dtype=np.float32)
        mean, sigma = self.forward(
            torch.from_numpy(cx).unsqueeze(0),
            torch.from_numpy(cy).unsqueeze(0),
            torch.from_numpy(qx).unsqueeze(0),
        )
        return {
            "mult_mean": mean[0].cpu().numpy().astype(np.float32),
            "mult_sigma": sigma[0].cpu().numpy().astype(np.float32),
        }


def gaussian_nll(mean: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    var = sigma.pow(2).clamp_min(1e-4)
    return 0.5 * (torch.log(var) + (target - mean).pow(2) / var).mean()


def sample_synthetic_ros_tasks(
    n_tasks: int,
    n_cells: int = 64,
    feat_dim: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate meta-learning tasks with random hidden ROS multiplier fields (smooth + fuel + patchy)."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_tasks, n_cells, feat_dim), dtype=np.float32)
    ys = np.zeros((n_tasks, n_cells, 1), dtype=np.float32)
    side = max(2, int(np.sqrt(n_cells)))
    coords = np.stack(
        np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    if coords.shape[0] < n_cells:
        extra = rng.uniform(-1, 1, size=(n_cells - coords.shape[0], 2))
        coords = np.concatenate([coords, extra], axis=0)
    coords = coords[:n_cells].astype(np.float32)

    for i in range(n_tasks):
        fuel = rng.uniform(-1.0, 1.0, size=(n_cells, 1)).astype(np.float32)
        moist = rng.uniform(-1.0, 1.0, size=(n_cells, 1)).astype(np.float32)
        xs[i] = np.concatenate([coords, fuel, moist], axis=-1)

        # Random hidden smooth + fuel-dependent + patchy multiplier
        w_f = float(rng.uniform(-0.35, 0.45))
        w_m = float(rng.uniform(-0.30, 0.20))
        bias = float(rng.uniform(0.65, 1.45))
        cx, cy = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6))
        patch = 0.35 * np.exp(-(((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2) / 0.35))
        smooth = 0.15 * np.sin(2.0 * coords[:, 0] + float(rng.uniform(0, 3.14)))
        y = bias + w_f * fuel[:, 0] + w_m * moist[:, 0] + patch + smooth + rng.normal(0.0, 0.04, n_cells)
        ys[i, :, 0] = np.clip(y, 0.25, 2.5).astype(np.float32)
    return xs, ys
