"""Model 7: PosteriorGenerator — conditional rectified flow-matching denoiser.

Generates fine active-fire probability/mask samples given:
  coarse_obs (R, C), obs_mask (R, C) [1=observed, 0=unobserved NEVER no-fire!], ros_norm (R, C)
Supports observation-operator guidance at sampling strictly on OBSERVED cells.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PosteriorGenerator(nn.Module):
    """Conditional flow-matching velocity network v_theta(x_t, t | coarse_obs, obs_mask, ros_norm)."""

    def __init__(self, cond_chans: int = 3, hidden_ch: int = 32) -> None:
        super().__init__()
        # Input channels: x_t (1) + t_plane (1) + cond (3: coarse_obs, obs_mask, ros_norm) = 5
        in_ch = 2 + cond_chans
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(min(4, hidden_ch), hidden_ch),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(min(4, hidden_ch), hidden_ch),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(min(4, hidden_ch), hidden_ch),
            nn.GELU(),
            nn.Conv2d(hidden_ch, 1, kernel_size=1),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x_t: (B, 1, R, C), t: (B,) in [0, 1], cond: (B, 3, R, C)
        b, _, r, c = x_t.shape
        t_plane = t.view(b, 1, 1, 1).expand(b, 1, r, c)
        return self.net(torch.cat([x_t, t_plane, cond], dim=1))

    def flow_matching_loss(self, x1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Rectified flow matching: x_t = (1-t)*x0 + t*x1, target velocity = x1 - x0."""
        b = x1.shape[0]
        t = torch.rand(b, device=x1.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        tb = t.view(b, 1, 1, 1)
        x_t = (1.0 - tb) * x0 + tb * x1
        v_targ = x1 - x0
        v_pred = self.forward(x_t, t, cond)
        return F.mse_loss(v_pred, v_targ)

    def sample(
        self,
        coarse_obs: np.ndarray,
        obs_mask: np.ndarray,
        ros_norm: np.ndarray,
        n_samples: int = 8,
        n_steps: int = 12,
        obs_guidance: float = 0.6,
        seed: int = 42,
    ) -> np.ndarray:
        """Euler flow sampling with observation-operator guidance on OBSERVED cells ONLY."""
        self.eval()
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        r, c = coarse_obs.shape
        cond_np = np.stack([coarse_obs, obs_mask, ros_norm], axis=0).astype(np.float32)
        cond = torch.from_numpy(cond_np).unsqueeze(0).expand(n_samples, -1, -1, -1)
        y_obs = torch.from_numpy(coarse_obs.astype(np.float32)).view(1, 1, r, c)
        m_obs = torch.from_numpy(obs_mask.astype(np.float32)).view(1, 1, r, c)  # 1=observed ONLY

        x = torch.randn((n_samples, 1, r, c), generator=g)
        dt = 1.0 / float(max(1, n_steps))
        for step in range(n_steps):
            t_val = torch.full((n_samples,), (step + 0.5) * dt)
            with torch.no_grad():
                v = self.forward(x, t_val, cond)
            x = x + dt * v
            # Observation-operator guidance strictly where obs_mask == 1 (NEVER on unobserved cells!)
            if obs_guidance > 0.0:
                x = x - (obs_guidance * dt) * m_obs * (torch.sigmoid(x) - y_obs)
        return torch.clamp(x.squeeze(1), 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
