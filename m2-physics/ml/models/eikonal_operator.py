"""Model 5: EikonalOperator — compact U-Net neural operator for anisotropic arrival fields.

Contract:
  predict(features (7, R, C)) -> arrival_min (R, C) f32
Input channels (7):
  [0] ros_base_norm, [1] wind_x, [2] wind_y, [3] slope_x, [4] slope_y,
  [5] barrier_mask, [6] dist_to_ignition_norm
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(min(4, c_out), c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(min(4, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EikonalOperator(nn.Module):
    def __init__(self, in_chans: int = 7, base_ch: int = 24, max_time: float = 150.0) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.max_time = float(max_time)
        self.enc1 = _ConvBlock(in_chans, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.bot = _ConvBlock(base_ch * 2, base_ch * 4)
        self.dec2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 7, R, C) -> arrival_min (B, R, C) >= 0
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        # Positive softplus output scaled to realistic minute horizon
        return F.softplus(self.head(d1).squeeze(1)) * 10.0

    @torch.no_grad()
    def predict(self, features: np.ndarray) -> np.ndarray:
        self.eval()
        xt = torch.from_numpy(np.asarray(features, dtype=np.float32)).unsqueeze(0)
        return self.forward(xt)[0].cpu().numpy().astype(np.float32)


def pack_operator_inputs(
    ros_base: np.ndarray,
    wind_xy: tuple[float, float],
    slope_xy: np.ndarray,
    barrier: np.ndarray,
    ign: tuple[int, int],
    cell_m: float = 50.0,
) -> np.ndarray:
    rows, cols = ros_base.shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    dist = np.hypot(yy - float(ign[0]), xx - float(ign[1])) * (float(cell_m) / 500.0)
    wx = np.full((rows, cols), float(wind_xy[0]), dtype=np.float32)
    wy = np.full((rows, cols), float(wind_xy[1]), dtype=np.float32)
    return np.stack([
        (ros_base / 5.0).astype(np.float32),
        wx,
        wy,
        slope_xy[0].astype(np.float32),
        slope_xy[1].astype(np.float32),
        barrier.astype(np.float32),
        dist.astype(np.float32),
    ], axis=0)


def eikonal_operator_loss(
    pred: torch.Tensor,      # (B, R, C)
    target: torch.Tensor,    # (B, R, C)
    ros_base: torch.Tensor,  # (B, R, C) raw m/min
    barrier: torch.Tensor,   # (B, R, C)
    ign_mask: torch.Tensor,  # (B, R, C) bool
    cell_m: float = 50.0,
    res_weight: float = 0.05,
    ign_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Supervised masked L1/MSE + weak isotropic eikonal residual |grad T| * R - 1 + ignition anchoring."""
    valid = (barrier < 0.5) & (target < 500.0)
    denom = valid.float().sum().clamp_min(1.0)
    sup_l1 = (torch.abs(pred - target) * valid.float()).sum() / denom
    sup_mse = (((pred - target) ** 2) * valid.float()).sum() / denom

    # Weak finite-difference eikonal residual on valid interior cells
    dt_y = (pred[:, 1:, :] - pred[:, :-1, :]) / float(cell_m)
    dt_x = (pred[:, :, 1:] - pred[:, :, :-1]) / float(cell_m)
    v_y = valid[:, 1:, :] & valid[:, :-1, :]
    v_x = valid[:, :, 1:] & valid[:, :, :-1]
    r_y = 0.5 * (ros_base[:, 1:, :] + ros_base[:, :-1, :])
    r_x = 0.5 * (ros_base[:, :, 1:] + ros_base[:, :, :-1])
    gy = dt_y[:, :, :-1] * r_y[:, :, :-1]
    gx = dt_x[:, :-1, :] * r_x[:, :-1, :]
    v_int = v_y[:, :, :-1] & v_x[:, :-1, :]
    grad_norm = torch.sqrt(gx * gx + gy * gy + 1e-6)
    eik_res = ((grad_norm - 1.0).pow(2) * v_int.float()).sum() / v_int.float().sum().clamp_min(1.0)

    # Anchor ignition cells near 0
    ign_pen = (pred.pow(2) * ign_mask.float()).sum() / ign_mask.float().sum().clamp_min(1.0)
    loss = sup_l1 + res_weight * eik_res + ign_weight * ign_pen
    return {"loss": loss, "sup_l1": sup_l1, "sup_mse": sup_mse, "eik_res": eik_res}
