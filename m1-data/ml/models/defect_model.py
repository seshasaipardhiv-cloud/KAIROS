"""Model 2: DataDefectModel — compact U-Net detector + learned inpainter.

Contract:
  detect(layers) -> {defect_prob (r, c), kind_logits (num_kinds,)}
  inpaint(layers, mask) -> layers
K3 invariant: never auto-deletes data; only flags and modulates trust map.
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


class DataDefectModel(nn.Module):
    def __init__(self, in_chans: int = 4, base_ch: int = 24, num_kinds: int = 7) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.num_kinds = num_kinds
        self.enc1 = _ConvBlock(in_chans, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.bottleneck = _ConvBlock(base_ch * 2, base_ch * 4)
        self.dec2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)

        self.defect_head = nn.Conv2d(base_ch, 1, kernel_size=1)
        self.inpaint_head = nn.Conv2d(base_ch, in_chans, kernel_size=1)
        self.kind_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base_ch * 4, num_kinds))

    def forward_all(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Clamp extreme sentinels so gradients stay finite while preserving signal
        x_s = torch.clamp(torch.nan_to_num(x, nan=-5.0, posinf=5.0, neginf=-5.0), -10.0, 10.0)
        e1 = self.enc1(x_s)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        defect_logit = self.defect_head(d1).squeeze(1)
        kind_logits = self.kind_head(b)
        reconstructed = self.inpaint_head(d1)
        return defect_logit, kind_logits, reconstructed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Export-friendly forward returning defect probability map (B, R, C)."""
        d_logit, _, _ = self.forward_all(x)
        return torch.sigmoid(d_logit)

    @torch.no_grad()
    def detect(self, layers: np.ndarray) -> dict[str, np.ndarray]:
        self.eval()
        xt = torch.from_numpy(np.asarray(layers, dtype=np.float32)).unsqueeze(0)
        d_logit, k_logits, _ = self.forward_all(xt)
        return {
            "defect_prob": torch.sigmoid(d_logit)[0].cpu().numpy().astype(np.float32),
            "kind_logits": k_logits[0].cpu().numpy().astype(np.float32),
        }

    @torch.no_grad()
    def inpaint(self, layers: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """Fill masked cells (valid_mask==0) with learned reconstruction; keep observed intact."""
        self.eval()
        arr = np.asarray(layers, dtype=np.float32)
        vm = np.asarray(valid_mask, dtype=np.float32)
        masked = arr * vm[None, :, :]
        _, _, recon = self.forward_all(torch.from_numpy(masked).unsqueeze(0))
        rec_np = recon[0].cpu().numpy().astype(np.float32)
        return np.where(vm[None, :, :] > 0.5, arr, rec_np).astype(np.float32)


def modulate_trust(trust: np.ndarray, defect_prob: np.ndarray, strength: float = 0.8) -> np.ndarray:
    """K3-compliant trust modulation: never deletes cells, only attenuates trust in [0, 1]."""
    return np.clip(np.asarray(trust, dtype=np.float32) * (1.0 - strength * np.asarray(defect_prob, dtype=np.float32)), 0.0, 1.0).astype(np.float32)
