"""Out-of-distribution (OOD) detector with deterministic physics/heuristic fallback (ML Rule v2 #8)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OODDetector:
    """Diagonal-Mahalanobis / max z-score OOD detector fit strictly on training feature vectors."""

    mean: np.ndarray
    std: np.ndarray
    max_z_threshold: float = 4.0
    mean_z2_threshold: float = 6.0

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        quantile: float = 0.995,
        margin: float = 1.5,
        min_std: float = 1e-3,
    ) -> "OODDetector":
        if not (0.0 <= float(quantile) <= 1.0):
            raise ValueError(f"quantile must be in [0, 1], got {quantile}")
        if float(margin) <= 0.0 or not np.isfinite(float(margin)):
            raise ValueError(f"margin must be finite positive, got {margin}")
        x = np.asarray(features, dtype=np.float64)
        if x.size == 0:
            raise ValueError("Cannot fit OODDetector on empty features")
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if not np.all(np.isfinite(x)):
            raise ValueError("OODDetector.fit requires finite features")
        mu = np.mean(x, axis=0)
        sd = np.maximum(np.std(x, axis=0), max(float(min_std), 1e-6))
        z = np.abs((x - mu) / sd)
        max_z = np.max(z, axis=1)
        mean_z2 = np.mean(z ** 2, axis=1)
        q_max = float(np.quantile(max_z, quantile))
        q_m2 = float(np.quantile(mean_z2, quantile))
        return cls(
            mean=mu.astype(np.float32),
            std=sd.astype(np.float32),
            max_z_threshold=max(4.0, q_max * margin),
            mean_z2_threshold=max(6.0, q_m2 * margin),
        )

    def score(self, x: np.ndarray) -> tuple[float, float, bool]:
        """Return (max_abs_z, mean_z2, is_ood)."""
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size != self.mean.size or np.any(~np.isfinite(arr)):
            return float("inf"), float("inf"), True
        z = np.abs((arr - self.mean) / self.std)
        max_z = float(np.max(z))
        mean_z2 = float(np.mean(z ** 2))
        is_ood = (max_z > self.max_z_threshold) or (mean_z2 > self.mean_z2_threshold)
        return max_z, mean_z2, bool(is_ood)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "max_z_threshold": float(self.max_z_threshold),
            "mean_z2_threshold": float(self.mean_z2_threshold),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OODDetector":
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
        if mean.shape != std.shape or mean.ndim != 1 or mean.size == 0:
            raise ValueError(f"Invalid OODDetector mean/std shapes: {mean.shape} vs {std.shape}")
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
            raise ValueError("OODDetector mean/std must be finite with std > 0")
        return cls(
            mean=mean,
            std=std,
            max_z_threshold=float(data["max_z_threshold"]),
            mean_z2_threshold=float(data["mean_z2_threshold"]),
        )
