"""Deterministic seeding, provenance, FLOPs estimate, checksums, and artifact helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def get_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def config_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def save_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def write_checksums(artifact_dir: Path) -> Path:
    lines = []
    for p in sorted(artifact_dir.iterdir()):
        if p.is_file() and p.name != "checksums.sha256":
            lines.append(f"{sha256_file(p)}  {p.name}")
    out = artifact_dir / "checksums.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_scaling_record(
    model: str,
    data_size: int,
    compute: str,
    metric: Mapping[str, float],
    split: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "data_size": int(data_size),
        "compute": compute,
        "metric": dict(metric),
        "split": split,
        "seed": int(seed),
    }


@dataclass
class UncertaintyWrapper:
    """Contract UncertaintyWrapper with OOD score and physics/default fallback."""

    predict_fn: Any
    fallback_fn: Any
    train_mean: np.ndarray
    train_std: np.ndarray
    ood_threshold: float = 4.0

    def predict(self, x: np.ndarray, alpha: float = 0.1) -> dict[str, Any]:
        x_arr = np.asarray(x, dtype=np.float32)
        denom = np.where(self.train_std > 1e-6, self.train_std, 1.0)
        z = np.abs((x_arr - self.train_mean) / denom)
        ood_score = float(np.mean(z))
        if ood_score > self.ood_threshold:
            fb = self.fallback_fn(x_arr)
            return {
                "mean": fb["mean"],
                "interval": (fb["low"], fb["high"]),
                "alpha": alpha,
                "ood_score": ood_score,
                "used_fallback": True,
            }
        pred = self.predict_fn(x_arr, alpha)
        return {
            "mean": pred["mean"],
            "interval": (pred["low"], pred["high"]),
            "alpha": alpha,
            "ood_score": ood_score,
            "used_fallback": False,
        }


def save_calibration_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
    title: str,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    sg = np.maximum(np.asarray(sigma, dtype=np.float64).ravel(), 1e-6)
    z_levels = np.array([0.674, 1.036, 1.282, 1.645, 1.960, 2.576])
    nominal = np.array([0.50, 0.70, 0.80, 0.90, 0.95, 0.99])
    empirical = np.array([np.mean(np.abs(yt - yp) <= z * sg) for z in z_levels])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#7f8c8d", label="Ideal calibration")
    ax.plot(nominal, empirical, "o-", color="#1f7a5c", label="Model empirical")
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title(f"{title} [simulated-trained]")
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
