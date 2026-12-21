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
    # Enforce deterministic algorithms where supported (warn_only avoids hard crash on CPU ops without det impl)
    torch.use_deterministic_algorithms(True, warn_only=True)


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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def split_conformal_scale(
    cal_abs_resids: np.ndarray,
    cal_sigma: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Finite-sample split-conformal multiplicative scale q_hat for normalized residuals |r|/sigma."""
    r = np.asarray(cal_abs_resids, dtype=np.float64).ravel()
    s = np.maximum(np.asarray(cal_sigma, dtype=np.float64).ravel(), 1e-6)
    n = r.size
    if n == 0:
        return 1.6448536269514722
    scores = np.sort(r / s)
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    idx = max(rank - 1, 0)
    return float(scores[idx])


def task_level_conformal_scale(
    task_abs_resids: list[np.ndarray] | tuple[np.ndarray, ...],
    task_sigmas: list[np.ndarray] | tuple[np.ndarray, ...],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Group-level (task-exchangeable) split-conformal multiplicative scale.

    Each task i contributes one score: S_i = max_j |r_{i,j}| / max(sigma_{i,j}, 1e-6).
    Rank = ceil((n_tasks + 1) * (1 - alpha)).
    If rank > n_tasks, q_hat = +inf (finite-sample guarantee requires infinite interval).
    """
    if len(task_abs_resids) != len(task_sigmas):
        raise ValueError("task_abs_resids and task_sigmas must have equal length")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    n_tasks = len(task_abs_resids)
    rank = int(np.ceil((n_tasks + 1) * (1.0 - alpha)))
    if n_tasks == 0 or rank > n_tasks:
        return {
            "q_hat": float("inf"),
            "rank": rank,
            "n_tasks": n_tasks,
            "alpha": float(alpha),
            "infinite": True,
        }
    scores = []
    for r_i, s_i in zip(task_abs_resids, task_sigmas):
        ra = np.asarray(r_i, dtype=np.float64).ravel()
        sa = np.maximum(np.asarray(s_i, dtype=np.float64).ravel(), 1e-6)
        if ra.size == 0 or ra.size != sa.size:
            raise ValueError("Each task must have non-empty matching residual and sigma arrays")
        scores.append(float(np.max(ra / sa)))
    scores_sorted = np.sort(np.asarray(scores, dtype=np.float64))
    q_hat = float(scores_sorted[max(rank - 1, 0)])
    return {
        "q_hat": q_hat,
        "rank": rank,
        "n_tasks": n_tasks,
        "alpha": float(alpha),
        "infinite": False,
    }


def task_cluster_ci(
    task_values: np.ndarray | list[float],
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Cluster-robust CLT 95% CI over independent task-level summaries (clamped to [0, 1])."""
    arr = np.asarray(task_values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return (0.0, 1.0)
    if n == 1:
        v = float(np.clip(arr[0], 0.0, 1.0))
        return (round(v, 4), round(v, 4))
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    return (round(max(0.0, mean - z * se), 4), round(min(1.0, mean + z * se), 4))


def save_reliability_diagram(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    out_path: Path,
    n_bins: int = 10,
) -> dict[str, float]:
    """Reliability diagram + ECE & Brier score for binary/multiclass confidence probabilities."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true_bin, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    brier = float(np.mean((yp - yt) ** 2)) if yt.size else 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            m = (yp >= lo) & (yp <= hi)
        else:
            m = (yp >= lo) & (yp < hi)
        if np.any(m):
            c = float(np.mean(yp[m]))
            a = float(np.mean(yt[m]))
            ece += (float(np.sum(m)) / max(1, yt.size)) * abs(a - c)
            bin_conf.append(c)
            bin_acc.append(a)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#7f8c8d", label="Perfect calibration")
    if bin_conf:
        ax.plot(bin_conf, bin_acc, "o-", color="#1f7a5c", label=f"ECE={ece:.3f}, Brier={brier:.3f}")
    ax.set_xlabel("Predicted Probability / Confidence")
    ax.set_ylabel("Empirical Frequency / Accuracy")
    ax.set_title(f"{title} [simulated-trained]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return {"ece": round(float(ece), 5), "brier": round(float(brier), 5)}


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title} [simulated-trained]")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(int(cm[r, c])), ha="center", va="center",
                    color="white" if cm[r, c] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
