"""Determinism, seeding, git SHA, FLOPs estimator, and resume-safe checkpoints (ML Rule v2 #4, #5)."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    s = int(seed)
    random.seed(s)
    np.random.seed(s & 0xFFFFFFFF)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True, warn_only=False)


def resolve_device(cfg: dict[str, Any]) -> torch.device:
    requested = str(cfg.get("device", "cpu")).lower()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def get_git_sha(repo_dir: str | Path | None = None) -> str:
    base = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[4]
    try:
        proc = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        sha = proc.stdout.strip()
        if sha:
            st = subprocess.run(
                ["git", "-C", str(base), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2,
            )
            if st.returncode == 0 and st.stdout.strip():
                return f"{sha}-dirty"
            return sha
    except Exception:
        pass
    return "nogit"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def estimate_model_flops(model: nn.Module, sample_inputs: tuple[torch.Tensor, ...]) -> int:
    """Analytical forward-pass FLOPs estimate (2 * MACs) for Linear layers and SetAttentionBlock matmuls."""
    total_flops = 0
    handles = []

    def linear_hook(module: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        n_out = out.numel()
        total_flops += 2 * n_out * int(module.in_features)

    def attn_hook(module: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        # Q @ K^T and attn @ V: each is 2 * B * H * N * N * d_head FLOPs
        x = inp[0]
        if x.ndim == 3:
            b, n, _d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            h = int(getattr(module, "n_heads"))
            dh = int(getattr(module, "d_head"))
            total_flops += 4 * b * h * n * n * dh

    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif hasattr(m, "n_heads") and hasattr(m, "d_head") and hasattr(m, "qkv"):
            handles.append(m.register_forward_hook(attn_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(*sample_inputs)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return int(total_flops)


def estimate_linear_flops(model: nn.Module, sample_inputs: tuple[torch.Tensor, ...]) -> int:
    """Backward-compatible wrapper returning model FLOPs including self-attention matmuls."""
    return estimate_model_flops(model, sample_inputs)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    seed: int,
    cfg_hash: str,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": int(epoch),
        "metrics": dict(metrics),
        "seed": int(seed),
        "config_hash": str(cfg_hash),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "np_rng_state": np.random.get_state(),
        "py_rng_state": random.getstate(),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)
    return out


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"])
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    if "np_rng_state" in ckpt:
        np.random.set_state(ckpt["np_rng_state"])
    if "py_rng_state" in ckpt:
        random.setstate(ckpt["py_rng_state"])
    return {
        "epoch": int(ckpt["epoch"]),
        "metrics": dict(ckpt.get("metrics", {})),
        "seed": int(ckpt.get("seed", 0)),
        "config_hash": str(ckpt.get("config_hash", "")),
    }


def splitmix64_noise(seed: int, cell_id: int, step: int, stream_id: int = 0) -> int:
    mask = (1 << 64) - 1
    x = (
        (int(seed) & mask)
        ^ (((int(cell_id) & mask) * 0x9E3779B97F4A7C15) & mask)
        ^ (((int(step) & mask) * 0xBF58476D1CE4E5B9) & mask)
        ^ (((int(stream_id) & mask) * 0x94D049BB133111EB) & mask)
    )
    z = (x + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def uniform01(seed: int, cell_id: int, step: int, stream_id: int = 0) -> float:
    return (splitmix64_noise(seed, cell_id, step, stream_id) >> 11) * (1.0 / (1 << 53))
