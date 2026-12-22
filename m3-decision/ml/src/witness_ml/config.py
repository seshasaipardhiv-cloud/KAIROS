"""Configuration loader for compute_tier T0 (CPU) / T1 (GPU) — zero hardcoded grid/dt constants."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ML_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ML_ROOT / "configs"


def _strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _strict_fin(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


@dataclass(frozen=True)
class GridConfig:
    rows: int
    cols: int
    cell_m: float
    dt_min: float

    def __post_init__(self) -> None:
        if not _strict_int(self.rows) or not _strict_int(self.cols) or self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"rows/cols must be positive ints, got ({self.rows!r}, {self.cols!r})")
        if not _strict_fin(self.cell_m) or not _strict_fin(self.dt_min) or float(self.cell_m) <= 0.0 or float(self.dt_min) <= 0.0:
            raise ValueError(f"cell_m/dt_min must be finite positive, got ({self.cell_m!r}, {self.dt_min!r})")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def to_dict(self) -> dict[str, Any]:
        return {"rows": self.rows, "cols": self.cols, "cell_m": self.cell_m, "dt_min": self.dt_min}


def load_tier_config(tier_or_path: str | Path = "T0") -> dict[str, Any]:
    s = str(tier_or_path)
    if s.upper() == "T0":
        path = CONFIG_DIR / "t0_cpu.yaml"
    elif s.upper() == "T1":
        path = CONFIG_DIR / "t1_gpu.yaml"
    else:
        path = Path(s)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "grid" not in cfg:
        raise ValueError(f"Invalid tier config at {path}")
    # Validate scenario splits, model dimensions, and positive numeric parameters
    sp = cfg.get("splits", {})
    for req in ("train_seed_start", "train_count", "val_seed_start", "val_count", "eval_seed_start", "eval_count"):
        if req not in sp:
            raise ValueError(f"splits missing required key '{req}'")
        if req.endswith("_count") and int(sp[req]) <= 0:
            raise ValueError(f"splits.{req} must be positive, got {sp[req]!r}")
    ranges = [
        ("train", range(int(sp["train_seed_start"]), int(sp["train_seed_start"]) + int(sp["train_count"]))),
        ("val", range(int(sp["val_seed_start"]), int(sp["val_seed_start"]) + int(sp["val_count"]))),
        ("eval", range(int(sp["eval_seed_start"]), int(sp["eval_seed_start"]) + int(sp["eval_count"]))),
    ]
    if "stress_seed_start" in sp:
        if "stress_count" not in sp:
            raise ValueError("splits.stress_count is required when splits.stress_seed_start is set")
        s0 = int(sp["stress_seed_start"])
        s_cnt = int(sp["stress_count"])
        if s_cnt <= 0:
            raise ValueError(f"splits.stress_count must be positive, got {s_cnt}")
        ranges.append(("stress", range(s0, s0 + s_cnt)))
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            n1, r1 = ranges[i]
            n2, r2 = ranges[j]
            if set(r1) & set(r2):
                raise ValueError(f"Split seed overlap detected between '{n1}' and '{n2}'")
    sc = cfg.get("scenario", {})
    for pos_key in ("horizon_steps", "max_units", "min_units", "max_candidates", "max_front_tokens", "j_scale", "max_move_cells_per_step"):
        if pos_key in sc and (not _strict_fin(sc[pos_key]) or float(sc[pos_key]) <= 0.0):
            raise ValueError(f"scenario.{pos_key} must be finite positive, got {sc[pos_key]!r}")
    if "min_units" in sc and "max_units" in sc:
        if not _strict_int(sc["min_units"]) or not _strict_int(sc["max_units"]) or int(sc["min_units"]) > int(sc["max_units"]):
            raise ValueError(f"scenario.min_units ({sc['min_units']!r}) must be int <= max_units ({sc['max_units']!r})")
    mdl = cfg.get("model", {})
    if "d_model" in mdl and "n_heads" in mdl:
        if not _strict_int(mdl["n_heads"]) or not _strict_int(mdl["d_model"]) or int(mdl["n_heads"]) <= 0 or int(mdl["d_model"]) % int(mdl["n_heads"]) != 0:
            raise ValueError(f"model.d_model ({mdl['d_model']}) must be divisible by positive model.n_heads ({mdl['n_heads']})")
    for mk in ("n_quantiles", "latent_dim", "hidden_dim", "n_layers"):
        if mk in mdl and (not _strict_int(mdl[mk]) or int(mdl[mk]) < 1):
            raise ValueError(f"model.{mk} must be positive int, got {mdl[mk]!r}")
    af = cfg.get("alphafire", {})
    if "cvar_alpha" in af and (not _strict_fin(af["cvar_alpha"]) or not (0.0 < float(af["cvar_alpha"]) <= 1.0)):
        raise ValueError(f"alphafire.cvar_alpha must be in (0, 1], got {af['cvar_alpha']!r}")
    for ak in ("pw_k", "lr"):
        if ak in af and (not _strict_fin(af[ak]) or float(af[ak]) <= 0.0):
            raise ValueError(f"alphafire.{ak} must be finite positive, got {af[ak]!r}")
    if "batch_size" in af and (not _strict_int(af["batch_size"]) or int(af["batch_size"]) <= 0):
        raise ValueError(f"alphafire.batch_size must be positive int, got {af['batch_size']!r}")
    ev = cfg.get("eval", {})
    if "eval_steps" in ev and (not _strict_int(ev["eval_steps"]) or int(ev["eval_steps"]) <= 0):
        raise ValueError(f"eval.eval_steps must be positive int, got {ev['eval_steps']!r}")
    if "onnx_parity_tol" in ev and (not _strict_fin(ev["onnx_parity_tol"]) or float(ev["onnx_parity_tol"]) <= 0.0):
        raise ValueError(f"eval.onnx_parity_tol must be finite positive, got {ev['onnx_parity_tol']!r}")
    mp = cfg.get("mappo", {})
    if "ppo_epochs" in mp and (not _strict_int(mp["ppo_epochs"]) or int(mp["ppo_epochs"]) <= 0):
        raise ValueError(f"mappo.ppo_epochs must be positive int, got {mp['ppo_epochs']!r}")
    if "minibatch_size" in mp and (not _strict_int(mp["minibatch_size"]) or int(mp["minibatch_size"]) <= 0):
        raise ValueError(f"mappo.minibatch_size must be positive int, got {mp['minibatch_size']!r}")
    if "clip_eps" in mp and (not _strict_fin(mp["clip_eps"]) or not (0.0 < float(mp["clip_eps"]) < 1.0)):
        raise ValueError(f"mappo.clip_eps must be in (0, 1), got {mp['clip_eps']!r}")
    for gk in ("gamma", "gae_lambda"):
        if gk in mp and (not _strict_fin(mp[gk]) or not (0.0 <= float(mp[gk]) <= 1.0)):
            raise ValueError(f"mappo.{gk} must be in [0, 1], got {mp[gk]!r}")
    if "lr" in mp and (not _strict_fin(mp["lr"]) or float(mp["lr"]) <= 0.0):
        raise ValueError(f"mappo.lr must be finite positive, got {mp['lr']!r}")
    wm = cfg.get("world_model", {})
    if "epochs" in wm and (not _strict_int(wm["epochs"]) or int(wm["epochs"]) <= 0):
        raise ValueError(f"world_model.epochs must be positive int, got {wm['epochs']!r}")
    if "lr" in wm and (not _strict_fin(wm["lr"]) or float(wm["lr"]) <= 0.0):
        raise ValueError(f"world_model.lr must be finite positive, got {wm['lr']!r}")
    ds = cfg.get("distill", {})
    if "epochs" in ds and (not _strict_int(ds["epochs"]) or int(ds["epochs"]) <= 0):
        raise ValueError(f"distill.epochs must be positive int, got {ds['epochs']!r}")
    if "lr" in ds and (not _strict_fin(ds["lr"]) or float(ds["lr"]) <= 0.0):
        raise ValueError(f"distill.lr must be finite positive, got {ds['lr']!r}")
    return cfg


def grid_from_config(cfg: dict[str, Any]) -> GridConfig:
    g = cfg["grid"]
    return GridConfig(
        rows=int(g["rows"]),
        cols=int(g["cols"]),
        cell_m=float(g["cell_m"]),
        dt_min=float(g["dt_min"]),
    )


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
