"""Configuration loader for compute_tier T0 (CPU) / T1 (GPU) — zero hardcoded grid/dt constants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ML_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ML_ROOT / "configs"


@dataclass(frozen=True)
class GridConfig:
    rows: int
    cols: int
    cell_m: float
    dt_min: float

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"rows/cols must be positive, got ({self.rows}, {self.cols})")
        if self.cell_m <= 0.0 or self.dt_min <= 0.0:
            raise ValueError(f"cell_m/dt_min must be positive, got ({self.cell_m}, {self.dt_min})")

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
        if pos_key in sc and float(sc[pos_key]) <= 0.0:
            raise ValueError(f"scenario.{pos_key} must be positive, got {sc[pos_key]!r}")
    mdl = cfg.get("model", {})
    if "d_model" in mdl and "n_heads" in mdl:
        if int(mdl["n_heads"]) <= 0 or int(mdl["d_model"]) % int(mdl["n_heads"]) != 0:
            raise ValueError(f"model.d_model ({mdl['d_model']}) must be divisible by positive model.n_heads ({mdl['n_heads']})")
    ev = cfg.get("eval", {})
    if "eval_steps" in ev and int(ev["eval_steps"]) <= 0:
        raise ValueError(f"eval.eval_steps must be positive, got {ev['eval_steps']!r}")
    mp = cfg.get("mappo", {})
    if "ppo_epochs" in mp and int(mp["ppo_epochs"]) <= 0:
        raise ValueError(f"mappo.ppo_epochs must be positive, got {mp['ppo_epochs']!r}")
    if "minibatch_size" in mp and int(mp["minibatch_size"]) <= 0:
        raise ValueError(f"mappo.minibatch_size must be positive, got {mp['minibatch_size']!r}")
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
