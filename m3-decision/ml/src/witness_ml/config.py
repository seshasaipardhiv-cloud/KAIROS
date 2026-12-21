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
    # Assert scenario splits are strictly seed-disjoint
    sp = cfg.get("splits", {})
    ranges = [
        ("train", range(int(sp["train_seed_start"]), int(sp["train_seed_start"]) + int(sp["train_count"]))),
        ("val", range(int(sp["val_seed_start"]), int(sp["val_seed_start"]) + int(sp["val_count"]))),
        ("eval", range(int(sp["eval_seed_start"]), int(sp["eval_seed_start"]) + int(sp["eval_count"]))),
    ]
    if "stress_seed_start" in sp:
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
