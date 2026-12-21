"""Provisional contract constants, dataclasses, and JSON Schema validators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

SCHEMAS_DIR = Path(__file__).resolve().parents[1] / "schemas"


class CellState(IntEnum):
    UNBURNED = 0
    BURNING = 1
    BURNED = 2
    BARRIER = 3


def load_schema(schema_name: str) -> dict[str, Any]:
    """Load a local JSON schema from m3-decision/schemas/."""
    path = SCHEMAS_DIR / schema_name
    if not path.is_file():
        raise FileNotFoundError(f"Schema not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_against_schema(payload: dict[str, Any], schema_name: str) -> None:
    """Validate payload against a local JSON Schema (offline, no remote refs)."""
    schema = load_schema(schema_name)
    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "jsonschema package is required for schema validation; install requirements.txt"
        ) from exc
    jsonschema.validate(instance=payload, schema=schema)


@dataclass
class Trace:
    """Contract Trace structure compatible with Trace.npz export."""

    state: np.ndarray           # (T+1, H, W) uint8
    fuel: np.ndarray            # (T+1, H, W) float32
    intensity_kw_m: np.ndarray  # (T+1, H, W) float32
    arrival_time_s: np.ndarray  # (H, W) float32
    time_s: np.ndarray          # (T+1,) float32
    metadata: dict[str, Any]

    def validate(self) -> None:
        if self.state.ndim != 3:
            raise ValueError(f"state must be 3D (T+1, H, W), got {self.state.ndim}D")
        t_plus_1, h, w = self.state.shape
        if t_plus_1 < 1 or h < 1 or w < 1:
            raise ValueError(f"Trace state dimensions must be positive, got {self.state.shape}")
        if self.state.dtype != np.uint8:
            raise ValueError(f"state dtype must be uint8, got {self.state.dtype}")
        if self.fuel.shape != (t_plus_1, h, w) or self.fuel.dtype != np.float32:
            raise ValueError("fuel shape/dtype mismatch")
        if self.intensity_kw_m.shape != (t_plus_1, h, w) or self.intensity_kw_m.dtype != np.float32:
            raise ValueError("intensity_kw_m shape/dtype mismatch")
        if self.arrival_time_s.shape != (h, w) or self.arrival_time_s.dtype != np.float32:
            raise ValueError("arrival_time_s shape/dtype mismatch")
        if self.time_s.shape != (t_plus_1,) or self.time_s.dtype != np.float32:
            raise ValueError("time_s shape/dtype mismatch")
        if np.any(~np.isfinite(self.fuel)) or np.any(self.fuel < 0.0):
            raise ValueError("Invariant violated: negative or non-finite fuel detected in Trace")
        if np.any(~np.isfinite(self.intensity_kw_m)) or np.any(self.intensity_kw_m < 0.0):
            raise ValueError("Invariant violated: negative or non-finite intensity detected in Trace")
        if np.any(np.isnan(self.arrival_time_s)) or np.any(self.arrival_time_s < 0.0):
            raise ValueError("Invariant violated: invalid arrival_time_s detected in Trace")
        if np.any(self.state > int(CellState.BARRIER)):
            raise ValueError("Invariant violated: invalid CellState code detected in Trace")
        if np.any(~np.isfinite(self.time_s)) or np.any(np.diff(self.time_s) < 0.0):
            raise ValueError("Invariant violated: non-monotonic or non-finite time_s in Trace")
        # Monotonicity checks: no reburn, BARRIER stays BARRIER, fuel never increases
        for t in range(1, t_plus_1):
            prev_burned = self.state[t - 1] == CellState.BURNED
            if np.any(prev_burned & (self.state[t] != CellState.BURNED)):
                raise ValueError(f"Invariant violated: reburn/state change from BURNED at step {t}")
            prev_barrier = self.state[t - 1] == CellState.BARRIER
            if np.any(prev_barrier & (self.state[t] != CellState.BARRIER)):
                raise ValueError(f"Invariant violated: state change from BARRIER at step {t}")
            if np.any(self.fuel[t] > self.fuel[t - 1] + np.float32(1e-6)):
                raise ValueError(f"Invariant violated: fuel increased at step {t}")
        prov = self.metadata.get("provenance", {})
        if prov.get("data_tag") not in {"observed", "derived", "forecast", "simulated"}:
            raise ValueError("Trace metadata missing valid provenance.data_tag")

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            state=self.state,
            fuel=self.fuel,
            intensity_kw_m=self.intensity_kw_m,
            arrival_time_s=self.arrival_time_s,
            time_s=self.time_s,
            meta_json=np.array(json.dumps(self.metadata, sort_keys=True)),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "Trace":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            return cls(
                state=data["state"].copy(),
                fuel=data["fuel"].copy(),
                intensity_kw_m=data["intensity_kw_m"].copy(),
                arrival_time_s=data["arrival_time_s"].copy(),
                time_s=data["time_s"].copy(),
                metadata=meta,
            )


@dataclass
class ArrivalFields:
    """Contract ArrivalFields ensemble summary."""

    p20: np.ndarray        # (H, W) float32
    p50: np.ndarray        # (H, W) float32
    p80: np.ndarray        # (H, W) float32
    burn_prob: np.ndarray  # (H, W) float32
    metadata: dict[str, Any]
    members: list[np.ndarray] | None = None  # optional per-member arrival arrays for CVaR

    def validate(self) -> None:
        validate_against_schema(self.metadata, "arrival_fields.schema.json")
        h = self.metadata["grid"]["rows"]
        w = self.metadata["grid"]["cols"]
        for name, arr in (
            ("p20", self.p20),
            ("p50", self.p50),
            ("p80", self.p80),
            ("burn_prob", self.burn_prob),
        ):
            if arr.shape != (h, w):
                raise ValueError(f"{name} shape {arr.shape} != {(h, w)}")
            if np.any(np.isnan(arr)):
                raise ValueError(f"{name} must not contain NaN")
        for name, arr in (("p20", self.p20), ("p50", self.p50), ("p80", self.p80)):
            if np.any(arr < 0.0):
                raise ValueError(f"{name} must be non-negative (or +inf)")
        if np.any(~np.isfinite(self.burn_prob)) or np.any(self.burn_prob < 0.0) or np.any(self.burn_prob > 1.0):
            raise ValueError("burn_prob must be finite and lie in [0, 1]")
        if np.any(self.p20 > self.p50) or np.any(self.p50 > self.p80):
            raise ValueError("Quantile monotonicity violated: require p20 <= p50 <= p80")
        if self.members is not None:
            for idx, m in enumerate(self.members):
                if m.shape != (h, w):
                    raise ValueError(f"members[{idx}] shape {m.shape} != {(h, w)}")
                if np.any(np.isnan(m)) or np.any(m < 0.0):
                    raise ValueError(f"members[{idx}] must be >= 0 or +inf (no NaN/negatives)")
