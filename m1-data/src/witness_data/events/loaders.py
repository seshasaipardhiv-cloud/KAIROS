"""Event loaders for PyroStack, GOFER, Global Fire Atlas, and VIIRS + offline stand-ins (S8)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .. import VALID_TAGS
from ..config import DEFAULT_CONFIG_DIR, load_yaml
from ..obs.operators import load_sensor_configs, observe


@dataclass(frozen=True)
class EventRecord:
    dataset: str
    event_id: str
    license: str
    native_res_m: float
    label_res_m: float
    t_min: float
    sensor_cfg: dict[str, Any]
    obs_mask: np.ndarray        # uint8 (rows_c, cols_c), 1=observed
    obs_values: np.ndarray      # float32 (rows_c, cols_c), NaN where mask==0
    tag: str = "simulated"
    is_upsampled: bool = False
    truth_fine_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tag not in VALID_TAGS:
            raise ValueError(f"Invalid tag '{self.tag}'; expected one of {VALID_TAGS}")
        if self.native_res_m <= 0.0 or self.label_res_m <= 0.0:
            raise ValueError("native_res_m and label_res_m must be positive")

    def with_overrides(self, **kwargs: Any) -> "EventRecord":
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "event_id": self.event_id,
            "license": self.license,
            "native_res_m": float(self.native_res_m),
            "label_res_m": float(self.label_res_m),
            "t_min": float(self.t_min),
            "sensor_cfg": dict(self.sensor_cfg),
            "obs_mask": np.asarray(self.obs_mask, dtype=np.uint8).tolist(),
            "obs_values": [
                [None if np.isnan(v) else float(v) for v in row]
                for row in np.asarray(self.obs_values, dtype=np.float32)
            ],
            "tag": self.tag,
            "is_upsampled": bool(self.is_upsampled),
        }


def _parse_event_dict(dataset: str, payload: dict[str, Any]) -> EventRecord:
    for req_k in ("event_id", "native_res_m", "sensor_cfg", "obs_mask", "obs_values"):
        if req_k not in payload:
            raise ValueError(f"Event payload for '{dataset}' missing required key '{req_k}'")
    raw_mask = np.asarray(payload["obs_mask"])
    if raw_mask.ndim != 2 or raw_mask.dtype == np.bool_:
        raise ValueError(f"Event '{payload.get('event_id')}' obs_mask must be 2D integer array of {{0, 1}}")
    if not np.issubdtype(raw_mask.dtype, np.integer):
        raise ValueError(f"Event '{payload.get('event_id')}' obs_mask must have integer dtype, got {raw_mask.dtype}")
    if not np.all((raw_mask == 0) | (raw_mask == 1)):
        raise ValueError(f"Event '{payload.get('event_id')}' obs_mask must contain only {{0, 1}}")
    mask = raw_mask.astype(np.uint8)
    raw_vals = payload["obs_values"]
    vals = np.array(
        [[np.nan if x is None else float(x) for x in row] for row in raw_vals],
        dtype=np.float32,
    )
    if mask.shape != vals.shape:
        raise ValueError(f"Event '{payload.get('event_id')}' obs_mask/obs_values must be matching 2D arrays")
    unobs = mask == 0
    if np.any(unobs) and not np.all(np.isnan(vals[unobs])):
        raise ValueError(
            f"Event '{payload.get('event_id')}' has non-NaN obs_values where obs_mask == 0 (never emit no-fire for unobserved)"
        )
    obs_cells = mask == 1
    if np.any(obs_cells):
        ov = vals[obs_cells]
        if not np.all(np.isfinite(ov)) or float(ov.min()) < -1e-6 or float(ov.max()) > 1.0 + 1e-6:
            raise ValueError(
                f"Event '{payload.get('event_id')}' obs_values must be finite in [0, 1] where obs_mask == 1"
            )
    return EventRecord(
        dataset=str(dataset),
        event_id=str(payload["event_id"]),
        license=str(payload.get("license", "UNKNOWN [VERIFY]")),
        native_res_m=float(payload["native_res_m"]),
        label_res_m=float(payload.get("label_res_m", payload["native_res_m"])),
        t_min=float(payload.get("t_min", 0.0)),
        sensor_cfg=dict(payload["sensor_cfg"]),
        obs_mask=np.ascontiguousarray(mask, dtype=np.uint8),
        obs_values=np.ascontiguousarray(vals, dtype=np.float32),
        tag=str(payload.get("tag", "observed")),
        is_upsampled=bool(payload.get("is_upsampled", False)),
    )


def load_pyrostack_event(payload: dict[str, Any]) -> EventRecord:
    return _parse_event_dict("pyrostack", payload)


def load_gofer_event(payload: dict[str, Any]) -> EventRecord:
    return _parse_event_dict("gofer", payload)


def load_global_fire_atlas_event(payload: dict[str, Any]) -> EventRecord:
    return _parse_event_dict("global_fire_atlas", payload)


def load_viirs_event(payload: dict[str, Any]) -> EventRecord:
    return _parse_event_dict("viirs", payload)


_EVENT_LOADERS = {
    "pyrostack": load_pyrostack_event,
    "gofer": load_gofer_event,
    "global_fire_atlas": load_global_fire_atlas_event,
    "viirs": load_viirs_event,
}


def load_event_dataset(dataset: str, payload: dict[str, Any]) -> EventRecord:
    key = dataset.strip().lower()
    if key not in _EVENT_LOADERS:
        raise ValueError(f"Unknown event dataset '{dataset}'; expected one of {sorted(_EVENT_LOADERS)}")
    return _EVENT_LOADERS[key](payload)


def make_synthetic_event_standins(
    seed: int,
    fine_shape: tuple[int, int],
    cell_m: float,
) -> list[EventRecord]:
    """Build deterministic offline synthetic stand-ins for PyroStack/GOFER/GFA/VIIRS (tag=simulated)."""
    catalog = load_yaml(DEFAULT_CONFIG_DIR / "events.yaml").get("datasets", {})
    sensors = load_sensor_configs()
    rows, cols = int(fine_shape[0]), int(fine_shape[1])
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    events: list[EventRecord] = []
    yy, xx = np.indices((rows, cols))
    for idx, ds_key in enumerate(("pyrostack", "gofer", "global_fire_atlas", "viirs")):
        ds_info = catalog.get(ds_key, {})
        sensor_key = str(ds_info.get("sensor_key", "viirs_like"))
        # Use sensor footprint clipped only when needed so tests stay meaningful, keeping native_res_m explicit
        scfg = dict(sensors[sensor_key])
        nominal_res = float(ds_info.get("native_res_m", scfg["footprint_m"]))
        # Synthetic stand-in cannot resolve finer than the caller's fine grid spacing; clamp honestly
        native_res = max(nominal_res, float(cell_m))
        if native_res > nominal_res:
            scfg["nominal_native_res_m"] = nominal_res
        scfg["footprint_m"] = native_res
        scfg["tag"] = "simulated"

        cy = rng.uniform(0.3, 0.7) * (rows - 1)
        cx = rng.uniform(0.3, 0.7) * (cols - 1)
        ry = max(2.0, rows * rng.uniform(0.18, 0.28))
        rx = max(2.0, cols * rng.uniform(0.18, 0.28))
        truth = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
        t_min = float((idx + 1) * 720.0)

        obs = observe(truth, t_min=t_min, sensor_cfg=scfg, cell_m=cell_m, seed=seed + idx * 17)
        events.append(
            EventRecord(
                dataset=ds_key,
                event_id=f"syn_{ds_key}_{seed}_{idx}",
                license="SYNTHETIC-TEST-FIXTURE",
                native_res_m=native_res,
                label_res_m=native_res,
                t_min=t_min,
                sensor_cfg=scfg,
                obs_mask=obs.mask,
                obs_values=obs.values,
                tag="simulated",
                is_upsampled=False,
                truth_fine_mask=truth.astype(np.uint8),
            )
        )
    return events
