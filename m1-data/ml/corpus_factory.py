"""S2: Deterministic corpus factory with domain randomization & disjoint splits.

Reuses m1-data/src/witness_data when available and m1-data/ml/toy_sim.py.
Keeps 'simulated' and 'real' namespaces strictly separated.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import gaussian_filter

ML_ROOT = Path(__file__).resolve().parent
M1_SRC = ML_ROOT.parent / "src"
if str(M1_SRC) not in sys.path and M1_SRC.is_dir():
    sys.path.insert(0, str(M1_SRC))

try:
    from witness_data.terrain import horn_slope_aspect  # type: ignore
except Exception:
    def horn_slope_aspect(elev: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
        gy, gx = np.gradient(elev.astype(np.float32), cell_m)
        slope = np.arctan(np.hypot(gx, gy)).astype(np.float32)
        aspect = ((np.degrees(np.arctan2(-gx, gy)) % 360.0) * (np.pi / 180.0)).astype(np.float32)
        return np.ascontiguousarray(slope), np.ascontiguousarray(aspect)

from toy_sim import simulate_fire
from utils import sha256_file

REGIMES = (
    {"id": 0, "name": "calm_mild", "wind_ms": (1.5, 4.0), "rh": (40.0, 65.0), "temp": (18.0, 26.0), "m_dead": (0.14, 0.24), "precip": (0.0, 0.1)},
    {"id": 1, "name": "moderate_dry", "wind_ms": (4.5, 8.0), "rh": (20.0, 38.0), "temp": (26.0, 34.0), "m_dead": (0.08, 0.14), "precip": (0.0, 0.0)},
    {"id": 2, "name": "extreme_wind", "wind_ms": (9.0, 15.0), "rh": (10.0, 25.0), "temp": (30.0, 40.0), "m_dead": (0.04, 0.09), "precip": (0.0, 0.0)},
    {"id": 3, "name": "wet_night", "wind_ms": (1.0, 5.0), "rh": (65.0, 92.0), "temp": (10.0, 18.0), "m_dead": (0.20, 0.34), "precip": (0.2, 1.5)},
)

DEFECT_NAMES = (
    "clean",
    "unit_swap",
    "sentinel_run",
    "duplicate_row",
    "spatial_shift",
    "res_mismatch",
    "wind_flip",
)


def make_landscape(rng: np.random.Generator, rows: int, cols: int, cell_m: float, m_dead_range: tuple[float, float]) -> dict[str, np.ndarray]:
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, rows), np.linspace(0.0, 1.0, cols), indexing="ij")
    ang = float(rng.uniform(0.0, np.pi))
    u = xx * math.cos(ang) + yy * math.sin(ang)
    elev = (
        250.0
        + float(rng.uniform(80.0, 220.0)) * np.exp(-((u - float(rng.uniform(0.2, 0.8))) ** 2) / 0.06)
        + gaussian_filter(rng.normal(0.0, 18.0, size=(rows, cols)), sigma=max(0.8, min(rows, cols) * 0.06))
    ).astype(np.float32)
    slope, aspect = horn_slope_aspect(elev, cell_m)
    fuel_patch = gaussian_filter(rng.normal(0.0, 1.0, size=(rows, cols)), sigma=max(1.0, min(rows, cols) * 0.08))
    fuel_load = np.clip(1.4 + 0.65 * fuel_patch / max(float(fuel_patch.std()), 1e-6), 0.3, 4.0).astype(np.float32)
    canopy = np.clip(rng.uniform(0.1, 0.9, size=(rows, cols)), 0.0, 1.0).astype(np.float32)
    m_dead = np.clip(
        rng.uniform(m_dead_range[0], m_dead_range[1], size=(rows, cols)), 0.03, 0.45
    ).astype(np.float32)
    water = np.zeros((rows, cols), dtype=np.uint8)
    if rows >= 8 and cols >= 8:
        c0 = int(rng.integers(0, max(1, cols // 4)))
        water[: max(2, rows // 4), c0 : c0 + 1] = 1
    valid = np.ones((rows, cols), dtype=np.uint8)
    return {
        "elevation_m": np.ascontiguousarray(elev),
        "slope_rad": np.ascontiguousarray(slope),
        "aspect_rad": np.ascontiguousarray(aspect),
        "fuel_load_kgm2": np.ascontiguousarray(fuel_load),
        "canopy_cover": np.ascontiguousarray(canopy),
        "m_dead": np.ascontiguousarray(m_dead),
        "water_mask": np.ascontiguousarray(water),
        "valid_mask": np.ascontiguousarray(valid),
    }


def make_weather(rng: np.random.Generator, regime: Mapping[str, Any], t_steps: int, dt_min: float) -> dict[str, np.ndarray]:
    t = np.arange(t_steps, dtype=np.float64) * dt_min
    w_base = float(rng.uniform(*regime["wind_ms"]))
    w_from = float(rng.uniform(0.0, 360.0))
    w_to = (w_from + 180.0) % 360.0
    t_base = float(rng.uniform(*regime["temp"]))
    rh_base = float(rng.uniform(*regime["rh"]))
    p_base = float(rng.uniform(*regime["precip"]))
    return {
        "t_min": np.ascontiguousarray(t),
        "wind_speed_ms": np.ascontiguousarray(np.clip(w_base + rng.normal(0.0, 0.8, t_steps), 0.2, 25.0).astype(np.float32)),
        "wind_to_deg": np.ascontiguousarray(((w_to + rng.normal(0.0, 6.0, t_steps)) % 360.0).astype(np.float32)),
        "temp_c": np.ascontiguousarray((t_base + rng.normal(0.0, 1.2, t_steps)).astype(np.float32)),
        "rh_pct": np.ascontiguousarray(np.clip(rh_base + rng.normal(0.0, 3.0, t_steps), 5.0, 99.0).astype(np.float32)),
        "precip_mm": np.ascontiguousarray(np.clip(p_base + rng.normal(0.0, 0.05, t_steps), 0.0, 10.0).astype(np.float32)),
    }


def make_coarse_obs_mask(rng: np.random.Generator, rows: int, cols: int, cloud_frac: float = 0.25) -> np.ndarray:
    """Sensor-style coarse-footprint + cloud mask (1=observed, 0=unobserved NEVER no-fire)."""
    factor = 2 if (rows >= 8 and cols >= 8) else 1
    rc = max(1, rows // factor)
    cc = max(1, cols // factor)
    coarse = (rng.random((rc, cc)) >= cloud_frac).astype(np.float32)
    fine = np.repeat(np.repeat(coarse, factor, axis=0), factor, axis=1)
    return np.ascontiguousarray(fine[:rows, :cols], dtype=np.float32)


def inject_defect(layers: np.ndarray, kind_id: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Inject a synthetic defect into (C, R, C) layers; return (corrupted, defect_mask)."""
    out = layers.copy()
    _, rows, cols = out.shape
    mask = np.zeros((rows, cols), dtype=np.float32)
    if kind_id == 1:  # unit_swap (m -> ft or scaled by 3.28)
        out[0] = out[0] * 3.28084 + 1200.0
        mask[:, :] = 1.0
    elif kind_id == 2:  # sentinel_run
        r0 = int(rng.integers(0, max(1, rows - 3)))
        c0 = int(rng.integers(0, max(1, cols - 4)))
        out[0, r0 : r0 + 2, c0 : c0 + 4] = -9999.0
        mask[r0 : r0 + 2, c0 : c0 + 4] = 1.0
    elif kind_id == 3:  # duplicate_row
        r0 = int(rng.integers(1, max(2, rows - 2)))
        out[0, r0, :] = out[0, r0 - 1, :]
        out[0, r0 + 1, :] = out[0, r0 - 1, :]
        mask[r0 : r0 + 2, :] = 1.0
    elif kind_id == 4:  # spatial_shift
        out[1] = np.roll(out[1], shift=3, axis=1)
        mask[:, :] = 1.0
    elif kind_id == 5:  # res_mismatch (blocky downsampling)
        sub = out[0, ::2, ::2]
        out[0] = np.repeat(np.repeat(sub, 2, axis=0), 2, axis=1)[:rows, :cols]
        mask[:, :] = 1.0
    elif kind_id == 6:  # wind_flip (negate wind_sin [ch4] and wind_cos [ch5] = 180 deg flip)
        if out.shape[0] > 5:
            out[4] = -out[4]
            out[5] = -out[5]
        mask[:, :] = 1.0
    return out, mask


def build_split_arrays(
    split: str,
    n_samples: int,
    base_seed: int,
    rows: int = 32,
    cols: int = 32,
    cell_m: float = 50.0,
    dt_min: float = 5.0,
    t_steps: int = 6,
) -> dict[str, np.ndarray]:
    """Build deterministic tensor bundle for one split (disjoint base_seed per split)."""
    # Channel order for FireMAE spatiotemporal input:
    # [0] elev_norm, [1] fuel_load, [2] m_dead, [3] wind_speed_norm, [4] wind_sin,
    # [5] wind_cos, [6] fire_active, [7] obs_mask  => 8 channels
    tensors = np.zeros((n_samples, t_steps, 8, rows, cols), dtype=np.float32)
    weather_windows = np.zeros((n_samples, t_steps, 6), dtype=np.float32)
    regime_labels = np.zeros((n_samples,), dtype=np.int64)
    burned_targets = np.zeros((n_samples,), dtype=np.float32)
    arrival_targets = np.zeros((n_samples,), dtype=np.float32)
    scenario_ids = np.zeros((n_samples,), dtype=np.int64)
    seeds = np.zeros((n_samples,), dtype=np.int64)

    for i in range(n_samples):
        sd = base_seed + i * 31
        rng = np.random.default_rng(sd)
        reg = REGIMES[i % len(REGIMES)]
        land = make_landscape(rng, rows, cols, cell_m, reg["m_dead"])
        wx = make_weather(rng, reg, t_steps, dt_min)
        ign = [{"row": int(rows // 2 + rng.integers(-2, 3)), "col": int(cols // 2 + rng.integers(-2, 3)), "t_min": 0.0}]
        sim = simulate_fire(land, wx, ign, cell_m=cell_m, dt_min=dt_min, seed=sd)

        elev_norm = (land["elevation_m"] - 250.0) / 150.0
        for t in range(t_steps):
            ws = float(wx["wind_speed_ms"][t])
            wd_rad = math.radians(float(wx["wind_to_deg"][t]))
            obs_m = make_coarse_obs_mask(rng, rows, cols, cloud_frac=float(rng.uniform(0.1, 0.4)))
            tensors[i, t, 0] = elev_norm
            tensors[i, t, 1] = land["fuel_load_kgm2"] / 2.5
            tensors[i, t, 2] = land["m_dead"] * 3.0
            tensors[i, t, 3] = ws / 15.0
            tensors[i, t, 4] = math.sin(wd_rad)
            tensors[i, t, 5] = math.cos(wd_rad)
            tensors[i, t, 6] = (sim["state_t"][t] >= 1).astype(np.float32) * (sim["state_t"][t] != 4).astype(np.float32)
            tensors[i, t, 7] = obs_m

            weather_windows[i, t] = [
                ws,
                math.sin(wd_rad),
                math.cos(wd_rad),
                float(wx["temp_c"][t]),
                float(wx["rh_pct"][t]),
                float(wx["precip_mm"][t]),
            ]

        regime_labels[i] = int(reg["id"])
        burned_targets[i] = float(sim["burned_ha"])
        finite_arr = sim["arrival_min"][np.isfinite(sim["arrival_min"])]
        arrival_targets[i] = float(np.mean(finite_arr)) if finite_arr.size else float(t_steps * dt_min)
        scenario_ids[i] = base_seed + i
        seeds[i] = sd

    return {
        "tensors": tensors,
        "weather_windows": weather_windows,
        "regime_labels": regime_labels,
        "burned_targets": burned_targets,
        "arrival_targets": arrival_targets,
        "scenario_ids": scenario_ids,
        "seeds": seeds,
    }


def build_corpus(
    out_dir: Path,
    n_train: int = 32,
    n_val: int = 12,
    n_test: int = 12,
    rows: int = 32,
    cols: int = 32,
    cell_m: float = 50.0,
    dt_min: float = 5.0,
    t_steps: int = 6,
) -> dict[str, Any]:
    """Generate disjoint train/val/test .npz shards under simulated/ plus empty real/ namespace."""
    sim_dir = out_dir / "simulated"
    real_dir = out_dir / "real"
    sim_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    split_defs = (
        ("train", n_train, 100_000),
        ("val", n_val, 200_000),
        ("test", n_test, 300_000),
    )
    shards: dict[str, dict[str, Any]] = {}
    for split, count, seed_base in split_defs:
        data = build_split_arrays(split, count, seed_base, rows=rows, cols=cols, cell_m=cell_m, dt_min=dt_min, t_steps=t_steps)
        path = sim_dir / f"{split}.npz"
        np.savez(path, **data)
        shards[split] = {
            "path": f"simulated/{split}.npz",
            "n_samples": count,
            "seed_base": seed_base,
            "sha256": sha256_file(path),
            "tag": "simulated",
        }

    manifest = {
        "provenance": "simulated",
        "grid": {"rows": rows, "cols": cols, "cell_m": cell_m, "dt_min": dt_min, "t_steps": t_steps},
        "splits": shards,
        "real_events": load_real_events(real_dir),
    }
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_real_events(real_dir: Path) -> list[dict[str, Any]]:
    """Separate namespace loader for real wildfire events (tagged 'real')."""
    if not real_dir.is_dir():
        return []
    events = []
    for p in sorted(real_dir.glob("*.npz")):
        events.append({"path": f"real/{p.name}", "tag": "real", "sha256": sha256_file(p)})
    return events
