"""Deterministic offline generator for WITNESS Contract v0.1 fixtures.

No large binaries are committed to git; run this script to regenerate fixtures locally.
Grid dimensions come from CLI args/config and are never hardcoded in validators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.contracts.validators import compute_run_hash, met_from_to_deg


def generate_fixtures(
    out_dir: Path,
    rows: int = 12,
    cols: int = 16,
    cell_m: float = 50.0,
    dt_min: float = 5.0,
    t_steps: int = 6,
    seed: int = 12345,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: list[Path] = []

    # 1. Landscape.npz + landscape_meta.json
    y = np.linspace(0.0, 1.0, rows, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, cols, dtype=np.float32)[None, :]
    elevation = np.ascontiguousarray(100.0 + 180.0 * np.sin(np.pi * x) * np.cos(0.5 * np.pi * y), dtype=np.float32)
    gy, gx = np.gradient(elevation, cell_m)
    slope = np.ascontiguousarray(np.arctan(np.hypot(gx, gy)), dtype=np.float32)
    aspect = (np.degrees(np.arctan2(-gx, gy)) % 360.0) * (np.pi / 180.0)
    aspect = np.ascontiguousarray(np.where(aspect.astype(np.float64) >= 2.0 * np.pi, 0.0, aspect), dtype=np.float32)

    landscape = {
        "elevation_m": elevation,
        "slope_rad": slope,
        "aspect_rad": aspect,
        "fuel_id": np.ascontiguousarray(np.ones((rows, cols), dtype=np.int16)),
        "fuel_load_kgm2": np.ascontiguousarray(rng.uniform(0.6, 2.4, size=(rows, cols)).astype(np.float32)),
        "canopy_cover": np.ascontiguousarray(rng.uniform(0.1, 0.85, size=(rows, cols)).astype(np.float32)),
        "m_dead": np.ascontiguousarray(rng.uniform(0.06, 0.22, size=(rows, cols)).astype(np.float32)),
        "road_mask": np.ascontiguousarray(np.zeros((rows, cols), dtype=np.uint8)),
        "water_mask": np.ascontiguousarray(np.zeros((rows, cols), dtype=np.uint8)),
        "valid_mask": np.ascontiguousarray(np.ones((rows, cols), dtype=np.uint8)),
        "asset_value": np.ascontiguousarray(rng.uniform(0.0, 10.0, size=(rows, cols)).astype(np.float32)),
        "trust": np.ascontiguousarray(rng.uniform(0.5, 1.0, size=(rows, cols)).astype(np.float32)),
    }
    landscape["road_mask"][rows // 2, :] = 1
    landscape["water_mask"][0, 0] = 1
    lp = out_dir / "Landscape.npz"
    np.savez(lp, **landscape)
    written.append(lp)

    meta = {
        name: {
            "source": "m4-fixture-generator",
            "native_res_m": cell_m,
            "timestamp": "2026-12-19T00:00:00Z",
            "quality": "synthetic-fixture",
            "tag": "simulated",
        }
        for name in landscape
    }
    lmp = out_dir / "landscape_meta.json"
    lmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    written.append(lmp)

    # 2. Weather.npz
    weather = {
        "t_min": np.ascontiguousarray(np.arange(t_steps, dtype=np.float64) * dt_min),
        "wind_speed_ms": np.ascontiguousarray(np.full((t_steps,), 6.0, dtype=np.float32)),
        "wind_to_deg": np.ascontiguousarray(
            np.full((t_steps,), met_from_to_deg(245.0), dtype=np.float32)
        ),
        "temp_c": np.ascontiguousarray(np.full((t_steps,), 31.0, dtype=np.float32)),
        "rh_pct": np.ascontiguousarray(np.full((t_steps,), 26.0, dtype=np.float32)),
        "precip_mm": np.ascontiguousarray(np.zeros((t_steps,), dtype=np.float32)),
    }
    wp = out_dir / "Weather.npz"
    np.savez(wp, **weather)
    written.append(wp)

    # 3. Scenario.json (ignite off the road row rows//2)
    ir = max(0, rows // 2 - 1)
    ic = cols // 3
    scenario = {
        "id": "fixture_scn_001",
        "seed": seed,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": cell_m, "dt_min": dt_min},
            "fire": {"base_ros_m_min": 1.2},  # [ASSUMPTION]
            "spotting": {"enabled": False},
            "noise": {"stream": "splitmix64-mock"},
            "objective": {  # [ASSUMPTION: lower-is-better mock objective]
                "w_burned_ha": 1.0,
                "w_assets_lost": 5.0,
                "w_water": 0.15,
                "w_line_cells": 0.05,
                "w_travel_km": 0.25,
            },
        },
        "ignitions": [{"row": ir, "col": ic, "t_min": 0.0}],
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": [
            {"type": "crew", "count": 2, "start_rc": [ir, 1]},
            {"type": "air", "count": 1, "start_rc": [1, cols - 2]},
        ],
    }
    sp = out_dir / "Scenario.json"
    sp.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
    written.append(sp)

    # 4. Actions.json (amount=0.0 for build_line/observe)
    actions = [
        {"unit_id": 0, "kind": "build_line", "cells": [[ir, cols // 2]], "amount": 0.0},
        {"unit_id": 1, "kind": "drop", "cells": [[ir, ic]], "amount": 0.5},
        {"unit_id": 2, "kind": "observe", "cells": [[ir, min(cols - 1, ic + 1)]], "amount": 0.0},
    ]
    ap = out_dir / "Actions.json"
    ap.write_text(json.dumps(actions, indent=2) + "\n", encoding="utf-8")
    written.append(ap)

    # 5. SimState.npz
    sim_state = {
        "state": np.ascontiguousarray(np.zeros((rows, cols), dtype=np.int8)),
        "arrival_min": np.ascontiguousarray(np.full((rows, cols), np.inf, dtype=np.float32)),
        "burnout_min": np.ascontiguousarray(np.full((rows, cols), np.inf, dtype=np.float32)),
        "suppression": np.ascontiguousarray(np.zeros((rows, cols), dtype=np.float32)),
        "ros_mult": np.ascontiguousarray(np.ones((rows, cols), dtype=np.float32)),
        "moist_boost": np.ascontiguousarray(np.zeros((rows, cols), dtype=np.float32)),
        "fuel_remaining": landscape["fuel_load_kgm2"].copy(),
    }
    sim_state["state"][ir, ic] = 1
    sim_state["arrival_min"][ir, ic] = 0.0
    ssp = out_dir / "SimState.npz"
    np.savez(ssp, **sim_state)
    written.append(ssp)

    # 6. Trace.npz (+ embedded meta_json & sidecar meta.json)
    state_t = np.zeros((t_steps, rows, cols), dtype=np.int8)
    arrival_min = np.full((rows, cols), np.inf, dtype=np.float32)
    for t in range(t_steps):
        if t > 0:
            state_t[t] = state_t[t - 1]
        c_hi = min(cols, ic + t + 1)
        state_t[t, ir, ic:c_hi] = 1
        for c in range(ic, c_hi):
            if not np.isfinite(arrival_min[ir, c]):
                arrival_min[ir, c] = float(t * dt_min)
        if t >= 3:
            state_t[t, ir, ic] = 2
    state_t = np.ascontiguousarray(state_t, dtype=np.int8)
    arrival_min = np.ascontiguousarray(arrival_min, dtype=np.float32)
    units = np.ascontiguousarray(np.zeros((t_steps, 3, 5), dtype=np.float32))
    run_hash = compute_run_hash(state_t, arrival_min)
    cfg_hash = hashlib.sha256(
        json.dumps(scenario["config"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    trace_meta = {"seed": seed, "config_hash": cfg_hash, "run_hash": run_hash}
    tp = out_dir / "Trace.npz"
    np.savez(tp, state_t=state_t, arrival_min=arrival_min, units=units, meta_json=np.array(json.dumps(trace_meta)))
    written.append(tp)

    tmp = out_dir / "trace.meta.json"
    tmp.write_text(json.dumps(trace_meta, indent=2) + "\n", encoding="utf-8")
    written.append(tmp)

    # 7. Observation.json (explicitly includes unobserved cells mask=0 -> value=null)
    obs = {
        "sensor": "mock_ir_sat",
        "t_min_acquired": float(2 * dt_min),
        "latency_min": 4.0,
        "footprint_m": float(cell_m * 2.0),
        "mask": [[1, 1, 0], [1, 0, 1]],
        "values": [[0.9, 0.2, None], [0.1, None, 0.0]],
        "quality": [[0.95, 0.85, 0.0], [0.8, 0.0, 0.75]],
    }
    op = out_dir / "Observation.json"
    op.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    written.append(op)

    # 8. ArrivalFields.npz
    p20 = np.ascontiguousarray(arrival_min * 0.85, dtype=np.float32)
    p50 = np.ascontiguousarray(arrival_min.copy(), dtype=np.float32)
    p80 = np.ascontiguousarray(arrival_min * 1.15, dtype=np.float32)
    bp = np.ascontiguousarray(np.where(np.isfinite(arrival_min), 0.75, 0.05), dtype=np.float32)
    afp = out_dir / "ArrivalFields.npz"
    np.savez(afp, p20_min=p20, p50_min=p50, p80_min=p80, burn_prob=bp)
    written.append(afp)

    # 9. Metrics.json + metrics.arrow (right-censored t_contain_min=null if burning remains)
    burned_cells = int(np.sum(np.isfinite(arrival_min)))
    burned_ha = float(burned_cells * (cell_m * cell_m) / 10_000.0)
    water_units = 2.5
    line_cells = 4
    travel_km = 1.2
    assets_lost = 1.4
    w = scenario["config"]["objective"]
    t_contain = None if np.any(state_t[-1] == 1) else float((t_steps - 1) * dt_min)
    metrics = {
        "burned_ha": burned_ha,
        "t_contain_min": t_contain,
        "water_units": water_units,
        "line_cells": line_cells,
        "travel_km": travel_km,
        "assets_lost": assets_lost,
        "J": float(
            w["w_burned_ha"] * burned_ha
            + w["w_assets_lost"] * assets_lost
            + w["w_water"] * water_units
            + w["w_line_cells"] * line_cells
            + w["w_travel_km"] * travel_km
        ),  # [ASSUMPTION]
        "run_hash": run_hash,
    }
    mp = out_dir / "Metrics.json"
    mp.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    written.append(mp)

    table = pa.table({k: [v] for k, v in metrics.items()})
    amp = out_dir / "metrics.arrow"
    with pa_ipc.new_file(amp, table.schema) as writer:
        writer.write_table(table)
    written.append(amp)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate WITNESS Contract v0.1 fixtures offline.")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--cols", type=int, default=16)
    parser.add_argument("--cell-m", type=float, default=50.0)
    parser.add_argument("--dt-min", type=float, default=5.0)
    args = parser.parse_args(argv)
    files = generate_fixtures(Path(args.out), rows=args.rows, cols=args.cols, cell_m=args.cell_m, dt_min=args.dt_min)
    print(f"Generated {len(files)} fixtures in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
