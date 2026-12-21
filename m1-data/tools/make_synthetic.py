#!/usr/bin/env python3
"""CLI wrapper for S1 synthetic Landscape/Weather/Scenario generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.config import load_pipeline_config
from witness_data.synthetic import make_synthetic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic WITNESS M1 datasets.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default_grid.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--cols", type=int, default=None)
    parser.add_argument("--cell-m", type=float, default=None)
    parser.add_argument("--dt-min", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--inject-all-defects", action="store_true")
    parser.add_argument("--defect-sentinels", action="store_true")
    parser.add_argument("--defect-duplicates", action="store_true")
    parser.add_argument("--defect-unit-errors", action="store_true")
    parser.add_argument("--defect-wind-from", action="store_true")
    parser.add_argument("--defect-time-gaps", action="store_true")
    parser.add_argument("--defect-mixed-crs", action="store_true")
    parser.add_argument("--defect-missing-layers", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config(args.config)
    defects = {
        "sentinels": args.inject_all_defects or args.defect_sentinels,
        "duplicates": args.inject_all_defects or args.defect_duplicates,
        "unit_errors": args.inject_all_defects or args.defect_unit_errors,
        "wind_from": args.inject_all_defects or args.defect_wind_from,
        "time_gaps": args.inject_all_defects or args.defect_time_gaps,
        "mixed_crs_res": args.inject_all_defects or args.defect_mixed_crs,
        "missing_layers": args.inject_all_defects or args.defect_missing_layers,
    }

    make_synthetic(
        seed=cfg.seed if args.seed is None else args.seed,
        rows=cfg.grid.rows if args.rows is None else args.rows,
        cols=cfg.grid.cols if args.cols is None else args.cols,
        cell_m=cfg.grid.cell_m if args.cell_m is None else args.cell_m,
        dt_min=cfg.grid.dt_min if args.dt_min is None else args.dt_min,
        duration_steps=cfg.weather.duration_steps if args.steps is None else args.steps,
        crs=cfg.grid.crs,
        origin_x=cfg.grid.origin_x,
        origin_y=cfg.grid.origin_y,
        scenario_id=cfg.scenario_id,
        out_dir=args.out,
        ignitions=list(cfg.ignitions) if cfg.ignitions else None,
        units=list(cfg.units) if cfg.units else None,
        weather_params={
            "base_temp_c": cfg.weather.base_temp_c,
            "diurnal_temp_amp_c": cfg.weather.diurnal_temp_amp_c,
            "base_rh_pct": cfg.weather.base_rh_pct,
            "diurnal_rh_amp_pct": cfg.weather.diurnal_rh_amp_pct,
            "base_wind_ms": cfg.weather.base_wind_ms,
            "wind_shift_step": cfg.weather.wind_shift_step,
            "wind_from_deg_before": cfg.weather.wind_from_deg_before,
            "wind_from_deg_after": cfg.weather.wind_from_deg_after,
        },
        defects=defects if any(defects.values()) else None,
    )
    print(f"Generated synthetic dataset in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
