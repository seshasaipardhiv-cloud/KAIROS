#!/usr/bin/env python3
"""End-to-end offline M1 pipeline (S1->S6): audit -> load -> clean/align -> provenance -> trust -> report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.audit import audit_directory
from witness_data.cleaning import (
    SENTINEL_VALUES,
    clean_landscape,
    clean_weather_rows,
    fill_nan_nearest,
    regrid_area_weighted,
    replace_sentinels_with_nan,
)
from witness_data.config import load_pipeline_config
from witness_data.contract import (
    LANDSCAPE_SPEC,
    WEATHER_SPEC,
    assert_valid,
    save_npz_deterministic,
    validate_landscape,
    validate_meta,
    validate_scenario,
    validate_weather,
)
from witness_data.hashing import sha256_array, sha256_file, write_json_canonical
from witness_data.loaders.registry import load_file
from witness_data.provenance import ProvenanceStore
from witness_data.report import emit_dataset_traceability, emit_quality_report
from witness_data.trust import compute_trust_map


def run_pipeline(
    config_path: str | Path,
    raw_dir: str | Path,
    out_dir: str | Path,
    unit_hints: dict[str, str] | None = None,
    min_confidence: float | None = None,
    schema_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_pipeline_config(config_path)
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = cfg.grid

    # 1. Audit raw directory
    audit_res = audit_directory(
        raw,
        out / "audit",
        expected_crs=grid.crs,
        expected_res_m=grid.cell_m,
        expected_dt_min=grid.dt_min,
    )

    # 2. Load raw landscape (prefer raw_landscape_defects.npz if present, else Landscape.npz)
    land_src = raw / "raw_landscape_defects.npz"
    if not land_src.is_file():
        land_src = raw / "Landscape.npz"
    land_loaded = load_file(land_src)
    raw_land = land_loaded["arrays"]

    # Measure before-missing % across all numeric landscape arrays + weather CSV values (matching after denominator)
    raw_total = 0
    raw_bad = 0
    for k, a in raw_land.items():
        if np.issubdtype(a.dtype, np.floating):
            arr_nan, _ = replace_sentinels_with_nan(a)
            raw_total += int(arr_nan.size)
            raw_bad += int(np.sum(~np.isfinite(arr_nan)))
        elif np.issubdtype(a.dtype, np.integer):
            raw_total += int(a.size)
            if k == "fuel_id":
                for sv in SENTINEL_VALUES:
                    raw_bad += int(np.sum(a == int(sv)))
            else:
                raw_bad += int(np.sum(~((a == 0) | (a == 1))))

    # 3. Clean & regrid landscape (forward origin if sidecar metadata provides one)
    land_meta_in = land_loaded.get("meta", {}) if isinstance(land_loaded.get("meta"), dict) else {}
    src_res_m = float(land_meta_in.get("res_m", grid.cell_m)) if "res_m" in land_meta_in else grid.cell_m
    if not np.isfinite(src_res_m) or src_res_m <= 0.0:
        raise ValueError(f"Invalid landscape source res_m={src_res_m}")
    src_origin_xy = (
        float(land_meta_in.get("origin_x", grid.origin_x)),
        float(land_meta_in.get("origin_y", grid.origin_y)),
    )
    cleaned_land, _lc_fracs, _asp_stats, land_log = clean_landscape(
        raw_land,
        src_res_m=src_res_m,
        dst_shape=grid.shape,
        dst_res_m=grid.cell_m,
        src_origin_xy=src_origin_xy,
        dst_origin_xy=(grid.origin_x, grid.origin_y),
        unit_hints=unit_hints,
    )

    # Compute per-cell trust across independent estimates + imputation penalty for sentinel-filled cells
    estimates = [cleaned_land["elevation_m"]]
    imp_penalty = np.zeros(grid.shape, dtype=np.float64)
    if "elevation_m" in raw_land and raw_land["elevation_m"].shape == grid.shape:
        elev_raw_chk, _ = replace_sentinels_with_nan(raw_land["elevation_m"])
        imp_penalty = np.where(~np.isfinite(elev_raw_chk), 0.5, 0.0)
    coarse_npy = raw / "raw_elevation_coarse.npy"
    c_loaded: dict[str, Any] = {}
    if coarse_npy.is_file():
        c_loaded = load_file(coarse_npy)
        c_meta_chk = c_loaded.get("meta", {}) if isinstance(c_loaded.get("meta"), dict) else {}
        c_res = float(c_meta_chk.get("res_m", grid.cell_m * 2.0))
        if not np.isfinite(c_res) or c_res <= 0.0:
            raise ValueError(f"Invalid coarse DEM res_m={c_res} in {coarse_npy}")
        c_origin_xy = (
            float(c_meta_chk.get("origin_x", grid.origin_x)),
            float(c_meta_chk.get("origin_y", grid.origin_y)),
        )
        c_nan, _ = replace_sentinels_with_nan(c_loaded["data"])
        c_filled = fill_nan_nearest(c_nan, fallback=float(np.mean(cleaned_land["elevation_m"])))
        c_rg = regrid_area_weighted(
            c_filled,
            src_res_m=c_res,
            dst_shape=grid.shape,
            dst_res_m=grid.cell_m,
            src_origin_xy=c_origin_xy,
            dst_origin_xy=(grid.origin_x, grid.origin_y),
        )
        estimates.append(fill_nan_nearest(c_rg, fallback=float(np.mean(cleaned_land["elevation_m"]))))
    # Avoid silent trust=1.0 (sigma=0.0) when no independent coarse DEM is present.
    if len(estimates) < 2:
        imp_penalty = np.maximum(imp_penalty, 0.5)
    cleaned_land["trust"] = compute_trust_map(estimates, missing_or_imputed_penalty=imp_penalty)

    # 4. Load & clean weather (prefer raw_weather.csv if present, else Weather.npz)
    wea_csv = raw / "raw_weather.csv"
    wea_npz = raw / "Weather.npz"
    if wea_csv.is_file():
        wea_loaded = load_file(wea_csv)
        raw_rows = wea_loaded["rows"]
        for r in raw_rows:
            for v in r.values():
                raw_total += 1
                try:
                    fv = float(v)
                    if not np.isfinite(fv) or any(np.isclose(fv, sv, rtol=0.0, atol=1e-3) for sv in SENTINEL_VALUES):
                        raw_bad += 1
                except (TypeError, ValueError):
                    raw_bad += 1
        cleaned_wea, wea_log, _flags = clean_weather_rows(
            raw_rows,
            dt_min=grid.dt_min,
            schema_path=schema_path,
            min_confidence=min_confidence,
        )
        wea_src_name = wea_csv.name
    else:
        wea_loaded = load_file(wea_npz)
        cleaned_wea = {k: np.ascontiguousarray(v) for k, v in wea_loaded["arrays"].items()}
        wea_log = {
            "exact_duplicates_dropped": 0,
            "keyed_conflicts_resolved": 0,
            "clipped_counts": {},
            "unit_fixes": [],
            "interpolated_fraction": 0.0,
            "long_gap_steps": 0,
        }
        wea_src_name = wea_npz.name

    # 5. Validate strictly against CONTRACT_v0.1.md
    assert_valid(validate_landscape(cleaned_land, expected_shape=grid.shape), "Landscape.npz")
    assert_valid(validate_weather(cleaned_wea, expected_dt_min=grid.dt_min), "Weather.npz")

    land_path = save_npz_deterministic(out / "Landscape.npz", cleaned_land)
    wea_path = save_npz_deterministic(out / "Weather.npz", cleaned_wea)

    # Determine root provenance tag and timestamp from companion metadata when present
    # (never mask simulated as derived; never silently swallow malformed JSON metadata)
    root_tags: set[str] = set()
    root_timestamps: list[str] = []
    for meta_name in ("landscape_meta.json", "weather_meta.json"):
        src_meta = raw / meta_name
        if src_meta.is_file():
            try:
                import json as _json
                m_in = _json.loads(src_meta.read_text(encoding="utf-8"))
                if not isinstance(m_in, dict):
                    print(f"WARNING: Ignoring non-object metadata in {src_meta}", file=sys.stderr)
                    continue
                for v in m_in.values():
                    if isinstance(v, dict):
                        if v.get("tag") in ("observed", "derived", "forecast", "simulated"):
                            root_tags.add(str(v["tag"]))
                        if isinstance(v.get("timestamp"), str) and v["timestamp"].strip():
                            root_timestamps.append(v["timestamp"].strip())
            except Exception as exc:
                print(f"WARNING: Failed to parse companion metadata {src_meta}: {exc}", file=sys.stderr)
    raw_tag = "simulated" if (not root_tags or "simulated" in root_tags) else (
        next(iter(root_tags)) if len(root_tags) == 1 else "derived"
    )
    out_tag = "simulated" if raw_tag == "simulated" else "derived"
    ts_str = sorted(root_timestamps)[0] if root_timestamps else "2026-06-01T00:00:00Z"
    l_meta = {
        k: {
            "source": f"witness_m1.pipeline({land_src.name})",
            "native_res_m": float(grid.cell_m),
            "timestamp": ts_str,
            "quality": "cleaned_contract_valid",
            "tag": out_tag,
        }
        for k in LANDSCAPE_SPEC
    }
    w_meta = {
        k: {
            "source": f"witness_m1.pipeline({wea_src_name})",
            "native_res_m": float(grid.cell_m),
            "timestamp": ts_str,
            "quality": "cleaned_contract_valid",
            "tag": out_tag,
        }
        for k in WEATHER_SPEC
    }
    assert_valid(validate_meta(l_meta, list(LANDSCAPE_SPEC)), "landscape_meta.json")
    assert_valid(validate_meta(w_meta, list(WEATHER_SPEC)), "weather_meta.json")
    write_json_canonical(out / "landscape_meta.json", l_meta)
    write_json_canonical(out / "weather_meta.json", w_meta)

    scenario = {
        "id": cfg.scenario_id,
        "seed": int(cfg.seed),
        "config": {
            "grid": grid.to_dict(),
            "fire": {"note": "placeholder [ASSUMPTION]"},
            "spotting": {"enabled": False, "note": "placeholder [ASSUMPTION]"},
            "noise": {"rng": "splitmix64_counter"},
            "objective": {"note": "placeholder [ASSUMPTION]"},
        },
        "ignitions": list(cfg.ignitions) if cfg.ignitions else [{"row": grid.rows // 2, "col": grid.cols // 2, "t_min": 0.0}],
        "landscape_path": "Landscape.npz",
        "weather_path": "Weather.npz",
        "units": list(cfg.units) if cfg.units else [{"type": "crew", "count": 1, "start_rc": [0, 0]}],
    }
    assert_valid(validate_scenario(scenario), "Scenario.json")
    write_json_canonical(out / "Scenario.json", scenario)

    # 6. DuckDB provenance store (tracks landscape, optional coarse DEM, weather, and cell-level sentinel overrides)
    db_path = out / "provenance.duckdb"
    if db_path.exists():
        db_path.unlink()
    raw_land_sha = sha256_file(land_src)
    ts_str = str(l_meta["elevation_m"]["timestamp"])
    elev_overrides: dict[tuple[int, int], tuple[str, str]] = {}
    if "elevation_m" in raw_land and raw_land["elevation_m"].shape == grid.shape:
        elev_raw_nan, _ = replace_sentinels_with_nan(raw_land["elevation_m"])
        for rr, cc in np.argwhere(~np.isfinite(elev_raw_nan)):
            elev_overrides[(int(rr), int(cc))] = ("nearest_fill", "sentinel_replaced")

    with ProvenanceStore(db_path) as store:
        store.register_layer(
            layer_name=land_src.name,
            source=f"file://{land_src.name}",
            native_res_m=src_res_m,
            native_crs=grid.crs,
            timestamp=ts_str,
            quality="raw_input",
            tag=raw_tag,
            checksum=raw_land_sha,
        )
        if coarse_npy.is_file():
            c_meta = c_loaded.get("meta", {}) if isinstance(c_loaded.get("meta"), dict) else {}
            store.register_layer(
                layer_name=coarse_npy.name,
                source=f"file://{coarse_npy.name}",
                native_res_m=float(c_meta.get("res_m", grid.cell_m * 2.0)),
                native_crs=str(c_meta.get("crs", grid.crs)),
                timestamp=str(c_meta.get("timestamp", ts_str)),
                quality="raw_coarse_estimate",
                tag=str(c_meta.get("tag", raw_tag)),
                checksum=sha256_file(coarse_npy),
            )
        for k, arr in sorted(cleaned_land.items()):
            cs = sha256_array(arr)
            store.register_layer(
                layer_name=k,
                source="witness_m1.cleaning",
                native_res_m=grid.cell_m,
                native_crs=grid.crs,
                timestamp=ts_str,
                quality="cleaned_contract_valid",
                tag=out_tag,
                checksum=cs,
            )
            store.record_lineage(k, land_src.name, "clean_and_regrid", {"dst_res_m": grid.cell_m})
            if k == "trust" and coarse_npy.is_file():
                store.record_lineage("trust", coarse_npy.name, "disagreement_trust", {"dst_res_m": grid.cell_m})
        wea_src_path = wea_csv if wea_csv.is_file() else wea_npz
        store.register_layer(
            layer_name=wea_src_name,
            source=f"file://{wea_src_name}",
            native_res_m=grid.cell_m,
            native_crs=grid.crs,
            timestamp=ts_str,
            quality="raw_input",
            tag=raw_tag,
            checksum=sha256_file(wea_src_path),
        )
        for k, arr in sorted(cleaned_wea.items()):
            layer_key = f"weather.{k}"
            store.register_layer(
                layer_name=layer_key,
                source="witness_m1.cleaning",
                native_res_m=grid.cell_m,
                native_crs=grid.crs,
                timestamp=ts_str,
                quality="cleaned_contract_valid",
                tag=out_tag,
                checksum=sha256_array(arr),
            )
            store.record_lineage(layer_key, wea_src_name, "clean_weather", {"dt_min": grid.dt_min})
        for k, arr in sorted(cleaned_land.items()):
            store.register_grid_cell_lineage(
                layer_name=k,
                values=arr,
                source_layer=land_src.name,
                source_ref=land_src.name,
                method="area_weighted_regrid",
                quality_flag="ok",
                tag=out_tag,
                checksum=sha256_array(arr),
                overrides=(elev_overrides or None) if k == "elevation_m" else None,
            )

    # 7. Quality report + dataset traceability CSV (compare floating+sentinel values consistently)
    before_missing_pct = 100.0 * raw_bad / max(raw_total, 1)
    after_bad = sum(int(np.sum(~np.isfinite(a))) for a in cleaned_land.values() if np.issubdtype(a.dtype, np.floating))
    after_bad += sum(int(np.sum(~np.isfinite(a))) for a in cleaned_wea.values() if np.issubdtype(a.dtype, np.floating))
    after_total = sum(int(a.size) for a in cleaned_land.values() if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.integer))
    after_total += sum(int(a.size) for a in cleaned_wea.values() if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.integer))
    after_missing_pct = 100.0 * after_bad / max(after_total, 1)
    outliers_clipped = sum(int(v) for v in wea_log.get("clipped_counts", {}).values())
    report_paths = emit_quality_report(
        out / "report",
        {
            "before_missing_pct": before_missing_pct,
            "after_missing_pct": after_missing_pct,
            "exact_duplicates_dropped": wea_log.get("exact_duplicates_dropped", 0),
            "keyed_conflicts_resolved": wea_log.get("keyed_conflicts_resolved", 0),
            "outliers_clipped": outliers_clipped,
            "unit_fixes": list(land_log.get("unit_fixes", [])) + list(wea_log.get("unit_fixes", [])),
            "unit_ambiguities": list(wea_log.get("unit_ambiguities", [])),
            "interpolated_fraction": wea_log.get("interpolated_fraction", 0.0),
            "long_gap_steps": wea_log.get("long_gap_steps", 0),
            "precip_long_gap_steps": wea_log.get("precip_long_gap_steps", 0),
            "off_grid_rows_dropped": wea_log.get("off_grid_rows_dropped", 0),
            "arrays_for_hist": {
                "elevation_m": cleaned_land["elevation_m"],
                "slope_rad": cleaned_land["slope_rad"],
                "trust": cleaned_land["trust"],
                "temp_c": cleaned_wea["temp_c"],
            },
        },
    )
    trace_csv = emit_dataset_traceability(out / "report", default_tag=out_tag)
    return {
        "landscape_path": land_path,
        "weather_path": wea_path,
        "provenance_db": db_path,
        "report_json": report_paths["report_json"],
        "report_html": report_paths["report_html"],
        "traceability_csv": trace_csv,
        "defects_detected": audit_res["defects_detected"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end offline M1 data pipeline.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default_grid.yaml"))
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    res = run_pipeline(args.config, args.raw, args.out)
    print(f"Pipeline complete; outputs in {args.out}; audited defects={res['defects_detected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
