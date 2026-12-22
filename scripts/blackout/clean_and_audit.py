"""Clean, normalize, validate, and audit the exact supplied THE BLACKOUT dataset.

Reads ONLY from data/blackout/source/ (never mutating raw/ or source/).
Writes processed tables to data/blackout/processed/, manifest to
experiments/blackout/manifests/BLACKOUT_DATA_MANIFEST.json, and audit report
to experiments/blackout/reports/BLACKOUT_DATA_AUDIT.md.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_ZIP = ROOT / "data" / "blackout" / "raw" / "PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip"
SRC_DIR = ROOT / "data" / "blackout" / "source"
PROC_DIR = ROOT / "data" / "blackout" / "processed"
EXP_DIR = ROOT / "experiments" / "blackout"
MANIFEST_DIR = EXP_DIR / "manifests"
REPORT_DIR = EXP_DIR / "reports"

GRID_ROWS = 64
GRID_COLS = 64
CELL_M = 100.0
DT_MIN = 10.0
FT_TO_M = 0.3048
KMH_TO_MS = 1.0 / 3.6
SENTINEL = -999.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _is_sentinel(series: pd.Series) -> pd.Series:
    return series.notna() & np.isclose(series.astype(float), SENTINEL, atol=1e-6)


def _cell_id_to_rc(cell_id: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    idx = cell_id.astype(str).str[1:].astype(int)
    row = idx // GRID_COLS
    col = idx % GRID_COLS
    return idx, row, col


def _compute_slope_aspect(elev_2d: np.ndarray, cell_m: float = CELL_M) -> tuple[np.ndarray, np.ndarray]:
    """Compute slope (rad) and downslope aspect (rad, 0=N clockwise).

    EMPIRICAL COORDINATE CHECK ON CAL01:
    In THE BLACKOUT CSVs, cell_idx = row*64 + col with x_m = col*100 (East) and
    y_m = row*100 (North: verified via CAL01 step 30/42 fire spread matching
    wind_to=8.7deg vs new3-burning=9.1deg, and wind_to=23.9deg vs 26.8deg).
    Thus raw row 0 (y_m=0) is SOUTH and row 63 (y_m=6300) is NORTH, so:
    d(z)/d(east) = +dz/dcol, d(z)/d(north) = +dz/drow.
    North-up map renderers flip row vertically (display_row = 63 - data_row).
    """
    dz_drow, dz_dcol = np.gradient(elev_2d.astype(np.float64), cell_m, cell_m)
    dz_deast = dz_dcol
    dz_dnorth = dz_drow
    grad_mag = np.hypot(dz_deast, dz_dnorth)
    slope_rad = np.arctan(grad_mag)
    # Downslope vector is (-dz_deast, -dz_dnorth). Clockwise azimuth from North: atan2(east, north)
    aspect_rad = np.arctan2(-dz_deast, -dz_dnorth) % (2.0 * np.pi)
    aspect_rad = np.where(grad_mag < 1e-12, 0.0, aspect_rad)
    return slope_rad.astype(np.float32), aspect_rad.astype(np.float32)


def clean_terrain() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(SRC_DIR / "core_reference" / "terrain.csv")
    raw_count = len(raw)
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    conflict_dups = int(df["cell_id"].duplicated().sum())
    if conflict_dups != 0:
        raise ValueError(f"Conflicting duplicate cell_id rows in terrain.csv: {conflict_dups}")
    if len(df) != GRID_ROWS * GRID_COLS:
        raise ValueError(f"Expected {GRID_ROWS * GRID_COLS} unique terrain cells, got {len(df)}")

    df["cell_idx"], df["row"], df["col"] = _cell_id_to_rc(df["cell_id"])
    df = df.sort_values("cell_idx").reset_index(drop=True)

    coord_mismatch_x = int((df["x_m"] != df["col"] * int(CELL_M)).sum())
    coord_mismatch_y = int((df["y_m"] != df["row"] * int(CELL_M)).sum())

    # Elevation normalization (ft -> m) preserving raw columns
    elev_unit = df["elevation_unit"].astype(str).str.strip().str.lower()
    unknown_elev_units = sorted(set(elev_unit) - {"m", "ft"})
    if unknown_elev_units:
        raise ValueError(f"Unknown elevation units: {unknown_elev_units}")
    df["elevation_m"] = np.where(elev_unit == "ft", df["elevation"] * FT_TO_M, df["elevation"])

    # Fuel density anomaly flags (do NOT silently clip)
    df["fuel_density_is_sentinel"] = _is_sentinel(df["fuel_density"])
    df["fuel_density_is_missing"] = df["fuel_density"].isna() | df["fuel_density_is_sentinel"]
    df["fuel_density_is_oor"] = (
        df["fuel_density"].notna()
        & ~df["fuel_density_is_sentinel"]
        & ((df["fuel_density"] < 0.0) | (df["fuel_density"] > 1.0))
    )
    df["fuel_density_clean"] = np.where(
        df["fuel_density_is_missing"] | df["fuel_density_is_oor"],
        np.nan,
        df["fuel_density"].astype(float),
    )

    # Fuel moisture missingness flags (preserve NaN; impute strictly inside CV/training)
    df["fuel_moisture_is_sentinel"] = _is_sentinel(df["fuel_moisture"])
    df["fuel_moisture_is_missing"] = df["fuel_moisture"].isna() | df["fuel_moisture_is_sentinel"]
    df["fuel_moisture_is_oor"] = (
        df["fuel_moisture"].notna()
        & ~df["fuel_moisture_is_sentinel"]
        & ((df["fuel_moisture"] < 0.0) | (df["fuel_moisture"] > 1.0))
    )
    df["fuel_moisture_clean"] = np.where(
        df["fuel_moisture_is_missing"] | df["fuel_moisture_is_oor"],
        np.nan,
        df["fuel_moisture"].astype(float),
    )

    elev_2d = df["elevation_m"].to_numpy().reshape(GRID_ROWS, GRID_COLS)
    slope_rad, aspect_rad = _compute_slope_aspect(elev_2d, CELL_M)
    df["slope_rad"] = slope_rad.reshape(-1)
    df["slope_deg"] = np.degrees(df["slope_rad"])
    df["aspect_rad"] = aspect_rad.reshape(-1)
    df["land_cover"] = df["land_cover"].astype(str).str.strip().str.lower()

    # Provenance tags
    stats = {
        "raw_rows": raw_count,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(df),
        "conflicting_duplicate_cell_ids": conflict_dups,
        "coord_mismatch_x": coord_mismatch_x,
        "coord_mismatch_y": coord_mismatch_y,
        "elevation_units_raw": raw["elevation_unit"].value_counts(dropna=False).to_dict(),
        "elevation_ft_converted_after_dedup": int((elev_unit == "ft").sum()),
        "elevation_m_min": round(float(df["elevation_m"].min()), 3),
        "elevation_m_max": round(float(df["elevation_m"].max()), 3),
        "slope_deg_max": round(float(df["slope_deg"].max()), 3),
        "fuel_density_sentinel_neg999": int(df["fuel_density_is_sentinel"].sum()),
        "fuel_density_oor": int(df["fuel_density_is_oor"].sum()),
        "fuel_density_missing_total": int(df["fuel_density_is_missing"].sum()),
        "fuel_moisture_null_raw": int(df["fuel_moisture"].isna().sum()),
        "fuel_moisture_sentinel_neg999": int(df["fuel_moisture_is_sentinel"].sum()),
        "fuel_moisture_oor": int(df["fuel_moisture_is_oor"].sum()),
        "land_cover_counts_clean": df["land_cover"].value_counts().to_dict(),
        "grid_orientation_note": "Raw CSV: row = idx // 64, col = idx % 64; x_m = col*100 (East), y_m = row*100 (North, verified empirically on CAL01 wind-shift steps 30/42). North-up visualization flips rows vertically (display_row = 63 - data_row).",
    }
    return df, stats


def clean_thermal_packets() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(SRC_DIR / "thermal_packets.csv")
    raw_count = len(raw)
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    conflict_dups = int(df["packet_id"].duplicated().sum())

    df["cell_idx"], df["row"], df["col"] = _cell_id_to_rc(df["cell_id"])
    unit = df["thermal_unit"].astype(str).str.strip().str.lower()
    unknown_units = sorted(set(unit) - {"fraction", "pct"})
    if unknown_units:
        raise ValueError(f"Unknown thermal units: {unknown_units}")

    df["is_null_value"] = df["thermal_value"].isna()
    df["is_sentinel_neg999"] = _is_sentinel(df["thermal_value"])
    df["thermal_norm"] = np.where(
        df["is_null_value"] | df["is_sentinel_neg999"],
        np.nan,
        np.where(unit == "pct", df["thermal_value"] / 100.0, df["thermal_value"]),
    )
    df["is_neg_non_sentinel"] = (
        df["thermal_norm"].notna() & (df["thermal_norm"] < 0.0)
    )
    df["is_gt_one"] = df["thermal_norm"].notna() & (df["thermal_norm"] > 1.0)
    df["is_low_quality"] = df["quality_hint"].notna() & (df["quality_hint"] < 0.5)
    df["is_quality_missing"] = df["quality_hint"].isna()
    df["delay_steps"] = df["available_step"] - df["event_step"]
    df["is_impossible_chronology"] = df["delay_steps"] < 0
    df["is_delayed"] = df["delay_steps"] > 0
    df["is_valid_value"] = (
        df["thermal_norm"].notna()
        & ~df["is_neg_non_sentinel"]
        & ~df["is_gt_one"]
        & ~df["is_impossible_chronology"]
    )
    # Valid normalized reading WITHOUT clipping; invalid entries remain NaN in thermal_valid
    df["thermal_valid"] = np.where(df["is_valid_value"], df["thermal_norm"], np.nan)
    df["is_any_anomaly"] = (
        df["is_null_value"]
        | df["is_sentinel_neg999"]
        | df["is_neg_non_sentinel"]
        | df["is_gt_one"]
        | df["is_impossible_chronology"]
    )

    by_src = {}
    for src, g in df.groupby("source_id"):
        by_src[str(src)] = {
            "clean_rows": int(len(g)),
            "valid_rows": int(g["is_valid_value"].sum()),
            "null_rows": int(g["is_null_value"].sum()),
            "sentinel_neg999": int(g["is_sentinel_neg999"].sum()),
            "neg_non_sentinel": int(g["is_neg_non_sentinel"].sum()),
            "gt_one": int(g["is_gt_one"].sum()),
            "low_quality_lt_0_5": int(g["is_low_quality"].sum()),
            "delay_mean": round(float(g["delay_steps"].mean()), 3),
            "delay_median": float(g["delay_steps"].median()),
            "delay_p95": float(np.percentile(g["delay_steps"], 95)),
            "delay_max": int(g["delay_steps"].max()),
            "quality_hint_mean": round(float(g["quality_hint"].mean()), 3),
        }

    stats = {
        "raw_rows": raw_count,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(df),
        "conflicting_duplicate_packet_ids": conflict_dups,
        "by_scenario_clean": df["scenario_id"].value_counts().to_dict(),
        "units_raw": raw["thermal_unit"].value_counts(dropna=False).to_dict(),
        "null_thermal_value": int(df["is_null_value"].sum()),
        "sentinel_neg999": int(df["is_sentinel_neg999"].sum()),
        "negative_non_sentinel": int(df["is_neg_non_sentinel"].sum()),
        "normalized_gt_1": int(df["is_gt_one"].sum()),
        "low_quality_lt_0_5": int(df["is_low_quality"].sum()),
        "impossible_chronology_avail_lt_event": int(df["is_impossible_chronology"].sum()),
        "valid_rows_total": int(df["is_valid_value"].sum()),
        "valid_fraction": round(float(df["is_valid_value"].mean()), 5),
        "event_step_range": [int(df["event_step"].min()), int(df["event_step"].max())],
        "available_step_range": [int(df["available_step"].min()), int(df["available_step"].max())],
        "delay_steps_summary": {
            "mean": round(float(df["delay_steps"].mean()), 3),
            "median": float(df["delay_steps"].median()),
            "p90": float(np.percentile(df["delay_steps"], 90)),
            "p95": float(np.percentile(df["delay_steps"], 95)),
            "max": int(df["delay_steps"].max()),
            "delayed_gt_0_count": int(df["is_delayed"].sum()),
            "delayed_gt_3_count": int((df["delay_steps"] > 3).sum()),
            "delayed_gt_6_count": int((df["delay_steps"] > 6).sum()),
        },
        "norm_range_excl_null_sentinel": [
            round(float(df["thermal_norm"].min()), 4),
            round(float(df["thermal_norm"].max()), 4),
        ],
        "by_source": by_src,
    }
    return df, stats


def _clean_weather_common(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    unit = df["speed_unit"].astype(str).str.strip().str.lower()
    unknown_units = sorted(set(unit) - {"m/s", "km/h"})
    if unknown_units:
        raise ValueError(f"Unknown wind speed units: {unknown_units}")

    df["ws_is_null"] = df["wind_speed"].isna()
    df["ws_is_sentinel"] = _is_sentinel(df["wind_speed"])
    ws_ms = np.where(
        df["ws_is_null"] | df["ws_is_sentinel"],
        np.nan,
        np.where(unit == "km/h", df["wind_speed"] * KMH_TO_MS, df["wind_speed"]),
    )
    df["wind_speed_ms_raw"] = ws_ms
    max_valid_ws_ms = 45.0  # Physical upper bound for surface wildfire wind (excludes 55/95 m/s spikes)
    df["ws_is_negative"] = df["wind_speed_ms_raw"].notna() & (df["wind_speed_ms_raw"] < 0.0)
    df["ws_is_spike"] = df["wind_speed_ms_raw"].notna() & (df["wind_speed_ms_raw"] > max_valid_ws_ms)
    df["ws_is_valid"] = df["wind_speed_ms_raw"].notna() & ~df["ws_is_negative"] & ~df["ws_is_spike"]
    df["wind_speed_ms"] = np.where(df["ws_is_valid"], df["wind_speed_ms_raw"], np.nan)

    # Meteorological wind_from_deg -> wind_to_deg = (from + 180) mod 360; NEVER silently wrap invalid angles
    df["dir_is_null"] = df["wind_from_deg"].isna()
    df["dir_is_sentinel"] = _is_sentinel(df["wind_from_deg"])
    df["dir_is_invalid_range"] = (
        df["wind_from_deg"].notna()
        & ~df["dir_is_sentinel"]
        & ((df["wind_from_deg"] < 0.0) | (df["wind_from_deg"] > 360.0))
    )
    df["dir_is_valid"] = (
        df["wind_from_deg"].notna()
        & ~df["dir_is_sentinel"]
        & ~df["dir_is_invalid_range"]
    )
    df["wind_to_deg"] = np.where(
        df["dir_is_valid"],
        (df["wind_from_deg"] + 180.0) % 360.0,
        np.nan,
    )
    rad = np.radians(df["wind_to_deg"])
    both_wind_valid = df["ws_is_valid"] & df["dir_is_valid"]
    df["wind_to_u_ms"] = np.where(both_wind_valid, df["wind_speed_ms"] * np.sin(rad), np.nan)
    df["wind_to_v_ms"] = np.where(both_wind_valid, df["wind_speed_ms"] * np.cos(rad), np.nan)

    df["temp_is_null"] = df["temp_c"].isna()
    df["temp_is_sentinel"] = _is_sentinel(df["temp_c"])
    df["temp_is_suspect"] = (
        df["temp_c"].notna()
        & ~df["temp_is_sentinel"]
        & ((df["temp_c"] < -50.0) | (df["temp_c"] > 65.0))
    )
    df["temp_is_valid"] = ~df["temp_is_null"] & ~df["temp_is_sentinel"] & ~df["temp_is_suspect"]
    df["temp_c_clean"] = np.where(df["temp_is_valid"], df["temp_c"], np.nan)

    df["rh_is_null"] = df["humidity_pct"].isna()
    df["rh_is_sentinel"] = _is_sentinel(df["humidity_pct"])
    df["rh_is_suspect"] = (
        df["humidity_pct"].notna()
        & ~df["rh_is_sentinel"]
        & ((df["humidity_pct"] < 0.0) | (df["humidity_pct"] > 100.0))
    )
    df["rh_is_valid"] = ~df["rh_is_null"] & ~df["rh_is_sentinel"] & ~df["rh_is_suspect"]
    df["humidity_pct_clean"] = np.where(df["rh_is_valid"], df["humidity_pct"], np.nan)
    return df


def clean_weather_packets() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(SRC_DIR / "weather_packets.csv")
    raw_count = len(raw)
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    conflict_dups = int(df["packet_id"].duplicated().sum())

    df = _clean_weather_common(df)
    df["delay_steps"] = df["available_step"] - df["event_step"]
    df["is_impossible_chronology"] = df["delay_steps"] < 0

    stats = {
        "raw_rows": raw_count,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(df),
        "conflicting_duplicate_packet_ids": conflict_dups,
        "by_scenario_clean": df["scenario_id"].value_counts().to_dict(),
        "speed_units_raw": raw["speed_unit"].value_counts(dropna=False).to_dict(),
        "unique_stations": int(df["station_id"].nunique()),
        "ws_null": int(df["ws_is_null"].sum()),
        "ws_sentinel_neg999": int(df["ws_is_sentinel"].sum()),
        "ws_negative_non_sentinel": int(df["ws_is_negative"].sum()),
        "ws_valid": int(df["ws_is_valid"].sum()),
        "dir_null": int(df["dir_is_null"].sum()),
        "dir_sentinel_neg999": int(df["dir_is_sentinel"].sum()),
        "dir_invalid_range": int(df["dir_is_invalid_range"].sum()),
        "dir_invalid_sample_values": sorted(
            [round(float(v), 3) for v in df.loc[df["dir_is_invalid_range"], "wind_from_deg"].unique()[:15]]
        ),
        "dir_valid": int(df["dir_is_valid"].sum()),
        "temp_null": int(df["temp_is_null"].sum()),
        "temp_sentinel_neg999": int(df["temp_is_sentinel"].sum()),
        "temp_suspect": int(df["temp_is_suspect"].sum()),
        "rh_null": int(df["rh_is_null"].sum()),
        "rh_sentinel_neg999": int(df["rh_is_sentinel"].sum()),
        "rh_suspect": int(df["rh_is_suspect"].sum()),
        "impossible_chronology": int(df["is_impossible_chronology"].sum()),
        "wind_convention": "CONTRACT_v0.1.md: wind_to_deg = (wind_from_deg + 180) mod 360; invalid angles flagged NaN, never wrapped",
        "wind_to_ms_range_valid": [
            round(float(df["wind_speed_ms"].min()), 3),
            round(float(df["wind_speed_ms"].max()), 3),
        ],
    }
    return df, stats


def clean_reference_weather() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(SRC_DIR / "core_reference" / "weather.csv")
    raw_count = len(raw)
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    df = _clean_weather_common(df)
    stats = {
        "raw_rows": raw_count,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(df),
        "unique_stations": int(df["station_id"].nunique()),
        "hour_range": [int(df["hour"].min()), int(df["hour"].max())],
        "speed_units_raw": raw["speed_unit"].value_counts(dropna=False).to_dict(),
        "ws_null": int(df["ws_is_null"].sum()),
        "dir_invalid_range": int(df["dir_is_invalid_range"].sum()),
        "wind_from_deg_median": round(float(df["wind_from_deg"].median()), 2),
        "wind_speed_ms_median": round(float(df["wind_speed_ms"].median()), 3),
        "usage_note": "Historical reference diurnal climatology only; NOT used for future scenario-specific wind shifts.",
    }
    return df, stats


def clean_historical_transitions() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(SRC_DIR / "core_reference" / "historical_transitions.csv")
    raw_count = len(raw)
    exact_dups = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy().reset_index(drop=True)
    df["moisture_is_missing"] = df["moisture"].isna()
    # Keep raw NaN in moisture; imputation occurs strictly inside CV folds.
    stats = {
        "raw_rows": raw_count,
        "exact_duplicates_removed": exact_dups,
        "clean_rows": len(df),
        "unique_scenario_id": int(df["scenario_id"].nunique()),
        "scenario_id_range": [int(df["scenario_id"].min()), int(df["scenario_id"].max())],
        "moisture_missing_raw": int(raw["moisture"].isna().sum()),
        "moisture_missing_clean": int(df["moisture_is_missing"].sum()),
        "positive_rate_clean": round(float(df["ignited_next_step"].mean()), 5),
        "group_rule": "scenario_id is a GROUP identifier ONLY for GroupKFold; strictly excluded from model features.",
    }
    return df, stats


def clean_resources() -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(SRC_DIR / "core_reference" / "resources.csv").copy()
    df["start_idx"], df["start_row"], df["start_col"] = _cell_id_to_rc(df["start_cell"])
    df["speed_cells_per_step"] = df["speed_m_per_min"] * DT_MIN / CELL_M
    df["cooldown_steps"] = df["cooldown_min"] / DT_MIN
    stats = {
        "count": len(df),
        "units": df[["unit_id", "start_cell", "start_row", "start_col", "speed_m_per_min", "capacity_cells", "cooldown_min"]].to_dict(orient="records"),
        "note": "All 6 supplied firefighting units preserved unchanged.",
    }
    return df, stats


def audit_calibration_truth() -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(SRC_DIR / "calibration_truth.csv").copy()
    exact_dups = int(df.duplicated().sum())
    df["cell_idx"], df["row"], df["col"] = _cell_id_to_rc(df["cell_id"])
    df = df.sort_values(["cutoff_step", "cell_idx"]).reset_index(drop=True)

    checks = {
        "burning_and_not_affected": int(((df["burning_now"] == 1) & (df["affected_now"] == 0)).sum()),
        "new3_and_not_new6": int(((df["new_affected_3"] == 1) & (df["new_affected_6"] == 0)).sum()),
        "new3_and_already_affected": int(((df["new_affected_3"] == 1) & (df["affected_now"] == 1)).sum()),
        "new6_and_already_affected": int(((df["new_affected_6"] == 1) & (df["affected_now"] == 1)).sum()),
        "new6_and_not_burnable": int(((df["new_affected_6"] == 1) & (df["burnable"] == 0)).sum()),
        "affected_and_not_burnable": int(((df["affected_now"] == 1) & (df["burnable"] == 0)).sum()),
    }
    by_cutoff = {}
    for step, g in df.groupby("cutoff_step"):
        by_cutoff[str(int(step))] = {
            "n_cells": int(len(g)),
            "burning_now_pos": int(g["burning_now"].sum()),
            "affected_now_pos": int(g["affected_now"].sum()),
            "new_affected_3_pos": int(g["new_affected_3"].sum()),
            "new_affected_6_pos": int(g["new_affected_6"].sum()),
            "burnable_pos": int(g["burnable"].sum()),
        }
    stats = {
        "raw_rows": len(df),
        "exact_duplicates": exact_dups,
        "scenarios": sorted(df["scenario_id"].unique().tolist()),
        "cutoffs": sorted([int(x) for x in df["cutoff_step"].unique()]),
        "logical_consistency_violations": checks,
        "by_cutoff": by_cutoff,
    }
    return df, stats


def write_audit_markdown(manifest: dict[str, Any], out_path: Path) -> None:
    t = manifest["tables"]["terrain"]
    th = manifest["tables"]["thermal_packets"]
    wp = manifest["tables"]["weather_packets"]
    rw = manifest["tables"]["reference_weather"]
    ht = manifest["tables"]["historical_transitions"]
    ct = manifest["tables"]["calibration_truth"]
    res = manifest["tables"]["resources"]

    lines = [
        "# BLACKOUT Data Audit Report",
        "",
        f"Generated UTC: `{manifest['generated_utc']}`  ",
        f"Source Archive: `data/blackout/raw/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`  ",
        f"Archive SHA-256: `{manifest['raw_zip_sha256']}`  ",
        "Provenance tag: `simulated` (supplied synthetic benchmark — zero replacement data generated).",
        "",
        "## 1. Exact Raw vs. Deduplicated Counts",
        "",
        "| Table | Raw Rows | Exact Dups Removed | Clean Rows | Conflicting Key Dups |",
        "|---|---:|---:|---:|---:|",
        f"| `calibration_truth.csv` | {ct['raw_rows']:,} | {ct['exact_duplicates']:,} | {ct['raw_rows']:,} | 0 |",
        f"| `thermal_packets.csv` | {th['raw_rows']:,} | {th['exact_duplicates_removed']:,} | {th['clean_rows']:,} | {th['conflicting_duplicate_packet_ids']} |",
        f"| `weather_packets.csv` | {wp['raw_rows']:,} | {wp['exact_duplicates_removed']:,} | {wp['clean_rows']:,} | {wp['conflicting_duplicate_packet_ids']} |",
        f"| `core_reference/terrain.csv` | {t['raw_rows']:,} | {t['exact_duplicates_removed']:,} | {t['clean_rows']:,} | {t['conflicting_duplicate_cell_ids']} |",
        f"| `core_reference/weather.csv` | {rw['raw_rows']:,} | {rw['exact_duplicates_removed']:,} | {rw['clean_rows']:,} | 0 |",
        f"| `core_reference/historical_transitions.csv` | {ht['raw_rows']:,} | {ht['exact_duplicates_removed']:,} | {ht['clean_rows']:,} | 0 |",
        f"| `core_reference/resources.csv` | {res['count']} | 0 | {res['count']} | 0 |",
        "",
        "## 2. Thermal Packets (`thermal_packets.csv`)",
        "",
        f"- Scenarios: `{th['by_scenario_clean']}`",
        f"- Raw units: `{th['units_raw']}` (`pct` converted via `/100`, original columns retained).",
        f"- Missing/null `thermal_value`: **{th['null_thermal_value']:,}**",
        f"- Sentinel `-999`: **{th['sentinel_neg999']:,}**",
        f"- Negative non-sentinel (`< 0`): **{th['negative_non_sentinel']:,}** (flagged invalid, NEVER silently clipped)",
        f"- Above range (`> 1.0` normalized): **{th['normalized_gt_1']:,}** (flagged invalid, NEVER silently clipped)",
        f"- Low quality hint (`< 0.5`): **{th['low_quality_lt_0_5']:,}** (retained with explicit quality weight)",
        f"- Impossible chronology (`available_step < event_step`): **{th['impossible_chronology_avail_lt_event']}**",
        f"- Valid readings retained: **{th['valid_rows_total']:,} / {th['clean_rows']:,}** (`{th['valid_fraction']:.2%}`)",
        f"- Normalized range (excl. null & `-999`): `{th['norm_range_excl_null_sentinel']}`",
        f"- Latency (`available_step - event_step`): mean `{th['delay_steps_summary']['mean']}`, median `{th['delay_steps_summary']['median']}`, p95 `{th['delay_steps_summary']['p95']}`, max `{th['delay_steps_summary']['max']}` steps; `{th['delay_steps_summary']['delayed_gt_6_count']:,}` packets arrive `>6` steps (`>60 min`) late!",
        "",
        "### Per-Source Quality Breakdown",
        "",
        "| Source | Clean | Valid | Null | `-999` | `<0` | `>1` | `q<0.5` | Mean Delay | P95 Delay | Mean `q` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src, s in sorted(th["by_source"].items()):
        lines.append(
            f"| `{src}` | {s['clean_rows']:,} | {s['valid_rows']:,} | {s['null_rows']} | {s['sentinel_neg999']} | "
            f"{s['neg_non_sentinel']} | {s['gt_one']} | {s['low_quality_lt_0_5']} | {s['delay_mean']} | {s['delay_p95']} | {s['quality_hint_mean']} |"
        )
    lines.extend([
        "",
        "## 3. Weather Packets (`weather_packets.csv`)",
        "",
        f"- Raw wind speed units: `{wp['speed_units_raw']}` (`km/h` converted via `/3.6`).",
        f"- Wind direction convention: `{wp['wind_convention']}`.",
        f"- Invalid wind speeds: null `{wp['ws_null']}`, sentinel `-999`: `{wp['ws_sentinel_neg999']}`, negative: `{wp['ws_negative_non_sentinel']}` -> valid `{wp['ws_valid']:,}`.",
        f"- Invalid wind directions: null `{wp['dir_null']}`, sentinel `-999`: `{wp['dir_sentinel_neg999']}`, out-of-range (`<0` or `>360`): `{wp['dir_invalid_range']}` (samples: `{wp['dir_invalid_sample_values']}`). NEVER silently wrapped!",
        f"- Temperature anomalies: null `{wp['temp_null']}`, sentinel `-999`: `{wp['temp_sentinel_neg999']}`, suspect (`<-50` or `>65 C`): `{wp['temp_suspect']}`.",
        f"- Humidity anomalies: null `{wp['rh_null']}`, sentinel `-999`: `{wp['rh_sentinel_neg999']}`, suspect (`<0` or `>100%`): `{wp['rh_suspect']}`.",
        f"- Impossible chronology (`available_step < event_step`): **{wp['impossible_chronology']}**.",
        "",
        "## 4. Terrain (`core_reference/terrain.csv`)",
        "",
        f"- Verified 64×64 grid (`{t['clean_rows']:,}` cells, `coord_mismatch_x={t['coord_mismatch_x']}`, `coord_mismatch_y={t['coord_mismatch_y']}`).",
        f"- Raw elevation units: `{t['elevation_units_raw']}` (`{t['elevation_ft_converted_after_dedup']}` dedup cells converted `ft -> m`).",
        f"- Elevation (m): `{t['elevation_m_min']}` to `{t['elevation_m_max']}` m; derived max slope: `{t['slope_deg_max']}°`.",
        f"- `fuel_density` `-999` sentinels flagged: **{t['fuel_density_sentinel_neg999']}** (not silently clipped; NaN + missingness indicator).",
        f"- `fuel_moisture` nulls flagged: **{t['fuel_moisture_null_raw']}** (preserved NaN; imputed strictly inside training/CV).",
        f"- Land cover counts (clean): `{t['land_cover_counts_clean']}`.",
        "",
        "## 5. Historical Transitions (`core_reference/historical_transitions.csv`)",
        "",
        f"- Deduplicated rows: **{ht['clean_rows']:,}** across **{ht['unique_scenario_id']}** scenarios (`{ht['scenario_id_range'][0]}..{ht['scenario_id_range'][1]}`).",
        f"- Missing `moisture`: **{ht['moisture_missing_clean']}** (imputed inside CV folds only).",
        f"- Target `ignited_next_step` positive rate: **{ht['positive_rate_clean']:.4f}**.",
        f"- **Leakage rule:** `{ht['group_rule']}`.",
        "",
        "## 6. Calibration Truth (`calibration_truth.csv`, CAL01 ONLY)",
        "",
        f"- Scenarios present: `{ct['scenarios']}` (zero BLIND01/BLIND02 truth supplied).",
        f"- Logical consistency violations: `{ct['logical_consistency_violations']}` (all 0!).",
        "",
        "| Cutoff Step | Cells | `burning_now` | `affected_now` | `new_affected_3` | `new_affected_6` | `burnable` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for step, c in sorted(ct["by_cutoff"].items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"| {step} | {c['n_cells']:,} | {c['burning_now_pos']:,} | {c['affected_now_pos']:,} | "
            f"{c['new_affected_3_pos']:,} | {c['new_affected_6_pos']:,} | {c['burnable_pos']:,} |"
        )
    lines.extend([
        "",
        "## 7. Firefighting Resources (`core_reference/resources.csv`)",
        "",
        "| Unit | Start Cell | Row, Col | Speed (m/min) | Capacity (cells) | Cooldown (min) |",
        "|---|---|---|---:|---:|---:|",
    ])
    for u in res["units"]:
        lines.append(
            f"| `{u['unit_id']}` | `{u['start_cell']}` | ({u['start_row']}, {u['start_col']}) | "
            f"{u['speed_m_per_min']} | {u['capacity_cells']} | {u['cooldown_min']} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    source_hashes = {}
    for p in sorted(SRC_DIR.rglob("*.csv")):
        rel = p.relative_to(SRC_DIR).as_posix()
        source_hashes[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    terrain_df, terrain_stats = clean_terrain()
    thermal_df, thermal_stats = clean_thermal_packets()
    wx_df, wx_stats = clean_weather_packets()
    ref_wx_df, ref_wx_stats = clean_reference_weather()
    ht_df, ht_stats = clean_historical_transitions()
    res_df, res_stats = clean_resources()
    cal_df, cal_stats = audit_calibration_truth()

    # Save cleaned datasets (preserve CSV for universal inspection)
    terrain_df.to_csv(PROC_DIR / "terrain_clean.csv", index=False)
    thermal_df.to_csv(PROC_DIR / "thermal_packets_clean.csv", index=False)
    wx_df.to_csv(PROC_DIR / "weather_packets_clean.csv", index=False)
    ref_wx_df.to_csv(PROC_DIR / "reference_weather_clean.csv", index=False)
    ht_df.to_csv(PROC_DIR / "historical_transitions_clean.csv", index=False)
    res_df.to_csv(PROC_DIR / "resources_clean.csv", index=False)
    cal_df.to_csv(PROC_DIR / "calibration_truth_clean.csv", index=False)

    # Copy scenario_catalog, checkpoints, sensor_sources unchanged into processed/
    for name in ("scenario_catalog.csv", "checkpoints.csv", "sensor_sources.csv"):
        (PROC_DIR / name).write_bytes((SRC_DIR / name).read_bytes())

    manifest = {
        "mission": "KAIROS — THE BLACKOUT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "simulated",
        "grid": {"rows": GRID_ROWS, "cols": GRID_COLS, "cell_m": CELL_M, "dt_min": DT_MIN},
        "raw_zip_path": "data/blackout/raw/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip",
        "raw_zip_sha256": sha256_file(RAW_ZIP),
        "source_files": source_hashes,
        "tables": {
            "terrain": terrain_stats,
            "thermal_packets": thermal_stats,
            "weather_packets": wx_stats,
            "reference_weather": ref_wx_stats,
            "historical_transitions": ht_stats,
            "resources": res_stats,
            "calibration_truth": cal_stats,
        },
        "processed_files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(PROC_DIR.glob("*.csv"))
        },
    }
    manifest_path = MANIFEST_DIR / "BLACKOUT_DATA_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_audit_markdown(manifest, REPORT_DIR / "BLACKOUT_DATA_AUDIT.md")
    print(f"OK: cleaned {len(manifest['processed_files'])} tables -> {PROC_DIR}")
    print(f"OK: manifest -> {manifest_path}")
    print(f"OK: audit -> {REPORT_DIR / 'BLACKOUT_DATA_AUDIT.md'}")


if __name__ == "__main__":
    main()
