"""Directory audit producing inventory.csv and SHA-256 MANIFEST.json (S2)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .cleaning import SENTINEL_VALUES
from .contract import LANDSCAPE_SPEC
from .hashing import get_code_version, sha256_file, write_json_canonical

INVENTORY_COLUMNS = [
    "file",
    "format",
    "layer",
    "shape",
    "columns",
    "dtypes",
    "crs",
    "extent",
    "resolution",
    "time_range",
    "nodata_count",
    "null_pct",
    "duplicates",
    "min",
    "median",
    "max",
    "issues",
]

UNIT_NAME_HINTS = (
    "kmh", "kph", "mph", "wind_kt", "temp_f", "temp_k", "temp_kelvin", "temp_fahrenheit",
    "rh_frac", "slope_pct", "slope_percent", "slope_deg", "elev_ft", "precip_in",
)
_TIME_COL_NAMES = {"t_min", "time_min", "time", "timestamp", "t_sec", "t_hr", "minutes", "dt_min_elapsed"}


def _is_sentinel_mask(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    mask = np.zeros(a.shape, dtype=bool)
    for sv in SENTINEL_VALUES:
        mask |= np.isfinite(a) & np.isclose(a, sv, rtol=0.0, atol=1e-3)
    return mask


def _stats(arr: np.ndarray) -> tuple[int, float, str, str, str, int]:
    a = np.asarray(arr, dtype=np.float64)
    total = int(a.size)
    if total == 0:
        return 0, 0.0, "", "", "", 0
    nan_mask = ~np.isfinite(a)
    sent_mask = _is_sentinel_mask(a)
    nodata_count = int(np.sum(nan_mask | sent_mask))
    null_pct = 100.0 * nodata_count / float(total)
    valid = a[~(nan_mask | sent_mask)]
    if valid.size == 0:
        return nodata_count, round(null_pct, 4), "", "", "", int(np.sum(sent_mask))
    return (
        nodata_count,
        round(null_pct, 4),
        f"{float(np.min(valid)):.6g}",
        f"{float(np.median(valid)):.6g}",
        f"{float(np.max(valid)):.6g}",
        int(np.sum(sent_mask)),
    )


def _detect_format(path: Path) -> str:
    ext = path.suffix.lower()
    try:
        with path.open("rb") as f:
            magic = f.read(16)
    except OSError:
        magic = b""
    if magic.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")) or ext in (".tif", ".tiff"):
        return "geotiff"
    if magic.startswith(b"\x89HDF\r\n\x1a\n") or magic.startswith((b"CDF\x01", b"CDF\x02")) or ext == ".nc":
        return "netcdf"
    if magic.startswith(b"\x93NUMPY") or ext == ".npy":
        return "npy"
    if magic.startswith(b"PK\x03\x04") and ext == ".npz":
        return "npz"
    if ext == ".csv":
        return "csv"
    if ext == ".json":
        return "json"
    return ext.lstrip(".") or "unknown"


def _sidecar_meta(path: Path) -> dict[str, Any]:
    cand = path.with_suffix(".meta.json")
    if cand.is_file():
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _check_unit_hint(name: str, values: np.ndarray) -> bool:
    low = name.lower()
    if any(hint in low for hint in UNIT_NAME_HINTS):
        return True
    finite = values[np.isfinite(values) & (~_is_sentinel_mask(values))]
    if finite.size == 0:
        return False
    if "rh" in low and float(np.max(finite)) <= 1.05 and float(np.min(finite)) >= 0.0:
        return True
    if "temp" in low and (float(np.median(finite)) > 200.0 or float(np.max(finite)) > 60.0):
        return True
    if "slope" in low and float(np.max(finite)) > 85.0:
        return True
    return False


def _audit_csv(
    path: Path,
    rel: str,
    expected_dt_min: float | None,
    defects: set[str],
) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        raw_rows = list(reader)

    if not fieldnames:
        return rows_out

    seen_exact: set[tuple[str, ...]] = set()
    exact_dups = 0
    seen_keys: set[str] = set()
    key_dups = 0
    time_col = next((c for c in fieldnames if c.lower() in _TIME_COL_NAMES), None)
    for r in raw_rows:
        sig = tuple(r.get(c, "") for c in fieldnames)
        if sig in seen_exact:
            exact_dups += 1
            continue
        seen_exact.add(sig)
        if time_col is not None:
            k = r.get(time_col, "")
            is_bad_key = False
            try:
                kv = float(k)
                is_bad_key = (not np.isfinite(kv)) or any(np.isclose(kv, sv, rtol=0.0, atol=1e-3) for sv in SENTINEL_VALUES)
            except (TypeError, ValueError):
                is_bad_key = True
            if not is_bad_key:
                if k in seen_keys:
                    key_dups += 1
                else:
                    seen_keys.add(k)
    total_dups = exact_dups + key_dups
    if total_dups > 0:
        defects.add("duplicates")

    # Compute time range and gaps (excluding sentinels and non-finite timestamps)
    time_range = ""
    time_issues: list[str] = []
    if time_col is not None and raw_rows:
        t_vals = []
        for r in raw_rows:
            try:
                tv = float(r[time_col])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(tv) or any(np.isclose(tv, sv, rtol=0.0, atol=1e-3) for sv in SENTINEL_VALUES):
                continue
            t_vals.append(tv)
        if t_vals:
            t_arr = np.sort(np.unique(np.asarray(t_vals, dtype=np.float64)))
            time_range = f"{t_arr[0]:.4g}..{t_arr[-1]:.4g}"
            if t_arr.size >= 2 and expected_dt_min is not None:
                diffs = np.diff(t_arr)
                if np.any(diffs > expected_dt_min * 1.05):
                    defects.add("time_gaps")
                    time_issues.append(f"time_gap_max={float(diffs.max()):.4g}")

    def _infer_csv_dtype(col_name: str) -> str:
        non_empty = [str(r.get(col_name, "")).strip() for r in raw_rows if str(r.get(col_name, "")).strip() != ""]
        if not non_empty:
            return "empty"
        all_int = True
        all_float = True
        for s in non_empty:
            try:
                float(s)
            except ValueError:
                all_float = False
                all_int = False
                break
            try:
                int(s)
            except ValueError:
                all_int = False
        if all_int:
            return "int64"
        if all_float:
            return "float64"
        return "string"

    for col in fieldnames:
        issues = list(time_issues)
        if total_dups > 0:
            issues.append(f"dups(exact={exact_dups},keyed={key_dups})")
        low_col = col.lower()
        if "from" in low_col and ("wind" in low_col or "wdir" in low_col or "wd_" in low_col or "dir_" in low_col):
            defects.add("wind_from")
            issues.append("wind_from_convention")
        vals_list = []
        for r in raw_rows:
            raw = r.get(col, "")
            if raw is None or str(raw).strip() == "":
                vals_list.append(np.nan)
            else:
                try:
                    vals_list.append(float(raw))
                except ValueError:
                    vals_list.append(np.nan)
        arr = np.asarray(vals_list, dtype=np.float64)
        nodata_count, null_pct, vmin, vmed, vmax, sent_count = _stats(arr)
        if sent_count > 0:
            defects.add("sentinels")
            issues.append(f"sentinels={sent_count}")
        if _check_unit_hint(col, arr):
            defects.add("unit_errors")
            issues.append("unit_error_suspected")

        rows_out.append(
            {
                "file": rel,
                "format": "csv",
                "layer": col,
                "shape": f"({len(raw_rows)},)",
                "columns": ";".join(fieldnames),
                "dtypes": _infer_csv_dtype(col),
                "crs": "",
                "extent": "",
                "resolution": "",
                "time_range": time_range,
                "nodata_count": nodata_count,
                "null_pct": null_pct,
                "duplicates": total_dups,
                "min": vmin,
                "median": vmed,
                "max": vmax,
                "issues": ";".join(issues),
            }
        )
    return rows_out


def _audit_array(
    rel: str,
    fmt: str,
    layer: str,
    arr: np.ndarray,
    meta: dict[str, Any],
    expected_crs: str | None,
    expected_res_m: float | None,
    defects: set[str],
    extra_issues: list[str] | None = None,
) -> dict[str, Any]:
    issues = list(extra_issues or [])
    crs = str(meta.get("crs", "")) if meta else ""
    res_val = meta.get("res_m", "") if meta else ""
    res_y_val = meta.get("res_y_m", "") if meta else ""
    extent = ""
    if meta and "origin_x" in meta and "origin_y" in meta and "res_m" in meta and arr.ndim == 2:
        try:
            ox = float(meta["origin_x"])
            oy = float(meta["origin_y"])
            r_x = float(meta["res_m"])
            r_y = float(res_y_val) if res_y_val != "" else r_x
            if np.isfinite(ox) and np.isfinite(oy) and np.isfinite(r_x) and np.isfinite(r_y):
                extent = f"{ox},{oy - arr.shape[0] * r_y},{ox + arr.shape[1] * r_x},{oy}"
        except (TypeError, ValueError):
            issues.append("invalid_extent_meta")

    if crs and expected_crs and crs != expected_crs:
        defects.add("mixed_crs_res")
        issues.append(f"crs_mismatch={crs}")
    if res_val != "" and expected_res_m is not None:
        try:
            r_xf = float(res_val)
            if not np.isfinite(r_xf) or abs(r_xf - float(expected_res_m)) > 1e-6:
                defects.add("mixed_crs_res")
                issues.append(f"res_mismatch={res_val}")
        except (TypeError, ValueError):
            defects.add("mixed_crs_res")
            issues.append(f"invalid_res_m={res_val!r}")
    if res_y_val != "" and expected_res_m is not None:
        try:
            r_yf = float(res_y_val)
            if not np.isfinite(r_yf) or abs(r_yf - float(expected_res_m)) > 1e-6:
                defects.add("mixed_crs_res")
                issues.append(f"res_y_mismatch={res_y_val}")
        except (TypeError, ValueError):
            defects.add("mixed_crs_res")
            issues.append(f"invalid_res_y_m={res_y_val!r}")

    if np.issubdtype(arr.dtype, np.number):
        nd_val = meta.get("nodata") if meta else None
        arr_chk = np.asarray(arr, dtype=np.float64)
        if nd_val is not None:
            try:
                nd_f = float(nd_val)
                if np.isfinite(nd_f):
                    arr_chk = np.where(np.isclose(arr_chk, nd_f, rtol=0.0, atol=1e-3), np.nan, arr_chk)
            except (TypeError, ValueError):
                pass
        nodata_count, null_pct, vmin, vmed, vmax, sent_count = _stats(arr_chk)
        if sent_count > 0 or (nd_val is not None and nodata_count > 0):
            defects.add("sentinels")
            issues.append(f"sentinels={sent_count},nodata={nodata_count}")
        if _check_unit_hint(layer, arr_chk):
            defects.add("unit_errors")
            issues.append("unit_error_suspected")
    else:
        nodata_count, null_pct, vmin, vmed, vmax = 0, 0.0, "", "", ""

    return {
        "file": rel,
        "format": fmt,
        "layer": layer,
        "shape": str(tuple(int(x) for x in arr.shape)),
        "columns": layer,
        "dtypes": str(arr.dtype),
        "crs": crs,
        "extent": extent,
        "resolution": str(res_val),
        "time_range": "",
        "nodata_count": nodata_count,
        "null_pct": null_pct,
        "duplicates": 0,
        "min": vmin,
        "median": vmed,
        "max": vmax,
        "issues": ";".join(issues),
    }


def audit_directory(
    input_dir: str | Path,
    out_dir: str | Path,
    expected_crs: str | None = None,
    expected_res_m: float | None = None,
    expected_dt_min: float | None = None,
) -> dict[str, Any]:
    """Scan a directory of heterogeneous raw files and emit inventory.csv + MANIFEST.json."""
    src = Path(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        raise FileNotFoundError(f"Audit input directory not found: {src}")

    has_self_audit = (src / "audit" / "MANIFEST.json").is_file() or (src / "audit" / "inventory.csv").is_file()
    files = sorted(
        [
            p for p in src.rglob("*")
            if p.is_file() and not (has_self_audit and p.relative_to(src).parts[0] == "audit")
        ],
        key=lambda p: p.relative_to(src).as_posix(),
    )
    inventory_rows: list[dict[str, Any]] = []
    manifest_files: list[dict[str, Any]] = []
    defects_detected: set[str] = set()
    missing_layers_map: dict[str, list[str]] = {}

    for fp in files:
        rel = fp.relative_to(src).as_posix()
        fmt = _detect_format(fp)
        digest = sha256_file(fp)
        size_bytes = fp.stat().st_size
        manifest_files.append(
            {
                "path": rel,
                "format": fmt,
                "size_bytes": int(size_bytes),
                "sha256": digest,
            }
        )

        # Skip metadata/audit sidecars from numeric data defect counting
        if fp.name in ("defects_injected.json", "MANIFEST.json") or fp.name.endswith(".meta.json"):
            continue

        if fmt == "csv":
            inventory_rows.extend(_audit_csv(fp, rel, expected_dt_min, defects_detected))
        elif fmt == "npz":
            try:
                npz_meta = _sidecar_meta(fp)
                with fp.open("rb") as fh:
                    with np.load(fh, allow_pickle=False) as npz:
                        keys = sorted(npz.files)
                        is_landscape_npz = (
                            "landscape" in fp.name.lower()
                            or "terrain" in fp.name.lower()
                            or bool(set(keys) & (set(LANDSCAPE_SPEC.keys()) - {"trust"}))
                        )
                        if is_landscape_npz:
                            missing = sorted(set(LANDSCAPE_SPEC.keys()) - set(keys))
                            if missing:
                                defects_detected.add("missing_layers")
                                missing_layers_map[rel] = missing
                        for k in keys:
                            arr = npz[k]
                            extra: list[str] = []
                            if k == "t_min" and arr.size >= 2 and expected_dt_min is not None:
                                t_raw = np.asarray(arr, dtype=np.float64)
                                t_clean = t_raw[np.isfinite(t_raw) & (~_is_sentinel_mask(t_raw))]
                                if t_clean.size != np.unique(t_clean).size:
                                    defects_detected.add("duplicates")
                                    extra.append("t_min_duplicates")
                                t_uniq = np.sort(np.unique(t_clean))
                                if t_uniq.size >= 2:
                                    diffs = np.diff(t_uniq)
                                    if np.any(diffs > expected_dt_min * 1.05):
                                        defects_detected.add("time_gaps")
                                        extra.append(f"time_gap_max={float(diffs.max()):.4g}")
                            inventory_rows.append(
                                _audit_array(rel, fmt, k, arr, npz_meta, expected_crs, expected_res_m, defects_detected, extra)
                            )
            except Exception as exc:
                inventory_rows.append(
                    {
                        "file": rel, "format": fmt, "layer": fp.stem, "shape": "", "columns": "",
                        "dtypes": "", "crs": "", "extent": "", "resolution": "", "time_range": "",
                        "nodata_count": 0, "null_pct": 0.0, "duplicates": 0, "min": "", "median": "", "max": "",
                        "issues": f"read_error:{exc}",
                    }
                )
        elif fmt == "npy":
            try:
                meta = _sidecar_meta(fp)
                arr = np.load(fp, allow_pickle=False)
                layer_name = str(meta.get("layer", fp.stem))
                inventory_rows.append(
                    _audit_array(rel, fmt, layer_name, arr, meta, expected_crs, expected_res_m, defects_detected)
                )
                if "slope_pct" in fp.stem.lower() or "slope_percent" in fp.stem.lower():
                    defects_detected.add("unit_errors")
            except Exception as exc:
                inventory_rows.append(
                    {
                        "file": rel, "format": fmt, "layer": fp.stem, "shape": "", "columns": "",
                        "dtypes": "", "crs": "", "extent": "", "resolution": "", "time_range": "",
                        "nodata_count": 0, "null_pct": 0.0, "duplicates": 0, "min": "", "median": "", "max": "",
                        "issues": f"read_error:{exc}",
                    }
                )
        elif fmt == "json":
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                inventory_rows.append(
                    {
                        "file": rel, "format": fmt, "layer": fp.stem, "shape": "", "columns": "",
                        "dtypes": "", "crs": "", "extent": "", "resolution": "", "time_range": "",
                        "nodata_count": 0, "null_pct": 0.0, "duplicates": 0, "min": "", "median": "", "max": "",
                        "issues": f"read_error:{exc}",
                    }
                )
                continue
            if isinstance(data, dict):
                for k, v in sorted(data.items()):
                    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                        arr = np.asarray(v, dtype=np.float64)
                        inventory_rows.append(
                            _audit_array(rel, fmt, k, arr, {}, expected_crs, expected_res_m, defects_detected)
                        )
        elif fmt == "geotiff":
            try:
                from .loaders.geotiff import read_geotiff

                gt = read_geotiff(fp)
                meta = {
                    "crs": gt["crs"],
                    "res_m": gt["res_m"],
                    "res_y_m": gt.get("res_y_m", gt["res_m"]),
                    "origin_x": gt["origin_x"],
                    "origin_y": gt["origin_y"],
                    "nodata": gt.get("nodata"),
                }
                inventory_rows.append(
                    _audit_array(rel, fmt, fp.stem, gt["data"], meta, expected_crs, expected_res_m, defects_detected)
                )
            except Exception as exc:
                inventory_rows.append(
                    {
                        "file": rel,
                        "format": fmt,
                        "layer": fp.stem,
                        "shape": "",
                        "columns": "",
                        "dtypes": "",
                        "crs": "",
                        "extent": "",
                        "resolution": "",
                        "time_range": "",
                        "nodata_count": 0,
                        "null_pct": 0.0,
                        "duplicates": 0,
                        "min": "",
                        "median": "",
                        "max": "",
                        "issues": f"read_error:{exc}",
                    }
                )
        elif fmt == "netcdf":
            try:
                from .loaders.netcdf_loader import read_netcdf

                nc = read_netcdf(fp)
                for k, arr in sorted(nc["variables"].items()):
                    inventory_rows.append(
                        _audit_array(rel, fmt, k, arr, nc.get("meta", {}), expected_crs, expected_res_m, defects_detected)
                    )
            except Exception as exc:
                inventory_rows.append(
                    {
                        "file": rel,
                        "format": fmt,
                        "layer": fp.stem,
                        "shape": "",
                        "columns": "",
                        "dtypes": "",
                        "crs": "",
                        "extent": "",
                        "resolution": "",
                        "time_range": "",
                        "nodata_count": 0,
                        "null_pct": 0.0,
                        "duplicates": 0,
                        "min": "",
                        "median": "",
                        "max": "",
                        "issues": f"read_error:{exc}",
                    }
                )

    inv_path = out / "inventory.csv"
    with inv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INVENTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(inventory_rows)

    manifest = {
        "schema": "witness_m1_manifest_v1",
        "code_version": get_code_version(),
        "file_count": len(manifest_files),
        "inventory_sha256": sha256_file(inv_path),
        "defects_detected": sorted(defects_detected),
        "missing_layers": missing_layers_map,
        "files": manifest_files,
    }
    man_path = write_json_canonical(out / "MANIFEST.json", manifest)

    return {
        "inventory_csv": inv_path,
        "manifest_json": man_path,
        "defects_detected": sorted(defects_detected),
        "missing_layers": missing_layers_map,
        "row_count": len(inventory_rows),
    }
