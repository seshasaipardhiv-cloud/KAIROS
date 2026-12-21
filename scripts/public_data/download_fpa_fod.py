"""Download a bounded multi-year subset of USDA Forest Service FPA-FOD (ArcGIS REST).

Source:
  https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer

Outputs:
  - data/public/raw/fpa_fod/fpa_fod_<years>.jsonl  (raw unmodified source attributes)
  - data/public/processed/tabular/fpa_fod.parquet    (normalized, typed, provenance-tagged)
  - data/public/reports/fpa_fod_summary.xlsx         (human-readable summary workbook)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_URL = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer"

FIELDS = [
    "objectid",
    "fod_id",
    "fpa_id",
    "source_system_type",
    "source_system",
    "nwcg_reporting_agency",
    "fire_year",
    "discovery_date",
    "discovery_doy",
    "discovery_time",
    "nwcg_cause_classification",
    "nwcg_general_cause",
    "nwcg_cause_age_category",
    "cont_date",
    "cont_doy",
    "cont_time",
    "fire_size",
    "fire_size_class",
    "latitude",
    "longitude",
    "owner_descr",
    "state",
    "county",
    "fips_code",
    "mtbs_id",
]


def _get_json(url: str, timeout: int = 45) -> dict[str, Any]:
    import subprocess
    for attempt in range(5):
        try:
            proc = subprocess.run(
                ["curl.exe", "-sS", "--max-time", str(timeout), "-A", "KAIROS-research/1.0", url],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
                return json.loads(proc.stdout)
            raise RuntimeError(f"curl rc={proc.returncode} err={proc.stderr.strip()[:120]}")
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_year(year: int, max_records: int, page_size: int = 500) -> list[dict[str, Any]]:
    meta = _get_json(f"{BASE_URL}/{year}?f=json")
    available = {f["name"] for f in meta.get("fields", [])}
    out_fields = [f for f in FIELDS if f in available]
    if not out_fields:
        out_fields = ["*"]

    # Deterministic query ordered by objectid
    count_resp = _get_json(f"{BASE_URL}/{year}/query?where=1%3D1&returnCountOnly=true&f=json")
    total_avail = int(count_resp.get("count", 0))
    target = min(total_avail, max_records) if max_records > 0 else total_avail
    print(f"[FPA-FOD {year}] available={total_avail:,} fetching={target:,} fields={len(out_fields)}", flush=True)

    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < target:
        take = min(page_size, target - offset)
        params = urllib.parse.urlencode(
            {
                "where": "1=1",
                "outFields": ",".join(out_fields),
                "resultOffset": offset,
                "resultRecordCount": take,
                "returnGeometry": "false",
                "f": "json",
            }
        )
        data = _get_json(f"{BASE_URL}/{year}/query?{params}")
        feats = data.get("features", [])
        if not feats:
            break
        for feat in feats:
            attrs = dict(feat.get("attributes") or {})
            attrs["_source_layer_year"] = year
            rows.append(attrs)
        offset += len(feats)
        if offset % 10000 == 0 or offset >= target:
            print(f"  year {year}: {offset:,}/{target:,}", flush=True)
        if len(feats) < take:
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024])
    ap.add_argument("--max-per-year", type=int, default=20000, help="0 = full year")
    ap.add_argument("--out-root", default="data/public")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    raw_dir = out_root / "raw" / "fpa_fod"
    tab_dir = out_root / "processed" / "tabular"
    rep_dir = out_root / "reports"
    for d in (raw_dir, tab_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for y in args.years:
        all_rows.extend(fetch_year(y, args.max_per_year))

    years_tag = f"{min(args.years)}_{max(args.years)}"
    raw_path = raw_dir / f"fpa_fod_{years_tag}.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    raw_bytes = raw_path.stat().st_size
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    df = pd.DataFrame(all_rows)
    # Normalize timestamps from epoch ms if present
    for col in ("discovery_date", "cont_date"):
        if col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce")
            df[f"{col}_iso"] = pd.to_datetime(num, unit="ms", utc=True, errors="coerce").dt.strftime("%Y-%m-%d")

    df["dataset_id"] = "fpa_fod"
    df["source_event_id"] = df["fod_id"].astype(str) if "fod_id" in df.columns else df["objectid"].astype(str)
    df["provenance"] = "observed"
    df["target_type"] = "fire_occurrence_record"
    df["license"] = "Public Domain (US Government / USDA Forest Service) [VERIFY]"

    # Deduplicate by fod_id
    before = len(df)
    if "fod_id" in df.columns:
        df = df.drop_duplicates(subset=["fod_id"], keep="first").reset_index(drop=True)
    dups_dropped = before - len(df)

    # Large-fire indicator (>= 300 acres ~ Class E+, documented threshold)
    if "fire_size" in df.columns:
        df["fire_size_acres"] = pd.to_numeric(df["fire_size"], errors="coerce")
        df["log1p_fire_size_acres"] = np.log1p(df["fire_size_acres"].clip(lower=0))
        df["is_large_fire_300ac"] = (df["fire_size_acres"] >= 300.0).astype("int8")

    # Temporal split column: earliest years train, second-last tune, latest test (strict forward-in-time)
    ys = sorted(set(args.years))
    if len(ys) >= 3:
        split_map = {y: "train" for y in ys[:-2]}
        split_map[ys[-2]] = "tune"
        split_map[ys[-1]] = "test"
    elif len(ys) == 2:
        split_map = {ys[0]: "train", ys[1]: "test"}
    else:
        split_map = {ys[0]: "train"}
    df["split"] = df["fire_year"].map(split_map).fillna("train")

    parquet_path = tab_dir / "fpa_fod.parquet"
    df.to_parquet(parquet_path, index=False)

    # Build human-readable Excel workbook summary (NOT primary training store!)
    xlsx_path = rep_dir / "fpa_fod_summary.xlsx"
    summary_df = pd.DataFrame(
        [
            {"metric": "source_url", "value": BASE_URL},
            {"metric": "downloaded_utc", "value": datetime.now(timezone.utc).isoformat()},
            {"metric": "years_requested", "value": str(args.years)},
            {"metric": "max_per_year", "value": str(args.max_per_year)},
            {"metric": "raw_records", "value": str(before)},
            {"metric": "duplicates_dropped_by_fod_id", "value": str(dups_dropped)},
            {"metric": "final_records", "value": str(len(df))},
            {"metric": "raw_jsonl_bytes", "value": str(raw_bytes)},
            {"metric": "raw_jsonl_sha256", "value": raw_sha},
            {"metric": "parquet_bytes", "value": str(parquet_path.stat().st_size)},
            {"metric": "large_fire_threshold", "value": ">= 300 acres (NWCG Class E+)"},
            {"metric": "elapsed_s", "value": f"{time.perf_counter() - t0:.2f}"},
        ]
    )
    missing_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "non_null_count": [int(df[c].notna().sum()) for c in df.columns],
            "missing_count": [int(df[c].isna().sum()) for c in df.columns],
            "missing_pct": [round(100.0 * float(df[c].isna().mean()), 2) for c in df.columns],
        }
    )
    by_year = df.groupby(["fire_year", "split"], dropna=False).agg(
        count=("source_event_id", "count"),
        large_fires=("is_large_fire_300ac", "sum") if "is_large_fire_300ac" in df.columns else ("source_event_id", "count"),
        median_acres=("fire_size_acres", "median") if "fire_size_acres" in df.columns else ("source_event_id", "count"),
    ).reset_index()
    by_cause = (
        df.groupby("nwcg_general_cause", dropna=False)["source_event_id"].count().reset_index(name="count").sort_values("count", ascending=False)
        if "nwcg_general_cause" in df.columns
        else pd.DataFrame()
    )
    by_state = (
        df.groupby("state", dropna=False)["source_event_id"].count().reset_index(name="count").sort_values("count", ascending=False)
        if "state" in df.columns
        else pd.DataFrame()
    )

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        missing_df.to_excel(writer, sheet_name="schema_and_missingness", index=False)
        by_year.to_excel(writer, sheet_name="by_year_and_split", index=False)
        if not by_cause.empty:
            by_cause.to_excel(writer, sheet_name="by_cause", index=False)
        if not by_state.empty:
            by_state.to_excel(writer, sheet_name="by_state", index=False)

    print(f"\nDONE FPA-FOD: rows={len(df):,} dups={dups_dropped} raw={raw_bytes/1e6:.2f}MB parquet={parquet_path.stat().st_size/1e6:.2f}MB xlsx={xlsx_path.stat().st_size/1e3:.1f}KB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
