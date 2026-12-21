"""Download an UNBIASED, stratified multi-year FPA-FOD v2 dataset (1992-2024).

Fixes the seasonal/agency ordering bias discovered in P5_pilot_v1 (where taking
the first 1,500 rows without shuffling yielded 90% Jan-Feb DOY <= 61 records!).

Method:
  For each target year layer on the official USFS ArcGIS REST MapServer:
    1. Query returnCountOnly=true to get exact total_avail.
    2. Divide [0, total_avail) into N_BLOCKS evenly-spaced offset strata.
    3. Fetch BLOCK_SIZE rows from each stratum (starting at a deterministic
       seeded jitter inside the stratum) WITHOUT orderByFields (which times out
       on ArcGIS). Because offset strata span the entire table evenly, we get
       unbiased coverage across all 12 months, all states, and all agencies.
  Save raw unmodified JSONL under data/public/raw/fpa_fod_v2/.
  Build typed Parquet under data/public/processed/tabular/fpa_fod_v2.parquet.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import subprocess
import time
import urllib.parse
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

STATE_TO_REGION = {
    # Pacific
    "CA": "Pacific", "OR": "Pacific", "WA": "Pacific", "HI": "Pacific",
    # Alaska
    "AK": "Alaska",
    # Mountain West
    "ID": "Mountain_West", "MT": "Mountain_West", "WY": "Mountain_West",
    "CO": "Mountain_West", "UT": "Mountain_West", "NV": "Mountain_West",
    # Southwest
    "AZ": "Southwest", "NM": "Southwest",
    # Plains / South Central
    "TX": "Plains_SC", "OK": "Plains_SC", "KS": "Plains_SC", "NE": "Plains_SC",
    "SD": "Plains_SC", "ND": "Plains_SC", "AR": "Plains_SC", "LA": "Plains_SC",
    # Southeast
    "FL": "Southeast", "GA": "Southeast", "AL": "Southeast", "MS": "Southeast",
    "SC": "Southeast", "NC": "Southeast", "TN": "Southeast", "KY": "Southeast",
    "VA": "Southeast", "WV": "Southeast", "PR": "Southeast",
    # Midwest / Northeast
    "MN": "Midwest_NE", "WI": "Midwest_NE", "MI": "Midwest_NE", "IA": "Midwest_NE",
    "MO": "Midwest_NE", "IL": "Midwest_NE", "IN": "Midwest_NE", "OH": "Midwest_NE",
    "PA": "Midwest_NE", "NY": "Midwest_NE", "NJ": "Midwest_NE", "MD": "Midwest_NE",
    "DE": "Midwest_NE", "CT": "Midwest_NE", "RI": "Midwest_NE", "MA": "Midwest_NE",
    "VT": "Midwest_NE", "NH": "Midwest_NE", "ME": "Midwest_NE", "DC": "Midwest_NE",
}


def get_json(url: str, timeout: int = 45, retries: int = 4) -> dict[str, Any]:
    last_err = None
    for attempt in range(1, retries + 1):
        proc = subprocess.run(
            ["curl.exe", "-sS", "--max-time", str(timeout), "-A", "KAIROS-research/2.0", url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            data = json.loads(proc.stdout)
            if "error" not in data:
                return data
            last_err = str(data["error"])[:150]
        else:
            last_err = f"rc={proc.returncode} err={proc.stderr.strip()[:120]}"
        time.sleep(1.5 * attempt)
    raise RuntimeError(f"GET failed for {url[:100]}: {last_err}")


def fetch_block(year: int, out_fields: list[str], offset: int, count: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "where": "1=1",
            "outFields": ",".join(out_fields),
            "resultOffset": offset,
            "resultRecordCount": count,
            "returnGeometry": "false",
            "f": "json",
        }
    )
    data = get_json(f"{BASE_URL}/{year}/query?{params}", timeout=50)
    feats = data.get("features", [])
    rows = []
    for feat in feats:
        attrs = dict(feat.get("attributes") or {})
        attrs["_source_layer_year"] = year
        attrs["_sample_offset"] = offset
        rows.append(attrs)
    return rows


def fetch_year_stratified(
    year: int,
    n_blocks: int,
    block_size: int,
    seed: int,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    meta = get_json(f"{BASE_URL}/{year}?f=json")
    available = {f["name"] for f in meta.get("fields", [])}
    out_fields = [f for f in FIELDS if f in available]
    cnt_resp = get_json(f"{BASE_URL}/{year}/query?where=1%3D1&returnCountOnly=true&f=json")
    total_avail = int(cnt_resp.get("count", 0))
    if total_avail <= 0:
        return [], {"year": year, "total_avail": 0, "fetched": 0}

    rng = random.Random(seed + year * 31)
    offsets: list[int] = []
    if total_avail <= n_blocks * block_size:
        for off in range(0, total_avail, block_size):
            offsets.append(off)
    else:
        stride = total_avail / n_blocks
        for i in range(n_blocks):
            lo = int(i * stride)
            hi = max(lo, int((i + 1) * stride) - block_size)
            offsets.append(rng.randint(lo, hi) if hi > lo else lo)

    rows: list[dict[str, Any]] = []
    failed_blocks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_block, year, out_fields, off, block_size) for off in offsets]
        for fut in concurrent.futures.as_completed(futs):
            try:
                rows.extend(fut.result())
            except Exception as exc:
                failed_blocks += 1
                print(f"  [WARN] {year} block failed: {exc}", flush=True)

    dt = time.time() - t0
    stats = {
        "year": year,
        "total_avail": total_avail,
        "n_blocks": len(offsets),
        "block_size": block_size,
        "failed_blocks": failed_blocks,
        "fetched": len(rows),
        "elapsed_s": round(dt, 1),
    }
    print(
        f"[FPA-FOD {year}] avail={total_avail:,} fetched={len(rows):,} "
        f"blocks={len(offsets)} fail={failed_blocks} ({dt:.1f}s)",
        flush=True,
    )
    return rows, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--years",
        default="1992,1994,1996,1998,2000,2002,2004,2006,2008,2010,2012,2014,2016,2017,2018,2019,2020,2021,2022,2023,2024",
    )
    ap.add_argument("--n-blocks", type=int, default=8, help="Evenly-spaced offset strata per year")
    ap.add_argument("--block-size", type=int, default=200, help="Records per stratum")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--raw-dir", default="data/public/raw/fpa_fod_v2")
    ap.add_argument("--out-parquet", default="data/public/processed/tabular/fpa_fod_v2.parquet")
    ap.add_argument("--manifest", default="data/public/raw/fpa_fod_v2/acquisition_manifest.json")
    args = ap.parse_args()

    years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"fpa_fod_v2_{min(years)}_{max(years)}.jsonl"

    all_rows: list[dict[str, Any]] = []
    year_stats: list[dict[str, Any]] = []
    t0 = time.time()
    for yr in years:
        rows, st = fetch_year_stratified(yr, args.n_blocks, args.block_size, args.seed, args.workers)
        all_rows.extend(rows)
        year_stats.append(st)

    # Save raw unmodified rows
    with raw_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    df = pd.DataFrame(all_rows)
    # Deduplicate on (source_layer_year, objectid) in case of jitter overlap
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_source_layer_year", "objectid"]).reset_index(drop=True)
    after_dedup = len(df)

    # Parse timestamps
    for col, iso_col in [("discovery_date", "discovery_date_iso"), ("cont_date", "cont_date_iso")]:
        if col in df.columns:
            dt = pd.to_datetime(pd.to_numeric(df[col], errors="coerce"), unit="ms", utc=True, errors="coerce")
            df[iso_col] = dt.dt.strftime("%Y-%m-%d")

    df["fire_year"] = pd.to_numeric(df["fire_year"], errors="coerce").fillna(df["_source_layer_year"]).astype(int)
    df["fire_size_acres"] = pd.to_numeric(df["fire_size"], errors="coerce")
    df = df[df["fire_size_acres"].notna() & (df["fire_size_acres"] >= 0)].reset_index(drop=True)
    df["log1p_fire_size_acres"] = np.log1p(df["fire_size_acres"]).astype(np.float64)
    df["is_large_fire_300ac"] = (df["fire_size_acres"] >= 300.0).astype(np.int32)
    df["region"] = df["state"].map(STATE_TO_REGION).fillna("Other")
    df["dataset_id"] = "usfs_fpa_fod_7th_v2_stratified"
    df["source_event_id"] = df["_source_layer_year"].astype(str) + "_" + df["objectid"].astype(str)
    df["provenance"] = "observed"
    df["target_type"] = "final_fire_size_retrospective"
    df["license"] = "US_Government_Public_Domain_USDA_FS"

    # Strict temporal split (no overlap)
    def assign_split(y: int) -> str:
        if y <= 2017:
            return "train"
        if y <= 2020:
            return "tune"
        return "test"

    df["split"] = df["fire_year"].apply(assign_split)

    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)

    manifest = {
        "dataset_id": "usfs_fpa_fod_7th_v2_stratified",
        "source_url": BASE_URL,
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "license": "US Government Public Domain (USDA Forest Service)",
        "sampling_method": "evenly_spaced_resultOffset_strata_per_year_no_orderByFields",
        "seed": args.seed,
        "years": years,
        "n_blocks_per_year": args.n_blocks,
        "block_size": args.block_size,
        "raw_rows": before_dedup,
        "after_dedup": after_dedup,
        "final_valid_rows": int(len(df)),
        "duplicates_removed": before_dedup - after_dedup,
        "split_counts": df["split"].value_counts().to_dict(),
        "n_states": int(df["state"].nunique()),
        "n_regions": int(df["region"].nunique()),
        "region_counts": df["region"].value_counts().to_dict(),
        "doy_quantiles": {str(q): round(float(v), 1) for q, v in df["discovery_doy"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).items()},
        "large_fire_rate_overall": round(float(df["is_large_fire_300ac"].mean()), 5),
        "raw_path": str(raw_path),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "parquet_path": str(out_p),
        "parquet_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 1),
        "year_stats": year_stats,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"DONE FPA-FOD v2: rows={len(df):,} states={df['state'].nunique()} "
        f"splits={manifest['split_counts']} DOY_q={manifest['doy_quantiles']} "
        f"elapsed={manifest['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
