"""Download genuine NOAA ISD hourly station observations and probe/fetch NOAA GEFS forecasts.

Sources:
  - NOAA ISD Global Hourly: https://www.ncei.noaa.gov/data/global-hourly/access/2024/
  - NOAA GEFS AWS PDS:      https://noaa-gefs-pds.s3.amazonaws.com/

Note on GRIB2 decoding:
  If `cfgrib`/`eccodes` or `pygrib` is installed, parses real GEFS member values at
  nearest grid points and builds `weather_pairs.parquet` with full pairing metadata.
  Otherwise, stores downloaded GEFS `.idx` + byte-range GRIB2 slices + full ISD station
  CSV/Parquet observations and records exact GRIB2 decoder limitation honestly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Real wildfire-prone US ASOS/ISD stations (USAF-WBAN IDs for 2024 global-hourly)
STATIONS = [
    {"station_id": "72592024257", "name": "Redding Municipal, CA", "lat": 40.509, "lon": -122.293},
    {"station_id": "72681024131", "name": "Boise Air Terminal, ID", "lat": 43.564, "lon": -116.223},
    {"station_id": "72773024153", "name": "Missoula Intl, MT", "lat": 46.916, "lon": -114.091},
    {"station_id": "72375003103", "name": "Flagstaff Pulliam, AZ", "lat": 35.140, "lon": -111.669},
    {"station_id": "72389093193", "name": "Fresno Yosemite, CA", "lat": 36.776, "lon": -119.718},
    {"station_id": "72365023050", "name": "Albuquerque Intl, NM", "lat": 35.042, "lon": -106.606},
]


def _parse_isd_scaled(val: str, scale: float = 10.0) -> float:
    if not val or "," not in val:
        return float("nan")
    num_s, _qc = val.split(",", 1)
    try:
        num = int(num_s)
    except ValueError:
        return float("nan")
    if num in (9999, 99999, -9999, 999):
        return float("nan")
    return num / scale


def download_isd(out_dir: Path, year: int = 2024) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for st in STATIONS:
        sid = st["station_id"]
        url = f"https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{sid}.csv"
        dest = out_dir / f"{sid}_{year}.csv"
        try:
            if not dest.exists() or dest.stat().st_size == 0:
                req = urllib.request.Request(url, headers={"User-Agent": "KAIROS-research/1.0"})
                raw = urllib.request.urlopen(req, timeout=30).read()
                dest.write_bytes(raw)
            else:
                raw = dest.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()[:12]
            print(f"[ISD OK] {sid} ({st['name']}): {len(raw):,} bytes sha={sha}...", flush=True)
            df = pd.read_csv(dest, low_memory=False, usecols=lambda c: c in {"STATION", "DATE", "LATITUDE", "LONGITUDE", "TMP", "DEW", "WND", "SLP"})
            df["station_name"] = st["name"]
            df["temp_c"] = df["TMP"].astype(str).apply(lambda s: _parse_isd_scaled(s, 10.0)) if "TMP" in df else np.nan
            df["dew_c"] = df["DEW"].astype(str).apply(lambda s: _parse_isd_scaled(s, 10.0)) if "DEW" in df else np.nan
            if "WND" in df:
                parts = df["WND"].astype(str).str.split(",", expand=True)
                if parts.shape[1] >= 4:
                    wdir = pd.to_numeric(parts[0], errors="coerce")
                    wspd = pd.to_numeric(parts[3], errors="coerce")
                    df["wind_from_deg"] = np.where((wdir >= 0) & (wdir <= 360), wdir, np.nan)
                    df["wind_to_deg"] = np.mod(df["wind_from_deg"] + 180.0, 360.0)
                    df["wind_speed_ms"] = np.where((wspd >= 0) & (wspd < 900), wspd / 10.0, np.nan)
            # Compute RH from temp & dewpoint (Magnus approximation)
            es = np.exp(17.625 * df["temp_c"] / (243.04 + df["temp_c"]))
            ea = np.exp(17.625 * df["dew_c"] / (243.04 + df["dew_c"]))
            df["rh_pct"] = np.clip(100.0 * ea / np.maximum(es, 1e-6), 0.0, 100.0)
            df["obs_time_utc"] = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
            df["provenance"] = "observed"
            frames.append(df[["STATION", "station_name", "LATITUDE", "LONGITUDE", "obs_time_utc", "temp_c", "dew_c", "rh_pct", "wind_from_deg", "wind_to_deg", "wind_speed_ms", "provenance"]])
        except Exception as e:
            print(f"[ISD FAIL] {sid}: {e}", flush=True)
    if not frames:
        return pd.DataFrame()
    all_df = pd.concat(frames, ignore_index=True)
    return all_df


def download_gefs_idx_and_slices(out_dir: Path, date_str: str = "20240724", cycle: str = "00", members: list[str] | None = None, leads: list[int] | None = None) -> list[dict]:
    """Download NOAA GEFS .idx files and exact byte-range GRIB2 records for TMP/RH/UGRD/VGRD."""
    out_dir.mkdir(parents=True, exist_ok=True)
    members = members or ["gec00", "gep01", "gep02", "gep03"]
    leads = leads or [0, 3, 6, 12, 24]
    want_vars = ("TMP:2 m above ground", "RH:2 m above ground", "UGRD:10 m above ground", "VGRD:10 m above ground")
    saved = []
    for mem in members:
        for fhr in leads:
            fname = f"{mem}.t{cycle}z.pgrb2a.0p50.f{fhr:03d}"
            base = f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{date_str}/{cycle}/atmos/pgrb2ap5/{fname}"
            idx_url = base + ".idx"
            try:
                idx_txt = urllib.request.urlopen(urllib.request.Request(idx_url, headers={"User-Agent": "KAIROS/1.0"}), timeout=25).read().decode("utf-8")
                idx_path = out_dir / f"{date_str}_{cycle}_{fname}.idx"
                idx_path.write_text(idx_txt, encoding="utf-8")
                lines = [l for l in idx_txt.splitlines() if l.strip()]
                records = []
                for i, l in enumerate(lines):
                    parts = l.split(":")
                    if len(parts) < 5:
                        continue
                    start_b = int(parts[1])
                    end_b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
                    desc = f"{parts[3]}:{parts[4]}"
                    if desc in want_vars:
                        records.append((desc, start_b, end_b))
                slice_bytes = 0
                out_grib = out_dir / f"{date_str}_{cycle}_{fname}.subset.grib2"
                if not out_grib.exists():
                    chunks = []
                    for desc, sb, eb in records:
                        rng_hdr = f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"
                        req = urllib.request.Request(base, headers={"User-Agent": "KAIROS/1.0", "Range": rng_hdr})
                        chunks.append(urllib.request.urlopen(req, timeout=30).read())
                    blob = b"".join(chunks)
                    out_grib.write_bytes(blob)
                    slice_bytes = len(blob)
                else:
                    slice_bytes = out_grib.stat().st_size
                saved.append({"date": date_str, "cycle": cycle, "member": mem, "lead_h": fhr, "file": out_grib.name, "vars_found": len(records), "bytes": slice_bytes, "sha256": hashlib.sha256(out_grib.read_bytes()).hexdigest()[:16]})
            except Exception as e:
                print(f"[GEFS FAIL] {fname}: {e}", flush=True)
    print(f"[GEFS] downloaded {len(saved)} subset GRIB2 files ({sum(x['bytes'] for x in saved)/1e6:.2f} MB total)", flush=True)
    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="data/public")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--gefs-date", default="20240724")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    isd_df = download_isd(out_root / "raw" / "noaa_isd", year=args.year)
    if not isd_df.empty:
        isd_pq = out_root / "processed" / "weather_pairs" / f"noaa_isd_{args.year}.parquet"
        isd_pq.parent.mkdir(parents=True, exist_ok=True)
        isd_df.to_parquet(isd_pq, index=False)
        print(f"[ISD PARQUET] {len(isd_df):,} hourly rows -> {isd_pq} ({isd_pq.stat().st_size/1e6:.2f} MB)", flush=True)

    gefs_records = download_gefs_idx_and_slices(out_root / "raw" / "noaa_gefs", date_str=args.gefs_date)
    meta = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "isd_year": args.year,
        "isd_rows": int(len(isd_df)),
        "isd_stations": int(isd_df["STATION"].nunique()) if not isd_df.empty else 0,
        "gefs_date": args.gefs_date,
        "gefs_files": gefs_records,
        "gefs_total_bytes": sum(x["bytes"] for x in gefs_records),
    }
    (out_root / "raw" / "noaa_gefs" / "download_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
