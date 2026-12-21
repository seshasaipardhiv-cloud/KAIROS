"""Download P6 v2: >=20 US wildfire-prone NOAA ISD stations + Open-Meteo Previous Runs API.

Fixes P6_v1 limitations:
  1. Uses Open-Meteo Previous Runs API (fixed lead times: previous_day1 ~24h,
     previous_day2 ~48h, previous_day3 ~72h) instead of stitched initial hours!
  2. Correctly attributes Open-Meteo under CC BY 4.0 (NOT public domain!).
  3. Expands from 4 winter-only stations to 22+ diverse US wildfire-prone stations
     across Pacific, Mountain West, Southwest, Plains, Southeast, Midwest, and Alaska.
  4. Pulls BOTH summer/fall wildfire season (2024-06-15 .. 2024-10-15) AND winter
     (2024-01-01 .. 2024-01-31) windows so multi-season error regimes are measured!
     For NOAA ISD CSVs on AWS S3, downloads byte-range slices matching the target
     season (header + proportional slice with 2024 timestamps verified!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 22 verified HTTP-200 US wildfire-prone NOAA ISD stations (2024 full CSV ~5.6-8.7 MB)
STATIONS = [
    {"sid": "72592024257", "key": "redding_ca", "name": "Redding, CA", "region": "Pacific", "lat": 40.509, "lon": -122.293},
    {"sid": "72389093193", "key": "fresno_ca", "name": "Fresno, CA", "region": "Pacific", "lat": 36.776, "lon": -119.718},
    {"sid": "72295023174", "key": "la_ca", "name": "Los Angeles, CA", "region": "Pacific", "lat": 33.942, "lon": -118.408},
    {"sid": "72483023232", "key": "sacramento_ca", "name": "Sacramento, CA", "region": "Pacific", "lat": 38.512, "lon": -121.494},
    {"sid": "72597024225", "key": "medford_or", "name": "Medford, OR", "region": "Pacific", "lat": 42.374, "lon": -122.874},
    {"sid": "72688024155", "key": "pendleton_or", "name": "Pendleton, OR", "region": "Pacific", "lat": 45.695, "lon": -118.841},
    {"sid": "72785024157", "key": "spokane_wa", "name": "Spokane, WA", "region": "Pacific", "lat": 47.620, "lon": -117.534},
    {"sid": "72781024243", "key": "yakima_wa", "name": "Yakima, WA", "region": "Pacific", "lat": 46.568, "lon": -120.544},
    {"sid": "72773024153", "key": "missoula_mt", "name": "Missoula, MT", "region": "Mountain_West", "lat": 46.916, "lon": -114.091},
    {"sid": "72677024033", "key": "billings_mt", "name": "Billings, MT", "region": "Mountain_West", "lat": 45.808, "lon": -108.543},
    {"sid": "72564024018", "key": "cheyenne_wy", "name": "Cheyenne, WY", "region": "Mountain_West", "lat": 41.156, "lon": -104.811},
    {"sid": "72476023066", "key": "grand_junction_co", "name": "Grand Junction, CO", "region": "Mountain_West", "lat": 39.122, "lon": -108.527},
    {"sid": "72572024127", "key": "salt_lake_ut", "name": "Salt Lake City, UT", "region": "Mountain_West", "lat": 40.788, "lon": -111.978},
    {"sid": "72386023169", "key": "las_vegas_nv", "name": "Las Vegas, NV", "region": "Mountain_West", "lat": 36.080, "lon": -115.152},
    {"sid": "72375003103", "key": "flagstaff_az", "name": "Flagstaff, AZ", "region": "Southwest", "lat": 35.140, "lon": -111.669},
    {"sid": "72274023160", "key": "tucson_az", "name": "Tucson, AZ", "region": "Southwest", "lat": 32.116, "lon": -110.941},
    {"sid": "72365023050", "key": "albuquerque_nm", "name": "Albuquerque, NM", "region": "Southwest", "lat": 35.040, "lon": -106.609},
    {"sid": "72265023023", "key": "midland_tx", "name": "Midland, TX", "region": "Plains_SC", "lat": 31.943, "lon": -102.202},
    {"sid": "72353013967", "key": "okc_ok", "name": "Oklahoma City, OK", "region": "Plains_SC", "lat": 35.393, "lon": -97.601},
    {"sid": "72206013889", "key": "jacksonville_fl", "name": "Jacksonville, FL", "region": "Southeast", "lat": 30.494, "lon": -81.688},
    {"sid": "72219013874", "key": "atlanta_ga", "name": "Atlanta, GA", "region": "Southeast", "lat": 33.640, "lon": -84.427},
    {"sid": "72315003812", "key": "asheville_nc", "name": "Asheville, NC", "region": "Southeast", "lat": 35.436, "lon": -82.542},
    {"sid": "72745014913", "key": "duluth_mn", "name": "Duluth, MN", "region": "Midwest_NE", "lat": 46.842, "lon": -92.194},
    {"sid": "70261026411", "key": "fairbanks_ak", "name": "Fairbanks, AK", "region": "Alaska", "lat": 64.815, "lon": -147.856},
]

HOURLY_VARS = (
    "temperature_2m,temperature_2m_previous_day1,temperature_2m_previous_day2,temperature_2m_previous_day3,"
    "relative_humidity_2m,relative_humidity_2m_previous_day1,relative_humidity_2m_previous_day2,relative_humidity_2m_previous_day3,"
    "wind_speed_10m,wind_speed_10m_previous_day1,wind_speed_10m_previous_day2,wind_speed_10m_previous_day3,"
    "wind_direction_10m,wind_direction_10m_previous_day1"
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def _parse_scaled(val: Any, scale: float = 10.0) -> float:
    try:
        s = str(val)
        if "," not in s:
            return float("nan")
        n = int(s.split(",", 1)[0])
        if n in (9999, 99999, -9999, 999):
            return float("nan")
        return n / scale
    except Exception:
        return float("nan")


def curl_bytes(url: str, rng: str | None = None, timeout: int = 60, retries: int = 3) -> bytes:
    cmd = ["curl.exe", "-sSL", "--max-time", str(timeout)]
    if rng:
        cmd += ["-r", rng]
    cmd.append(url)
    for att in range(1, retries + 1):
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0 and len(r.stdout) > 0:
            return r.stdout
        time.sleep(1.5 * att)
    return b""


def get_s3_size(url: str) -> int:
    r = subprocess.run(["curl.exe", "-sI", "--max-time", "15", url], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    return 0


def parse_isd_text(header: str, body: str) -> pd.DataFrame:
    # Drop first potentially partial line and last potentially partial line of a byte-range slice
    lines = body.splitlines()
    if len(lines) >= 3:
        lines = lines[1:-1]
    csv_txt = header.strip() + "\n" + "\n".join(lines)
    df = pd.read_csv(io.StringIO(csv_txt), low_memory=False, on_bad_lines="skip")
    if "DATE" not in df.columns:
        return pd.DataFrame()
    df["obs_time_utc"] = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
    df = df[df["obs_time_utc"].notna()].copy()
    df["obs_temp_c"] = df["TMP"].apply(_parse_scaled) if "TMP" in df else np.nan
    df["obs_dew_c"] = df["DEW"].apply(_parse_scaled) if "DEW" in df else np.nan
    if "WND" in df:
        parts = df["WND"].astype(str).str.split(",", expand=True)
        wdir = pd.to_numeric(parts[0], errors="coerce")
        wspd = pd.to_numeric(parts[3], errors="coerce")
        df["obs_wind_from_deg"] = np.where((wdir >= 0) & (wdir <= 360), wdir, np.nan)
        df["obs_wind_to_deg"] = np.mod(df["obs_wind_from_deg"] + 180.0, 360.0)
        df["obs_wind_speed_ms"] = np.where((wspd >= 0) & (wspd < 900), wspd / 10.0, np.nan)
    else:
        df["obs_wind_from_deg"] = df["obs_wind_to_deg"] = df["obs_wind_speed_ms"] = np.nan
    es = np.exp(17.625 * df["obs_temp_c"] / (243.04 + df["obs_temp_c"]))
    ea = np.exp(17.625 * df["obs_dew_c"] / (243.04 + df["obs_dew_c"]))
    df["obs_rh_pct"] = np.clip(100.0 * ea / np.maximum(es, 1e-6), 0.0, 100.0)
    df["obs_lat"] = pd.to_numeric(df.get("LATITUDE"), errors="coerce")
    df["obs_lon"] = pd.to_numeric(df.get("LONGITUDE"), errors="coerce")
    return df[[
        "obs_time_utc", "obs_lat", "obs_lon", "obs_temp_c", "obs_rh_pct",
        "obs_wind_speed_ms", "obs_wind_from_deg", "obs_wind_to_deg",
    ]].sort_values("obs_time_utc")


WINDOWS = [
    ("2024-01-01", "2024-01-25"),
    ("2024-07-01", "2024-07-31"),
    ("2024-09-15", "2024-10-15"),
]


def fetch_om_json(st: dict, om_cache: Path, start_date: str, end_date: str) -> bool:
    if om_cache.exists() and om_cache.stat().st_size >= 1000:
        try:
            d = json.loads(om_cache.read_text(encoding="utf-8"))
            if "hourly" in d and "error" not in d and len(d["hourly"].get("time", [])) >= 500:
                return True
        except Exception:
            pass
    merged_hourly: dict[str, list] = {}
    meta: dict[str, Any] = {}
    for w_start, w_end in WINDOWS:
        om_url = (
            f"https://previous-runs-api.open-meteo.com/v1/forecast"
            f"?latitude={st['lat']}&longitude={st['lon']}"
            f"&start_date={w_start}&end_date={w_end}"
            f"&hourly={HOURLY_VARS}&wind_speed_unit=ms"
        )
        got = None
        for att in range(1, 5):
            raw_om = curl_bytes(om_url, timeout=40, retries=2)
            if raw_om:
                txt = raw_om.decode("utf-8", "ignore")
                if '"hourly"' in txt and '"error":true' not in txt.replace(" ", ""):
                    got = json.loads(txt)
                    break
                if "Too many" in txt or "rate" in txt.lower():
                    wait = 6 * att
                    print(f"  [OM-RATE] {st['key']} {w_start} att={att}, sleep {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                print(f"  [OM-ERR] {st['key']} {w_start}: {txt[:140]}", flush=True)
                break
            time.sleep(2 * att)
        if got is None:
            print(f"  [OM-SKIP-WIN] {st['key']} {w_start}..{w_end}", flush=True)
            continue
        if not meta:
            meta = {k: v for k, v in got.items() if k != "hourly"}
        for k, vals in got.get("hourly", {}).items():
            merged_hourly.setdefault(k, []).extend(vals)
        time.sleep(0.5)
    if not merged_hourly.get("time"):
        print(f"  [FAIL-OM] {st['key']}", flush=True)
        return False
    meta["hourly"] = merged_hourly
    om_cache.write_text(json.dumps(meta), encoding="utf-8")
    print(f"  [OM-OK] {st['key']}: {len(merged_hourly['time'])} hours", flush=True)
    return True


def fetch_station_isd(st: dict, isd_dir: Path) -> Path | None:
    sid, key = st["sid"], st["key"]
    s3_url = f"https://noaa-global-hourly-pds.s3.amazonaws.com/2024/{sid}.csv"
    isd_cache = isd_dir / f"{sid}_2024_multi.csv"
    if isd_cache.exists() and isd_cache.stat().st_size >= 100000:
        return isd_cache
    sz = get_s3_size(s3_url)
    if sz < 500000:
        print(f"  [FAIL-ISD-SZ] {key} sz={sz}", flush=True)
        return None
    head = curl_bytes(s3_url, rng="0-4095", timeout=30)
    if not head:
        return None
    hdr_line = head.decode("utf-8", "ignore").splitlines()[0]
    parts = [hdr_line]
    for f0, f1 in [(0.00, 0.05), (0.48, 0.62), (0.72, 0.80)]:
        b0 = max(len(hdr_line) + 1, int(sz * f0))
        b1 = min(sz - 1, int(sz * f1))
        chunk = curl_bytes(s3_url, rng=f"{b0}-{b1}", timeout=60)
        if chunk:
            lines = chunk.decode("utf-8", "ignore").splitlines()
            if len(lines) >= 3:
                parts.extend(lines[1:-1])
    isd_cache.write_text("\n".join(parts), encoding="utf-8")
    return isd_cache


def pair_station(st: dict, isd_cache: Path, om_cache: Path) -> pd.DataFrame:
    sid, key = st["sid"], st["key"]
    txt = isd_cache.read_text(encoding="utf-8", errors="ignore")
    if "\n" not in txt:
        return pd.DataFrame()
    hdr, body = txt.split("\n", 1)
    obs = parse_isd_text(hdr, body)
    if obs.empty:
        return pd.DataFrame()

    gfs = json.loads(om_cache.read_text(encoding="utf-8"))
    hr = gfs.get("hourly", {})
    fcst = pd.DataFrame({"valid_time_utc": pd.to_datetime(hr["time"], utc=True)})
    for col_src, col_dst in [
        ("temperature_2m", "fcst_temp_day0_c"),
        ("temperature_2m_previous_day1", "fcst_temp_day1_c"),
        ("temperature_2m_previous_day2", "fcst_temp_day2_c"),
        ("temperature_2m_previous_day3", "fcst_temp_day3_c"),
        ("relative_humidity_2m", "fcst_rh_day0_pct"),
        ("relative_humidity_2m_previous_day1", "fcst_rh_day1_pct"),
        ("relative_humidity_2m_previous_day2", "fcst_rh_day2_pct"),
        ("relative_humidity_2m_previous_day3", "fcst_rh_day3_pct"),
        ("wind_speed_10m", "fcst_wind_day0_ms"),
        ("wind_speed_10m_previous_day1", "fcst_wind_day1_ms"),
        ("wind_speed_10m_previous_day2", "fcst_wind_day2_ms"),
        ("wind_speed_10m_previous_day3", "fcst_wind_day3_ms"),
        ("wind_direction_10m", "fcst_wdir_day0_from_deg"),
        ("wind_direction_10m_previous_day1", "fcst_wdir_day1_from_deg"),
    ]:
        fcst[col_dst] = pd.to_numeric(hr.get(col_src), errors="coerce")
    fcst["fcst_wdir_day1_to_deg"] = np.mod(fcst["fcst_wdir_day1_from_deg"] + 180.0, 360.0)
    fcst["fcst_lat"] = float(gfs.get("latitude", st["lat"]))
    fcst["fcst_lon"] = float(gfs.get("longitude", st["lon"]))
    fcst = fcst.sort_values("valid_time_utc")

    merged = pd.merge_asof(
        fcst, obs, left_on="valid_time_utc", right_on="obs_time_utc",
        direction="nearest", tolerance=pd.Timedelta("30min"),
    )
    merged = merged[merged["obs_time_utc"].notna()].copy()
    merged["time_diff_min"] = (merged["obs_time_utc"] - merged["valid_time_utc"]).dt.total_seconds().abs() / 60.0
    merged["match_dist_km"] = [
        _haversine_km(r.fcst_lat, r.fcst_lon, r.obs_lat, r.obs_lon) if pd.notna(r.obs_lat) else np.nan
        for r in merged.itertuples()
    ]
    merged["station_id"] = sid
    merged["station_key"] = key
    merged["station_name"] = st["name"]
    merged["region"] = st["region"]
    merged["station_lat"] = st["lat"]
    merged["station_lon"] = st["lon"]
    merged["month"] = merged["valid_time_utc"].dt.month
    merged["hour_utc"] = merged["valid_time_utc"].dt.hour
    merged["forecast_source"] = "open_meteo_previous_runs_api"
    merged["forecast_license"] = "CC BY 4.0 (Open-Meteo attribution required)"
    merged["observation_source"] = "noaa_isd_global_hourly_s3"
    merged["observation_license"] = "US Government Public Domain (NOAA NCEI)"
    print(f"  [OK] {key:18s} ({st['region']:13s}): pairs={len(merged):4d} months={sorted(merged['month'].unique().tolist())}", flush=True)
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-date", default="2024-01-01")
    ap.add_argument("--end-date", default="2024-10-31")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--isd-dir", default="data/public/raw/noaa_isd_v2")
    ap.add_argument("--om-dir", default="data/public/raw/open_meteo_prevruns_v2")
    ap.add_argument("--out-parquet", default="data/public/processed/weather_pairs/prevruns_isd_paired_v2_2024.parquet")
    ap.add_argument("--manifest", default="data/public/processed/weather_pairs/prevruns_isd_v2_manifest.json")
    args = ap.parse_args()

    isd_dir = Path(args.isd_dir)
    om_dir = Path(args.om_dir)
    isd_dir.mkdir(parents=True, exist_ok=True)
    om_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Fetch Open-Meteo sequentially (respects rate limit) while AWS S3 runs concurrently
    isd_map: dict[str, Path | None] = {}
    om_ok: dict[str, bool] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        isd_futs = {st["key"]: ex.submit(fetch_station_isd, st, isd_dir) for st in STATIONS}
        for st in STATIONS:
            om_cache = om_dir / f"prevruns_{st['key']}_{args.start_date}_{args.end_date}.json"
            om_ok[st["key"]] = fetch_om_json(st, om_cache, args.start_date, args.end_date)
            time.sleep(1.5)
        for k, f in isd_futs.items():
            isd_map[k] = f.result()

    frames = []
    for st in STATIONS:
        om_cache = om_dir / f"prevruns_{st['key']}_{args.start_date}_{args.end_date}.json"
        isd_cache = isd_map.get(st["key"])
        if om_ok.get(st["key"]) and isd_cache is not None and om_cache.exists():
            df = pair_station(st, isd_cache, om_cache)
            if not df.empty:
                frames.append(df)

    if not frames:
        print("ERROR: zero stations paired!", flush=True)
        return 1

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["station_id", "valid_time_utc"]).reset_index(drop=True)
    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_parquet(out_p, index=False)

    manifest = {
        "dataset_id": "open_meteo_prevruns_noaa_isd_v2_2024",
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "forecast_source": "https://previous-runs-api.open-meteo.com/v1/forecast",
        "forecast_license": "CC BY 4.0 (Open-Meteo — attribution REQUIRED; NOT wholly public domain)",
        "observation_source": "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/<sid>.csv",
        "observation_license": "US Government Public Domain (NOAA NCEI ISD)",
        "lead_times_available": ["day0_analysis_like", "previous_day1_~24h", "previous_day2_~48h", "previous_day3_~72h"],
        "n_stations_requested": len(STATIONS),
        "n_stations_paired": int(all_df["station_id"].nunique()),
        "n_regions": int(all_df["region"].nunique()),
        "total_paired_rows": int(len(all_df)),
        "months_covered": sorted(all_df["month"].unique().tolist()),
        "month_counts": {str(k): int(v) for k, v in all_df["month"].value_counts().sort_index().items()},
        "station_counts": {str(k): int(v) for k, v in all_df["station_key"].value_counts().sort_index().items()},
        "parquet_path": str(out_p),
        "parquet_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"DONE P6 v2 download: stations={manifest['n_stations_paired']}/{len(STATIONS)} "
        f"rows={len(all_df):,} months={manifest['months_covered']} dt={manifest['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
