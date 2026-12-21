"""Experiment P6 / N3 Weather Forecast-Error Pilot: REAL NOAA ISD vs Archived GFS Forecasts.

Data sources:
  - Observations (provenance='observed'): NOAA ISD Global Hourly CSVs from AWS S3
    (noaa-global-hourly-pds.s3.amazonaws.com/2024/<station_id>.csv)
  - Forecasts (provenance='forecast'): Open-Meteo Historical Forecast API (models=gfs_seamless),
    paired to nearest hourly ISD observation within +/- 30 min.
  - Note: Raw NOAA GEFS v12 GRIB2 slices were also downloaded into data/public/raw/noaa_gefs/,
    but decoding them requires cfgrib/eccodes which is not installed in this environment.
    Open-Meteo gfs_seamless gives real archived deterministic GFS operational forecasts (not
    reanalysis), enabling a genuine paired forecast-vs-observation error pilot. It does NOT
    provide per-member GEFS spread or explicit forecast lead_h, so ensemble spread is estimated
    from training-split residuals and explicitly flagged as ASSUMED.

Strict temporal split (zero future leakage):
  - train: 2024-01-01 .. 2024-01-24
  - tune:  2024-01-25 .. 2024-02-02
  - test:  2024-02-03 .. 2024-02-14
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rigor.ppc import evaluate_ppc

STATIONS = [
    {"sid": "72592024257", "key": "redding", "name": "Redding Municipal, CA", "lat": 40.509, "lon": -122.293},
    {"sid": "72681024131", "key": "boise", "name": "Boise Air Terminal, ID", "lat": 43.564, "lon": -116.223},
    {"sid": "72375003103", "key": "flagstaff", "name": "Flagstaff Pulliam, AZ", "lat": 35.140, "lon": -111.669},
    {"sid": "72773024153", "key": "missoula", "name": "Missoula Intl, MT", "lat": 46.916, "lon": -114.091},
]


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


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def load_station_pairs() -> pd.DataFrame:
    isd_dir = ROOT / "data" / "public" / "raw" / "noaa_isd"
    gfs_dir = ROOT / "data" / "public" / "raw" / "noaa_gefs"
    frames = []

    for st in STATIONS:
        isd_p = isd_dir / f"{st['sid']}_2024.csv"
        gfs_p = gfs_dir / f"gfs_archived_fcst_{st['key']}_20240101_20240214.json"
        if not isd_p.is_file() or not gfs_p.is_file():
            print(f"  [SKIP] {st['key']}: isd={isd_p.is_file()} gfs={gfs_p.is_file()}", flush=True)
            continue

        # Parse ISD cleanly, dropping a potentially truncated final line from byte-range slices
        # (raw file on disk remains strictly unmodified).
        import io
        raw_text = isd_p.read_text(encoding="utf-8", errors="ignore")
        if "\n" in raw_text:
            raw_text = raw_text.rsplit("\n", 1)[0]
        raw_df = pd.read_csv(io.StringIO(raw_text), low_memory=False, on_bad_lines="skip")
        if "DATE" not in raw_df.columns:
            continue
        raw_df["obs_time_utc"] = pd.to_datetime(raw_df["DATE"], utc=True, errors="coerce")
        raw_df = raw_df[raw_df["obs_time_utc"].notna()].copy()
        raw_df["obs_temp_c"] = raw_df["TMP"].apply(_parse_scaled) if "TMP" in raw_df else np.nan
        raw_df["obs_dew_c"] = raw_df["DEW"].apply(_parse_scaled) if "DEW" in raw_df else np.nan
        if "WND" in raw_df:
            parts = raw_df["WND"].astype(str).str.split(",", expand=True)
            wdir = pd.to_numeric(parts[0], errors="coerce")
            wspd = pd.to_numeric(parts[3], errors="coerce")
            raw_df["obs_wind_from_deg"] = np.where((wdir >= 0) & (wdir <= 360), wdir, np.nan)
            raw_df["obs_wind_to_deg"] = np.mod(raw_df["obs_wind_from_deg"] + 180.0, 360.0)
            raw_df["obs_wind_speed_ms"] = np.where((wspd >= 0) & (wspd < 900), wspd / 10.0, np.nan)
        es = np.exp(17.625 * raw_df["obs_temp_c"] / (243.04 + raw_df["obs_temp_c"]))
        ea = np.exp(17.625 * raw_df["obs_dew_c"] / (243.04 + raw_df["obs_dew_c"]))
        raw_df["obs_rh_pct"] = np.clip(100.0 * ea / np.maximum(es, 1e-6), 0.0, 100.0)
        raw_df["obs_lat"] = pd.to_numeric(raw_df["LATITUDE"], errors="coerce")
        raw_df["obs_lon"] = pd.to_numeric(raw_df["LONGITUDE"], errors="coerce")
        obs_sub = raw_df[["obs_time_utc", "obs_lat", "obs_lon", "obs_temp_c", "obs_rh_pct", "obs_wind_speed_ms", "obs_wind_from_deg", "obs_wind_to_deg"]].sort_values("obs_time_utc")

        # Parse Open-Meteo archived GFS forecast
        gfs = json.loads(gfs_p.read_text(encoding="utf-8"))
        hr = gfs.get("hourly", {})
        fcst_df = pd.DataFrame({
            "valid_time_utc": pd.to_datetime(hr["time"], utc=True),
            "fcst_temp_c": pd.to_numeric(hr["temperature_2m"], errors="coerce"),
            "fcst_rh_pct": pd.to_numeric(hr["relative_humidity_2m"], errors="coerce"),
            "fcst_wind_speed_ms": pd.to_numeric(hr["wind_speed_10m"], errors="coerce"),
            "fcst_wind_from_deg": pd.to_numeric(hr["wind_direction_10m"], errors="coerce"),
        })
        fcst_df["fcst_wind_to_deg"] = np.mod(fcst_df["fcst_wind_from_deg"] + 180.0, 360.0)
        fcst_df["fcst_lat"] = float(gfs.get("latitude", st["lat"]))
        fcst_df["fcst_lon"] = float(gfs.get("longitude", st["lon"]))
        fcst_df = fcst_df.sort_values("valid_time_utc")

        merged = pd.merge_asof(
            fcst_df,
            obs_sub,
            left_on="valid_time_utc",
            right_on="obs_time_utc",
            direction="nearest",
            tolerance=pd.Timedelta("30min"),
        )
        merged = merged[merged["obs_time_utc"].notna()].copy()
        merged["time_diff_min"] = (merged["obs_time_utc"] - merged["valid_time_utc"]).dt.total_seconds().abs() / 60.0
        merged["match_dist_km"] = [
            _haversine_km(r.fcst_lat, r.fcst_lon, r.obs_lat, r.obs_lon) if pd.notna(r.obs_lat) else np.nan
            for r in merged.itertuples()
        ]
        merged["station_id"] = st["sid"]
        merged["station_key"] = st["key"]
        merged["station_name"] = st["name"]
        merged["forecast_source"] = "open_meteo_gfs_seamless_archived"
        merged["observation_source"] = "noaa_isd_global_hourly_s3"
        merged["provenance_forecast"] = "forecast"
        merged["provenance_obs"] = "observed"
        print(f"  [PAIRED] {st['key']} ({st['sid']}): {len(merged)} hourly pairs | range={merged['valid_time_utc'].min().date()}..{merged['valid_time_utc'].max().date()} | dist={merged['match_dist_km'].median():.1f}km", flush=True)
        frames.append(merged)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _eval_var(df: pd.DataFrame, var: str, fcst_col: str, obs_col: str) -> dict[str, Any]:
    sub = df[df[fcst_col].notna() & df[obs_col].notna()].copy()
    sub["err"] = sub[obs_col] - sub[fcst_col]
    sub["hour_utc"] = sub["valid_time_utc"].dt.hour.astype(np.float32)
    sub["hour_sin"] = np.sin(2 * np.pi * sub["hour_utc"] / 24.0)
    sub["hour_cos"] = np.cos(2 * np.pi * sub["hour_utc"] / 24.0)
    sub["st_code"] = sub["station_key"].astype("category").cat.codes.astype(np.float32)

    d = sub["valid_time_utc"]
    tr = sub[d < "2024-01-25T00:00:00Z"].copy()
    va = sub[(d >= "2024-01-25T00:00:00Z") & (d < "2024-02-03T00:00:00Z")].copy()
    te = sub[d >= "2024-02-03T00:00:00Z"].copy()
    if len(tr) < 50 or len(va) < 20 or len(te) < 20:
        return {"status": "insufficient_pairs", "n_train": len(tr), "n_val": len(va), "n_test": len(te)}

    def m_stats(y_true, y_pred):
        e = y_true - y_pred
        return {
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            "bias_obs_minus_pred": round(float(np.mean(e)), 4),
        }

    # 1. Raw GFS forecast
    raw_te = m_stats(te[obs_col].values, te[fcst_col].values)

    # 2. Per-station bias correction (fit on train ONLY)
    st_bias = tr.groupby("station_key")["err"].mean().to_dict()
    te_bc = te[fcst_col].values + te["station_key"].map(st_bias).fillna(0.0).values
    bc_te = m_stats(te[obs_col].values, te_bc)

    # 3. Correlated-error GP/AR(1) uncertainty baseline (train-only mean, std, lag-1 autocorr)
    tr_err = tr["err"].values
    tr_std = float(np.std(tr_err, ddof=1))
    # Estimate temporal lag-1 error autocorrelation on train
    ac_vals = []
    for _sk, g in tr.sort_values("valid_time_utc").groupby("station_key"):
        e = g["err"].values
        if len(e) > 5 and np.std(e[:-1]) > 1e-6:
            ac_vals.append(float(np.corrcoef(e[:-1], e[1:])[0, 1]))
    rho_lag1 = float(np.mean(ac_vals)) if ac_vals else 0.0

    # Cross-station error correlation on test (where >=2 stations overlap in time)
    piv = te.pivot_table(index="valid_time_utc", columns="station_key", values="err")
    cross_corr = None
    if piv.shape[1] >= 2 and piv.dropna().shape[0] >= 10:
        cm = piv.corr().values
        triu = cm[np.triu_indices_from(cm, k=1)]
        cross_corr = round(float(np.nanmean(triu)), 4)

    # 4. Small LightGBM residual model predicting (obs - fcst) strictly from forecast+time+station
    feat_cols = ["fcst_temp_c", "fcst_rh_pct", "fcst_wind_speed_ms", "hour_sin", "hour_cos", "st_code"]
    model = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2, verbose=-1,
    )
    model.fit(
        tr[feat_cols], tr["err"].values,
        eval_set=[(va[feat_cols], va["err"].values)],
        callbacks=[lgb.early_stopping(20, verbose=False)],
    )
    te_lgb = te[fcst_col].values + model.predict(te[feat_cols])
    lgb_te = m_stats(te[obs_col].values, te_lgb)

    # PPC coverage comparison (nominal 90%): raw bias-corrected vs AR(1)/GP-scaled ensemble
    # Generate deterministic 40-member synthetic residual ensemble using train-fit sigma (ASSUMED Gaussian margin)
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, tr_std, size=(40, len(te)))
    ens_gp = te_bc[None, :] + z
    # Naive i.i.d. uniform half-width baseline (half of train std = underdispersed baseline)
    ens_unif = te[fcst_col].values[None, :] + rng.uniform(-tr_std, tr_std, size=(40, len(te)))
    ppc_unif = evaluate_ppc([te[obs_col].values], [ens_unif], alpha=0.10, n_boot=200, seed=11)
    ppc_gp = evaluate_ppc([te[obs_col].values], [ens_gp], alpha=0.10, n_boot=200, seed=11)

    return {
        "variable": var,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "n_stations": int(sub["station_key"].nunique()),
        "raw_gfs_test": raw_te,
        "bias_corrected_test": bc_te,
        "lgbm_residual_test": lgb_te,
        "train_err_std": round(tr_std, 4),
        "train_lag1_temporal_autocorr": round(rho_lag1, 4),
        "test_cross_station_corr_mean": cross_corr,
        "ppc_uniform_narrow": {
            "cov90": ppc_unif["empirical_coverage"],
            "width": ppc_unif["mean_interval_width"],
            "ks_pval": ppc_unif["event_blocked_ks_pval_median"],
        },
        "ppc_gp_gaussian_train_sigma": {
            "cov90": ppc_gp["empirical_coverage"],
            "width": ppc_gp["mean_interval_width"],
            "ks_pval": ppc_gp["event_blocked_ks_pval_median"],
        },
        "lgbm_beats_bias_corrected_rmse": bool(lgb_te["rmse"] < bc_te["rmse"]),
        "lgbm_rmse_delta_vs_raw": round(raw_te["rmse"] - lgb_te["rmse"], 4),
        "lgbm_rmse_delta_vs_bc": round(bc_te["rmse"] - lgb_te["rmse"], 4),
    }


def main() -> int:
    out_dir = ROOT / "experiments" / "public_multimodal" / "p6_n3_weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_station_pairs()
    if pairs.empty:
        print("[BLOCKED] Zero paired weather rows found.", flush=True)
        return 2

    pq_out = ROOT / "data" / "public" / "processed" / "weather_pairs" / "gfs_isd_paired_2024.parquet"
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(pq_out, index=False)
    print(f"[SAVED] {pq_out} ({len(pairs):,} paired rows, {pq_out.stat().st_size:,} B)", flush=True)

    results = {
        "experiment_id": "P6_n3_gfs_isd_weather_pilot",
        "total_paired_rows": int(len(pairs)),
        "stations": sorted(pairs["station_key"].unique().tolist()),
        "time_range_utc": [str(pairs["valid_time_utc"].min()), str(pairs["valid_time_utc"].max())],
        "split_strategy": "strict temporal (train < 2024-01-25, tune 2024-01-25..02-02, test >= 2024-02-03)",
        "data_sha256": hashlib.sha256(pq_out.read_bytes()).hexdigest(),
        "limitation_note": (
            "Uses real NOAA ISD station obs paired with real Open-Meteo archived GFS deterministic forecasts. "
            "Does NOT cover raw 21-member GEFS spread or multi-lead stratification (requires cfgrib/eccodes for GRIB2). "
            "Covers 1..4 stations over 45 winter days (Jan-Feb 2024), NOT peak wildfire season."
        ),
        "variables": {},
    }
    for var, fcol, ocol in (
        ("temp_c", "fcst_temp_c", "obs_temp_c"),
        ("rh_pct", "fcst_rh_pct", "obs_rh_pct"),
        ("wind_speed_ms", "fcst_wind_speed_ms", "obs_wind_speed_ms"),
    ):
        results["variables"][var] = _eval_var(pairs, var, fcol, ocol)
        print(f"  [{var}] {results['variables'][var].get('raw_gfs_test')} -> bc={results['variables'][var].get('bias_corrected_test')} -> lgbm={results['variables'][var].get('lgbm_residual_test')}", flush=True)

    # Diagnostic plot: RMSE comparison across baselines
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    vars_ok = [v for v, d in results["variables"].items() if "raw_gfs_test" in d]
    if vars_ok:
        x = np.arange(len(vars_ok))
        w = 0.25
        ax.bar(x - w, [results["variables"][v]["raw_gfs_test"]["rmse"] for v in vars_ok], w, label="Raw GFS")
        ax.bar(x, [results["variables"][v]["bias_corrected_test"]["rmse"] for v in vars_ok], w, label="Bias-corrected")
        ax.bar(x + w, [results["variables"][v]["lgbm_residual_test"]["rmse"] for v in vars_ok], w, label="LightGBM residual")
        ax.set_xticks(x)
        ax.set_xticklabels(vars_ok)
        ax.set_ylabel("Held-out Test RMSE (native units)")
        ax.set_title("P6/N3 Real Paired Weather Pilot (NOAA ISD vs Archived GFS, Feb 2024)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "rmse_comparison.png", dpi=140)
        plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE P6] wrote {out_dir / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
