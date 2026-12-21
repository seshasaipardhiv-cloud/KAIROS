"""Experiment P6 v2 / N3 Weather Forecast-Error Evaluation (Fixed-Lead Multi-Station).

Data sources:
  - Observations (provenance='observed'): NOAA ISD Global Hourly CSVs (AWS S3, US Gov Public Domain).
  - Forecasts (provenance='forecast'): Open-Meteo Previous Runs API (CC BY 4.0 attribution required!
    NOT wholly public domain). True fixed lead times: previous_day1 (~24h), previous_day2 (~48h),
    previous_day3 (~72h).

Preserves P6_v1 (experiments/public_multimodal/p6_n3_weather/) completely untouched.
Writes all outputs to experiments/public_multimodal/p6_n3_weather_v2/.

Evaluations:
  1. Leave-One-Station-Out (LOSO) spatial generalization across ALL paired stations (day1 lead).
  2. Strict temporal holdout: train (Jan..Aug 2024) -> held-out test (Sep..Oct 2024 fire season).
  3. Lead-time error degradation curve (day1 ~24h, day2 ~48h, day3 ~72h).
  4. Spatial cross-station error correlation & temporal lag-1 autocorrelation.

Models compared (for temp_c, rh_pct, wind_speed_ms):
  1. raw_forecast
  2. bias_corrected (train-only mean bias)
  3. gp_residual (RBF + WhiteKernel GaussianProcessRegressor on train subsample -> mean + sigma!)
  4. lgb_residual (LightGBM point residual + residual-std & quantile 90% interval!)

Uncertainty diagnostics:
  - PIT histogram & KS statistic (vs Uniform(0,1))
  - Empirical coverage (80%, 90%, 95%) & mean interval width
  - Spread-skill ratio (RMSE / mean predictive sigma; ~1.0 = well-calibrated)
  - Station-cluster bootstrap 95% CIs on RMSE
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

VARS = [
    ("temp_c", "obs_temp_c", "fcst_temp_day1_c", "fcst_temp_day2_c", "fcst_temp_day3_c"),
    ("rh_pct", "obs_rh_pct", "fcst_rh_day1_pct", "fcst_rh_day2_pct", "fcst_rh_day3_pct"),
    ("wind_speed_ms", "obs_wind_speed_ms", "fcst_wind_day1_ms", "fcst_wind_day2_ms", "fcst_wind_day3_ms"),
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hr = out["valid_time_utc"].dt.hour.astype(np.float64)
    doy = out["valid_time_utc"].dt.dayofyear.astype(np.float64)
    out["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return out


def uq_metrics(y_err: np.ndarray, pred_mean: np.ndarray, pred_std: np.ndarray) -> dict[str, Any]:
    std_s = np.maximum(pred_std, 1e-4)
    z = (y_err - pred_mean) / std_s
    pit = stats.norm.cdf(z)
    ks_stat, ks_p = stats.kstest(pit, "uniform")
    rmse = float(np.sqrt(mean_squared_error(y_err, pred_mean)))
    mae = float(mean_absolute_error(y_err, pred_mean))
    bias = float(np.mean(pred_mean - y_err))
    cov80 = float(np.mean(np.abs(z) <= stats.norm.ppf(0.90)))
    cov90 = float(np.mean(np.abs(z) <= stats.norm.ppf(0.95)))
    cov95 = float(np.mean(np.abs(z) <= stats.norm.ppf(0.975)))
    w90 = float(np.mean(2.0 * stats.norm.ppf(0.95) * std_s))
    spread_skill = float(np.mean(std_s) / max(rmse, 1e-6))
    return {
        "n": int(len(y_err)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "bias": round(bias, 4),
        "mean_sigma": round(float(np.mean(std_s)), 4),
        "spread_skill_ratio": round(spread_skill, 4),
        "cov80": round(cov80, 4),
        "cov90": round(cov90, 4),
        "cov95": round(cov95, 4),
        "width90": round(w90, 4),
        "pit_ks_stat": round(float(ks_stat), 4),
        "pit_ks_p": round(float(ks_p), 6),
    }


def station_boot_ci_rmse(err: np.ndarray, pred: np.ndarray, stations: np.ndarray, n_boot: int = 300, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(stations)
    idx_by_s = [np.where(stations == s)[0] for s in uniq]
    vals = []
    for _ in range(n_boot):
        ch = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_s[c] for c in ch])
        vals.append(float(np.sqrt(mean_squared_error(err[idx], pred[idx]))))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def fit_predict_gp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, max_gp: int = 600, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if len(X_tr) > max_gp:
        idx = rng.choice(len(X_tr), size=max_gp, replace=False)
        X_sub, y_sub = X_tr[idx], y_tr[idx]
    else:
        X_sub, y_sub = X_tr, y_tr
    sc = StandardScaler()
    Xs = sc.fit_transform(X_sub)
    Xt = sc.transform(X_te)
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.5, length_scale_bounds=(0.2, 10.0)) + WhiteKernel(
        noise_level=max(float(np.var(y_sub)) * 0.5, 1e-3), noise_level_bounds=(1e-3, 1e3)
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
    gp.fit(Xs, y_sub)
    mu, sd = gp.predict(Xt, return_std=True)
    return mu, sd


def eval_variable_temporal(df: pd.DataFrame, var: str, obs_col: str, f1_col: str, seed: int = 42) -> tuple[dict[str, Any], np.ndarray]:
    sub = df[df[obs_col].notna() & df[f1_col].notna()].copy()
    sub["err"] = sub[obs_col] - sub[f1_col]
    feat_cols = [f1_col, "hour_sin", "hour_cos", "doy_sin", "doy_cos", "station_lat", "station_lon"]
    tr_m = (sub["month"] <= 8).to_numpy()
    te_m = (sub["month"] >= 9).to_numpy()
    if tr_m.sum() < 100 or te_m.sum() < 50:
        # Fallback: chronological 75/25 split
        sub = sub.sort_values("valid_time_utc").reset_index(drop=True)
        cut = int(len(sub) * 0.75)
        tr_m = np.zeros(len(sub), dtype=bool); tr_m[:cut] = True
        te_m = ~tr_m

    X_tr = sub.loc[tr_m, feat_cols].to_numpy(dtype=np.float64)
    X_te = sub.loc[te_m, feat_cols].to_numpy(dtype=np.float64)
    y_tr = sub.loc[tr_m, "err"].to_numpy(dtype=np.float64)
    y_te = sub.loc[te_m, "err"].to_numpy(dtype=np.float64)
    st_te = sub.loc[te_m, "station_key"].to_numpy()

    raw_std = float(np.std(y_tr))
    bc_mu = float(np.mean(y_tr))
    bc_std = float(np.std(y_tr - bc_mu))

    gp_mu, gp_sd = fit_predict_gp(X_tr, y_tr, X_te, max_gp=600, seed=seed)

    lgb_m = lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=30,
        subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1,
    )
    lgb_m.fit(X_tr, y_tr)
    lgb_mu_tr = lgb_m.predict(X_tr)
    lgb_mu = lgb_m.predict(X_te)
    lgb_sd = float(np.std(y_tr - lgb_mu_tr))

    res = {
        "n_train": int(tr_m.sum()),
        "n_test": int(te_m.sum()),
        "n_stations_test": int(len(np.unique(st_te))),
        "raw": uq_metrics(y_te, np.zeros_like(y_te), np.full_like(y_te, raw_std)),
        "bias_corrected": uq_metrics(y_te, np.full_like(y_te, bc_mu), np.full_like(y_te, bc_std)),
        "gp_residual": uq_metrics(y_te, gp_mu, gp_sd),
        "lgb_residual": uq_metrics(y_te, lgb_mu, np.full_like(y_te, lgb_sd)),
        "ci95_station_rmse_raw": station_boot_ci_rmse(y_te, np.zeros_like(y_te), st_te),
        "ci95_station_rmse_bc": station_boot_ci_rmse(y_te, np.full_like(y_te, bc_mu), st_te),
        "ci95_station_rmse_gp": station_boot_ci_rmse(y_te, gp_mu, st_te),
        "ci95_station_rmse_lgb": station_boot_ci_rmse(y_te, lgb_mu, st_te),
    }
    pit_gp = stats.norm.cdf((y_te - gp_mu) / np.maximum(gp_sd, 1e-4))
    return res, pit_gp


def eval_variable_loso(df: pd.DataFrame, obs_col: str, f1_col: str, seed: int = 42) -> dict[str, Any]:
    sub = df[df[obs_col].notna() & df[f1_col].notna()].copy()
    sub["err"] = sub[obs_col] - sub[f1_col]
    feat_cols = [f1_col, "hour_sin", "hour_cos", "doy_sin", "doy_cos", "station_lat", "station_lon"]
    stations = sorted(sub["station_key"].unique().tolist())

    all_y, all_bc, all_gp, all_gp_sd, all_lgb, all_lgb_sd, all_st = [], [], [], [], [], [], []
    per_station = {}
    for st in stations:
        te_m = (sub["station_key"] == st).to_numpy()
        tr_m = ~te_m
        if te_m.sum() < 20 or tr_m.sum() < 100:
            continue
        X_tr = sub.loc[tr_m, feat_cols].to_numpy(dtype=np.float64)
        X_te = sub.loc[te_m, feat_cols].to_numpy(dtype=np.float64)
        y_tr = sub.loc[tr_m, "err"].to_numpy(dtype=np.float64)
        y_te = sub.loc[te_m, "err"].to_numpy(dtype=np.float64)
        bc_mu = float(np.mean(y_tr))
        gp_mu, gp_sd = fit_predict_gp(X_tr, y_tr, X_te, max_gp=400, seed=seed)
        lm = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.05, num_leaves=23, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1,
        )
        lm.fit(X_tr, y_tr)
        lgb_sd = float(np.std(y_tr - lm.predict(X_tr)))
        lgb_mu = lm.predict(X_te)

        all_y.append(y_te)
        all_bc.append(np.full_like(y_te, bc_mu))
        all_gp.append(gp_mu)
        all_gp_sd.append(gp_sd)
        all_lgb.append(lgb_mu)
        all_lgb_sd.append(np.full_like(y_te, lgb_sd))
        all_st.append(np.full(len(y_te), st))

        per_station[st] = {
            "n": int(len(y_te)),
            "raw_rmse": round(float(np.sqrt(np.mean(y_te ** 2))), 4),
            "bc_rmse": round(float(np.sqrt(mean_squared_error(y_te, np.full_like(y_te, bc_mu)))), 4),
            "gp_rmse": round(float(np.sqrt(mean_squared_error(y_te, gp_mu))), 4),
            "lgb_rmse": round(float(np.sqrt(mean_squared_error(y_te, lgb_mu))), 4),
        }

    yv = np.concatenate(all_y)
    bcv = np.concatenate(all_bc)
    gpv, gpsd = np.concatenate(all_gp), np.concatenate(all_gp_sd)
    lgbv, lgbsd = np.concatenate(all_lgb), np.concatenate(all_lgb_sd)
    stv = np.concatenate(all_st)
    raw_sd = float(np.std(yv))
    return {
        "n_stations": len(per_station),
        "n_rows": int(len(yv)),
        "raw": uq_metrics(yv, np.zeros_like(yv), np.full_like(yv, raw_sd)),
        "bias_corrected": uq_metrics(yv, bcv, np.full_like(yv, float(np.std(yv - bcv)))),
        "gp_residual": uq_metrics(yv, gpv, gpsd),
        "lgb_residual": uq_metrics(yv, lgbv, lgbsd),
        "ci95_station_rmse_raw": station_boot_ci_rmse(yv, np.zeros_like(yv), stv),
        "ci95_station_rmse_gp": station_boot_ci_rmse(yv, gpv, stv),
        "ci95_station_rmse_lgb": station_boot_ci_rmse(yv, lgbv, stv),
        "per_station": per_station,
    }


def error_structure(df: pd.DataFrame, obs_col: str, f1_col: str) -> dict[str, Any]:
    sub = df[df[obs_col].notna() & df[f1_col].notna()].copy()
    sub["err"] = sub[obs_col] - sub[f1_col]
    sub = sub.sort_values(["station_key", "valid_time_utc"])
    # Temporal lag-1 autocorrelation (within-station, adjacent hours)
    lags = []
    for _, g in sub.groupby("station_key"):
        dt_h = g["valid_time_utc"].diff().dt.total_seconds() / 3600.0
        e = g["err"].to_numpy()
        m = (dt_h == 1.0).to_numpy()
        if m.sum() > 20:
            lags.append(float(np.corrcoef(e[:-1][m[1:]], e[1:][m[1:]])[0, 1]))
    # Spatial cross-station error correlation matrix (mean off-diagonal)
    piv = sub.pivot_table(index="valid_time_utc", columns="station_key", values="err")
    corr = piv.corr(min_periods=50).to_numpy()
    iu = np.triu_indices_from(corr, k=1)
    off = corr[iu]
    off = off[np.isfinite(off)]
    return {
        "temporal_lag1_autocorr_mean": round(float(np.mean(lags)), 4) if lags else None,
        "spatial_offdiag_corr_mean": round(float(np.mean(off)), 4) if len(off) else None,
        "spatial_offdiag_corr_max": round(float(np.max(off)), 4) if len(off) else None,
        "n_station_pairs": int(len(off)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/public/processed/weather_pairs/prevruns_isd_paired_v2_2024.parquet")
    ap.add_argument("--out-dir", default="experiments/public_multimodal/p6_n3_weather_v2")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_path = Path(args.parquet)
    df = add_features(pd.read_parquet(p_path))
    t0 = time.perf_counter()

    print(f"[P6 v2] loaded rows={len(df):,} stations={df['station_id'].nunique()} months={sorted(df['month'].unique().tolist())}", flush=True)

    # Lead-time degradation curves
    lead_curves: dict[str, dict[str, Any]] = {}
    temporal_res: dict[str, Any] = {}
    loso_res: dict[str, Any] = {}
    err_struct: dict[str, Any] = {}
    pits: dict[str, np.ndarray] = {}

    for var, obs_col, f1, f2, f3 in VARS:
        lc = {}
        for lbl, col in [("day1_24h", f1), ("day2_48h", f2), ("day3_72h", f3)]:
            sub = df[df[obs_col].notna() & df[col].notna()]
            e = (sub[obs_col] - sub[col]).to_numpy()
            lc[lbl] = {
                "n": int(len(e)),
                "mae": round(float(np.mean(np.abs(e))), 4),
                "rmse": round(float(np.sqrt(np.mean(e ** 2))), 4),
                "bias": round(float(np.mean(-e)), 4),
            }
        lead_curves[var] = lc
        t_r, pit_gp = eval_variable_temporal(df, var, obs_col, f1, seed=args.seed)
        temporal_res[var] = t_r
        pits[var] = pit_gp
        loso_res[var] = eval_variable_loso(df, obs_col, f1, seed=args.seed)
        err_struct[var] = error_structure(df, obs_col, f1)
        print(
            f"  [{var:13s}] lead RMSE d1={lc['day1_24h']['rmse']} d2={lc['day2_48h']['rmse']} d3={lc['day3_72h']['rmse']} | "
            f"LOSO raw={loso_res[var]['raw']['rmse']} gp={loso_res[var]['gp_residual']['rmse']} lgb={loso_res[var]['lgb_residual']['rmse']}",
            flush=True,
        )

    # Diagnostic plot: Lead degradation + PIT histograms
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for i, (var, _, _, _, _) in enumerate(VARS):
        lc = lead_curves[var]
        axes[0, i].bar(["day1 (~24h)", "day2 (~48h)", "day3 (~72h)"], [lc[k]["rmse"] for k in ("day1_24h", "day2_48h", "day3_72h")], color=["#2563eb", "#f59e0b", "#dc2626"])
        axes[0, i].set_title(f"{var} Raw RMSE by Lead")
        axes[0, i].set_ylabel("RMSE")

        axes[1, i].hist(pits[var], bins=10, range=(0, 1), density=True, color="#059669", alpha=0.8, edgecolor="white")
        axes[1, i].axhline(1.0, color="k", ls="--", lw=1)
        axes[1, i].set_title(f"{var} GP Temporal-Test PIT (KS={temporal_res[var]['gp_residual']['pit_ks_stat']:.3f})")
        axes[1, i].set_xlabel("PIT value")
    plt.tight_layout()
    fig.savefig(out_dir / "p6_v2_diagnostics.png", dpi=140)
    plt.close(fig)

    metrics = {
        "experiment_id": "P6_n3_weather_v2",
        "dataset_path": str(p_path),
        "dataset_sha256": hashlib.sha256(p_path.read_bytes()).hexdigest(),
        "licenses": {
            "forecast_open_meteo_previous_runs": "CC BY 4.0 (attribution REQUIRED; NOT public domain)",
            "observation_noaa_isd": "US Government Public Domain (NOAA NCEI)",
        },
        "total_rows": int(len(df)),
        "n_stations": int(df["station_id"].nunique()),
        "n_regions": int(df["region"].nunique()),
        "months_covered": sorted(df["month"].unique().tolist()),
        "lead_time_curves": lead_curves,
        "temporal_holdout_day1": temporal_res,
        "loso_day1": loso_res,
        "error_structure_day1": err_struct,
        "gefs_ensemble_status": "Raw 21-member GEFS GRIB2 slices saved in data/public/raw/noaa_gefs/, NOT decoded into this Open-Meteo deterministic Previous Runs evaluation.",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "p6_v1_preserved": "experiments/public_multimodal/p6_n3_weather/",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Model card
    rows_md = "\n".join(
        f"| `{v}` | {loso_res[v]['raw']['rmse']} | {loso_res[v]['bias_corrected']['rmse']} | {loso_res[v]['gp_residual']['rmse']} | {loso_res[v]['lgb_residual']['rmse']} | {loso_res[v]['gp_residual']['cov90']} | {loso_res[v]['gp_residual']['spread_skill_ratio']} | {err_struct[v]['temporal_lag1_autocorr_mean']} | {err_struct[v]['spatial_offdiag_corr_mean']} |"
        for v, *_ in VARS
    )
    card = f"""# Model Card — P6 v2 / N3 Fixed-Lead Multi-Station Weather Pilot (`P6_n3_weather_v2`)

- **Forecasts**: Open-Meteo **Previous Runs API** (`CC BY 4.0` — attribution required; NOT wholly public domain), true fixed lead times `day1` (~24h), `day2` (~48h), `day3` (~72h).
- **Observations**: NOAA ISD Global Hourly CSVs from AWS S3 (`US Government Public Domain`), `{metrics['n_stations']}` US wildfire-prone stations across `{metrics['n_regions']}` regions, `{metrics['total_rows']:,}` matched hourly pairs.
- **Months covered**: `{metrics['months_covered']}`.

### Leave-One-Station-Out (LOSO, `day1 ~24h` lead)
| Var | Raw RMSE | BC RMSE | GP RMSE | LGB RMSE | GP Cov90 | GP Spread/Skill | Lag-1 Corr | Spatial Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows_md}

- **Honest distinction**: This uses **deterministic** fixed-lead forecasts from Open-Meteo Previous Runs API, NOT a 21-member GEFS ensemble.
"""
    (out_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"DONE P6 v2 -> {out_dir / 'metrics.json'} ({metrics['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
