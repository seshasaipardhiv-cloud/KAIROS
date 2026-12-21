"""Feature 1: Posterior predictive checks (PPC) with event-level block resampling.

Includes:
- Rank histograms with randomized tie-breaking
- Probability Integral Transform (PIT) & KS uniformity test
- Empirical coverage & predictive interval width
- Spread-skill correlation
- Spatial & temporal lag-1 error autocorrelation
- Event-level cluster bootstrap CIs (never treating neighboring cells as i.i.d.)
- ASSUMED RBF Gaussian-process correlated-error generator for N3 diagnostics
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def randomized_pit_and_ranks(
    obs: np.ndarray,
    ensemble: np.ndarray,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute randomized PIT in [0, 1] and integer ranks in [0, M] for an (M, ...) ensemble.

    Ties are broken uniformly at random per standard Gneiting & Ranjan (2013) practice.
    """
    y = np.asarray(obs, dtype=np.float64)
    ens = np.asarray(ensemble, dtype=np.float64)
    if ens.ndim != y.ndim + 1 or ens.shape[1:] != y.shape:
        raise ValueError(f"ensemble shape {ens.shape} incompatible with obs shape {y.shape}")
    m = ens.shape[0]
    if m < 2:
        raise ValueError("ensemble must have at least 2 members")

    rng = np.random.default_rng(seed)
    below = np.sum(ens < y[None, ...], axis=0)
    equal = np.sum(ens == y[None, ...], axis=0)
    u = rng.uniform(0.0, 1.0, size=y.shape)
    pit = (below + u * equal) / float(m)
    # Integer rank in [0, m]: below + randint(0, equal)
    tie_offset = np.floor(u * (equal + 1)).astype(np.int64)
    ranks = np.clip(below + tie_offset, 0, m)
    return pit, ranks


def evaluate_ppc(
    obs_by_event: list[np.ndarray],
    ens_by_event: list[np.ndarray],
    *,
    alpha: float = 0.10,
    n_bins: int = 10,
    n_boot: int = 500,
    seed: int = 17,
) -> dict[str, Any]:
    """Run event-blocked posterior predictive diagnostics across held-out events.

    Each element of obs_by_event has shape (T, ...) or (H, W) or (N,); corresponding
    ens_by_event element has shape (M, *obs.shape).
    """
    if len(obs_by_event) != len(ens_by_event) or len(obs_by_event) == 0:
        raise ValueError("obs_by_event and ens_by_event must be non-empty lists of equal length")

    all_pits: list[np.ndarray] = []
    all_ranks: list[np.ndarray] = []
    ev_cov: list[float] = []
    ev_width: list[float] = []
    ev_spread: list[float] = []
    ev_rmse: list[float] = []
    ev_spatial_ac: list[float] = []
    ev_temporal_ac: list[float] = []
    m_size = int(ens_by_event[0].shape[0])

    lo_q = 0.5 * float(alpha)
    hi_q = 1.0 - 0.5 * float(alpha)

    for i, (y_raw, e_raw) in enumerate(zip(obs_by_event, ens_by_event)):
        y = np.asarray(y_raw, dtype=np.float64)
        e = np.asarray(e_raw, dtype=np.float64)
        fin = np.isfinite(y) & np.all(np.isfinite(e), axis=0)
        if not np.any(fin):
            continue
        pit, ranks = randomized_pit_and_ranks(y, e, seed=seed + i)
        all_pits.append(pit[fin])
        all_ranks.append(ranks[fin])

        q_lo = np.quantile(e, lo_q, axis=0)
        q_hi = np.quantile(e, hi_q, axis=0)
        covered = (y >= q_lo) & (y <= q_hi)
        ev_cov.append(float(np.mean(covered[fin])))
        ev_width.append(float(np.mean((q_hi - q_lo)[fin])))

        e_mean = np.mean(e, axis=0)
        err = y - e_mean
        ev_spread.append(float(np.mean(np.std(e, axis=0, ddof=1)[fin])))
        ev_rmse.append(float(np.sqrt(np.mean(err[fin] ** 2))))

        # Spatial lag-1 autocorrelation along last two axes if >=2D
        if err.ndim >= 2 and err.shape[-1] >= 3:
            a = err[..., :-1]
            b = err[..., 1:]
            mask = np.isfinite(a) & np.isfinite(b)
            if np.sum(mask) >= 4 and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
                ev_spatial_ac.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))
        # Temporal lag-1 autocorrelation along axis 0 if >=3D (T, H, W)
        if err.ndim >= 3 and err.shape[0] >= 3:
            a = err[:-1]
            b = err[1:]
            mask = np.isfinite(a) & np.isfinite(b)
            if np.sum(mask) >= 4 and np.std(a[mask]) > 1e-12 and np.std(b[mask]) > 1e-12:
                ev_temporal_ac.append(float(np.corrcoef(a[mask], b[mask])[0, 1]))

    n_events = len(ev_cov)
    if n_events == 0:
        raise ValueError("No finite observations available for PPC")

    # Event-blocked PIT KS test: sample one random PIT per event per bootstrap draw
    # so neighboring cells inside the same event are NOT treated as independent!
    rng = np.random.default_rng(seed + 999)
    ks_stats = []
    ks_pvals = []
    for _ in range(min(n_boot, 200)):
        sample_pits = np.array([float(p[rng.integers(0, p.size)]) for p in all_pits], dtype=np.float64)
        res = stats.kstest(sample_pits, "uniform")
        ks_stats.append(float(res.statistic))
        ks_pvals.append(float(res.pvalue))

    # Event-level cluster bootstrap CI for empirical coverage and width
    cov_arr = np.asarray(ev_cov, dtype=np.float64)
    wid_arr = np.asarray(ev_width, dtype=np.float64)
    boot_idx = rng.integers(0, n_events, size=(n_boot, n_events))
    cov_boot = cov_arr[boot_idx].mean(axis=1)
    wid_boot = wid_arr[boot_idx].mean(axis=1)

    flat_pits = np.concatenate(all_pits)
    hist_counts, hist_edges = np.histogram(flat_pits, bins=n_bins, range=(0.0, 1.0))
    probs = hist_counts / max(float(np.sum(hist_counts)), 1.0)
    nz = probs > 0
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
    norm_entropy = entropy / float(np.log(n_bins))

    # Spread-skill ratio & event-level correlation
    sp_arr = np.asarray(ev_spread, dtype=np.float64)
    rm_arr = np.asarray(ev_rmse, dtype=np.float64)
    ss_ratio = float(np.mean(sp_arr) / max(float(np.mean(rm_arr)), 1e-12))
    ss_corr = (
        float(stats.spearmanr(sp_arr, rm_arr).statistic)
        if n_events >= 3 and np.std(sp_arr) > 1e-12 and np.std(rm_arr) > 1e-12
        else None
    )

    return {
        "n_events": n_events,
        "ensemble_size": m_size,
        "nominal_coverage": round(1.0 - float(alpha), 4),
        "empirical_coverage": round(float(np.mean(cov_arr)), 4),
        "coverage_ci95": [round(float(np.quantile(cov_boot, 0.025)), 4), round(float(np.quantile(cov_boot, 0.975)), 4)],
        "coverage_error_abs": round(abs(float(np.mean(cov_arr)) - (1.0 - float(alpha))), 4),
        "mean_interval_width": round(float(np.mean(wid_arr)), 4),
        "width_ci95": [round(float(np.quantile(wid_boot, 0.025)), 4), round(float(np.quantile(wid_boot, 0.975)), 4)],
        "event_blocked_ks_stat_median": round(float(np.median(ks_stats)), 4),
        "event_blocked_ks_pval_median": round(float(np.median(ks_pvals)), 4),
        "rank_hist_counts": [int(x) for x in hist_counts.tolist()],
        "rank_hist_edges": [round(float(x), 4) for x in hist_edges.tolist()],
        "rank_hist_norm_entropy": round(norm_entropy, 4),
        "spread_skill_ratio": round(ss_ratio, 4),
        "spread_skill_spearman": round(ss_corr, 4) if ss_corr is not None and np.isfinite(ss_corr) else None,
        "spatial_lag1_autocorr_mean": round(float(np.mean(ev_spatial_ac)), 4) if ev_spatial_ac else None,
        "temporal_lag1_autocorr_mean": round(float(np.mean(ev_temporal_ac)), 4) if ev_temporal_ac else None,
    }


def sample_gp_correlated_errors(
    shape: tuple[int, ...],
    n_samples: int,
    *,
    std: float = 1.0,
    length_scale: float = 3.0,
    seed: int = 0,
) -> np.ndarray:
    """Sample ASSUMED RBF Gaussian-process correlated errors (NOT empirically learned).

    Supports 1D (N,) or 2D (H, W) fields. Explicitly tagged ASSUMED for N3 diagnostics.
    """
    rng = np.random.default_rng(seed)
    if len(shape) == 1:
        n = shape[0]
        x = np.arange(n, dtype=np.float64)[:, None]
        d2 = (x - x.T) ** 2
    elif len(shape) == 2:
        h, w = shape
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        pts = np.stack([yy.ravel(), xx.ravel()], axis=1)
        d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    else:
        raise ValueError(f"Expected 1D or 2D shape, got {shape}")

    cov = (float(std) ** 2) * np.exp(-0.5 * d2 / max(float(length_scale) ** 2, 1e-6))
    cov += 1e-6 * np.eye(cov.shape[0])
    chol = np.linalg.cholesky(cov)
    z = rng.normal(size=(n_samples, cov.shape[0]))
    out = z @ chol.T
    return out.reshape((n_samples,) + shape)
