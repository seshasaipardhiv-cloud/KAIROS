"""S6: Defensive-mixture Feynman-Kac SMC correction & exact-posterior toy test.

Follows WITNESS rule:
- Weights come strictly from the physics observation likelihood on OBSERVED cells ONLY.
- Unobserved / cloud-masked cells (obs_mask == 0) NEVER contribute likelihood penalty.
- When generator log_q is unavailable, uses a defensive mixture with the physics prior.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


def _effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    s = float(np.sum(w))
    if s <= 0:
        return 0.0
    wn = w / s
    return float(1.0 / max(1e-12, float(np.sum(wn * wn))))


def verify_smc_exact_posterior_toy(n_particles: int = 4000, seed: int = 123) -> dict[str, float]:
    """Validate importance weighting unbiasedness on a 1D conjugate Gaussian toy problem.

    Prior: x ~ N(0, 1^2)
    Likelihood: y | x ~ N(x, 0.5^2), observed y = 1.2
    Exact posterior: N(mu_post, var_post) where
      var_post = 1 / (1 + 1/0.25) = 0.2, mu_post = 0.2 * (1.2 / 0.25) = 0.96
    Defensive proposal: 0.7 * N(0.8, 0.6^2) + 0.3 * N(0, 1^2) with exact mixture log_q.
    """
    rng = np.random.default_rng(seed)
    y = 1.2
    obs_var = 0.25
    exact_var = 1.0 / (1.0 + 1.0 / obs_var)
    exact_mu = exact_var * (y / obs_var)

    # Sample from defensive mixture proposal q(x)
    from_comp = rng.random(n_particles) < 0.7
    x = np.where(from_comp, rng.normal(0.8, 0.6, n_particles), rng.normal(0.0, 1.0, n_particles))

    def log_norm(z: np.ndarray, mu: float, var: float) -> np.ndarray:
        return -0.5 * (math.log(2.0 * math.pi * var) + (z - mu) ** 2 / var)

    log_prior = log_norm(x, 0.0, 1.0)
    log_lik = log_norm(y, x, obs_var)
    log_q = np.log(0.7 * np.exp(log_norm(x, 0.8, 0.36)) + 0.3 * np.exp(log_norm(x, 0.0, 1.0)) + 1e-300)
    log_w = log_prior + log_lik - log_q
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w /= float(np.sum(w))

    est_mu = float(np.sum(w * x))
    est_var = float(np.sum(w * (x - est_mu) ** 2))
    ess = _effective_sample_size(w)
    return {
        "exact_mu": round(exact_mu, 5),
        "est_mu": round(est_mu, 5),
        "mu_abs_err": round(abs(est_mu - exact_mu), 5),
        "exact_var": round(exact_var, 5),
        "est_var": round(est_var, 5),
        "var_abs_err": round(abs(est_var - exact_var), 5),
        "ess": round(ess, 1),
        "ess_ratio": round(ess / n_particles, 4),
    }


def _obs_log_likelihood(particles: np.ndarray, obs_vals: np.ndarray, obs_mask: np.ndarray, sigma: float = 0.22) -> np.ndarray:
    """Physics Gaussian log-likelihood evaluated STRICTLY on observed cells (obs_mask == 1)."""
    m = (obs_mask > 0.5).astype(np.float64)[None, :, :]
    diff = (particles.astype(np.float64) - obs_vals[None, :, :]) * m
    return -0.5 * np.sum((diff / sigma) ** 2, axis=(1, 2))


def run_plain_pf(
    prior_particles: np.ndarray,
    obs_vals: np.ndarray,
    obs_mask: np.ndarray,
    true_mask: np.ndarray,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    log_w = _obs_log_likelihood(prior_particles, obs_vals, obs_mask)
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w /= float(np.sum(w))
    ess = _effective_sample_size(w)
    post_mean = np.tensordot(w, prior_particles, axes=(0, 0)).astype(np.float32)
    pred_bin = (post_mean >= 0.5).astype(np.float32)
    inter = float(np.sum(pred_bin * true_mask))
    union = float(np.sum(np.maximum(pred_bin, true_mask)))
    iou = inter / max(1.0, union)
    mae = float(np.mean(np.abs(post_mean - true_mask)))
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "method": "plain_pf",
        "n_particles": int(prior_particles.shape[0]),
        "ess": round(ess, 2),
        "ess_per_s": round(ess / dt, 1),
        "iou": round(iou, 4),
        "mae": round(mae, 4),
        "post_mean": post_mean,
        "weights": w,
        "time_s": round(dt, 4),
    }


def run_defensive_smc(
    prior_particles: np.ndarray,
    gen_particles: np.ndarray,
    obs_vals: np.ndarray,
    obs_mask: np.ndarray,
    true_mask: np.ndarray,
    gen_frac: float = 0.5,
    seed: int = 42,
    log_q_gen: np.ndarray | None = None,
    log_p_prior: np.ndarray | None = None,
) -> dict[str, Any]:
    """Defensive-mixture SMC combining prior particles and generator proposals.

    When `log_q_gen` and `log_p_prior` are provided (length `n_total` over the concatenated
    mixture), applies exact importance correction `log_w = log_p_prior + log_lik - log_q_mix`.
    When omitted, marks `importance_correction="uncorrected_prior_only_heuristic"`.
    """
    t0 = time.perf_counter()
    n_total = prior_particles.shape[0]
    n_gen = max(1, min(n_total - 1, int(round(n_total * gen_frac))))
    n_pri = n_total - n_gen
    rng = np.random.default_rng(seed)

    mix = np.concatenate([gen_particles[:n_gen], prior_particles[:n_pri]], axis=0)
    log_lik = _obs_log_likelihood(mix, obs_vals, obs_mask)
    alpha_mix = n_gen / float(n_total)
    if log_q_gen is not None and log_p_prior is not None:
        lp = np.asarray(log_p_prior, dtype=np.float64)
        lq = np.asarray(log_q_gen, dtype=np.float64)
        # Defensive mixture log q_mix(x) = log(alpha * q_gen(x) + (1 - alpha) * p_prior(x))
        m_max = np.maximum(math.log(alpha_mix) + lq, math.log(1.0 - alpha_mix) + lp)
        log_q_mix = m_max + np.log(
            np.exp(math.log(alpha_mix) + lq - m_max) + np.exp(math.log(1.0 - alpha_mix) + lp - m_max)
        )
        log_w = lp + log_lik - log_q_mix
        is_mode = "exact_defensive_mixture_log_q"
    else:
        log_w = log_lik
        is_mode = "uncorrected_prior_only_heuristic"
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w /= float(np.sum(w))
    ess = _effective_sample_size(w)

    # Systematic resampling when ESS < 0.5 * N
    resampled = False
    if ess < 0.5 * n_total:
        cdf = np.cumsum(w)
        u0 = float(rng.uniform(0.0, 1.0 / n_total))
        idx = np.searchsorted(cdf, u0 + np.arange(n_total) / n_total)
        idx = np.clip(idx, 0, n_total - 1)
        mix_rs = mix[idx]
        w_rs = np.full(n_total, 1.0 / n_total)
        resampled = True
    else:
        mix_rs = mix
        w_rs = w

    post_mean = np.tensordot(w_rs, mix_rs, axes=(0, 0)).astype(np.float32)
    # Exact 90% empirical interval coverage (no silent +-0.05 padding!)
    lo = np.quantile(mix_rs, 0.05, axis=0)
    hi = np.quantile(mix_rs, 0.95, axis=0)
    cov90 = float(np.mean((true_mask >= lo) & (true_mask <= hi)))
    pred_bin = (post_mean >= 0.5).astype(np.float32)
    inter = float(np.sum(pred_bin * true_mask))
    union = float(np.sum(np.maximum(pred_bin, true_mask)))
    iou = inter / max(1.0, union)
    mae = float(np.mean(np.abs(post_mean - true_mask)))
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "method": "defensive_smc_model7",
        "importance_correction": is_mode,
        "n_particles": int(n_total),
        "ess": round(ess, 2),
        "ess_per_s": round(ess / dt, 1),
        "resampled": resampled,
        "iou": round(iou, 4),
        "mae": round(mae, 4),
        "cov90": round(cov90, 4),
        "post_mean": post_mean,
        "weights": w_rs,
        "time_s": round(dt, 4),
    }
