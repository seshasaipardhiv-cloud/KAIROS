"""S6: Safety gates, CVaR ensemble scoring, Byram intensity gate [VERIFY], and margin-of-safety rule.

IMPORTANT:
These gates are encoded simulator rules for deterministic offline evaluation inside WITNESS.
They are NOT real-world firefighting safety certification.
All Byram thresholds are marked [VERIFY].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import CONFIGS_DIR, load_yaml

SAFETY_DISCLAIMER = (
    "Encoded simulator rules only — NOT real-world firefighting safety certification."
)


@dataclass(frozen=True)
class SafetyConfig:
    cvar_enabled: bool
    cvar_alpha: float
    asset_loss_weight: float
    area_loss_weight: float
    margin_violation_weight: float
    byram_low_kw_m: float   # [VERIFY] ~346 kW/m
    byram_high_kw_m: float  # [VERIFY] ~1730 kW/m
    tactics_by_regime: dict[str, tuple[str, ...]]
    margin_mode: str        # "multiplicative" or "additive"
    margin_fraction: float
    margin_additive_s: float


def load_safety_config(path: str | Path | None = None) -> SafetyConfig:
    yaml_path = Path(path) if path is not None else CONFIGS_DIR / "safety.yaml"
    raw = load_yaml(yaml_path)
    cv = raw["cvar"]
    bg = raw["byram_gate"]
    ms = raw["margin_of_safety"]
    tactics = {k: tuple(v) for k, v in bg["tactics"].items()}
    low_kw = float(bg["low_threshold_kw_m"])
    high_kw = float(bg["high_threshold_kw_m"])
    frac = float(ms["fraction"])
    if not (math.isfinite(low_kw) and math.isfinite(high_kw) and 0.0 <= low_kw <= high_kw):
        raise ValueError(f"Invalid Byram thresholds: low={low_kw}, high={high_kw}")
    if not (math.isfinite(frac) and 0.0 <= frac < 1.0):
        raise ValueError(f"margin_of_safety.fraction must be in [0, 1), got {frac}")
    return SafetyConfig(
        cvar_enabled=bool(cv.get("enabled", True)),
        cvar_alpha=float(cv["alpha"]),
        asset_loss_weight=float(cv["asset_loss_weight"]),
        area_loss_weight=float(cv["area_loss_weight"]),
        margin_violation_weight=float(cv["margin_violation_weight"]),
        byram_low_kw_m=low_kw,
        byram_high_kw_m=high_kw,
        tactics_by_regime=tactics,
        margin_mode=str(ms["mode"]),
        margin_fraction=frac,
        margin_additive_s=float(ms["additive_buffer_s"]),
    )


def compute_cvar(losses: list[float] | np.ndarray, alpha: float) -> float:
    """Upper-tail Conditional Value-at-Risk (expected shortfall) at confidence `alpha` in (0, 1).

    For ascending sorted losses L_(1) <= ... <= L_(n), CVaR_alpha is the exact tail average
    over the worst (1 - alpha) fraction of samples.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = np.asarray(losses, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("losses must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("losses must all be finite (no NaN/inf)")
    s = np.sort(arr)
    n = s.size
    tail_mass = (1.0 - alpha) * n
    k = int(math.floor(tail_mass))
    frac = tail_mass - k
    total = 0.0
    if k > 0:
        total += float(np.sum(s[n - k :]))
    if frac > 0.0 and n - k - 1 >= 0:
        total += frac * float(s[n - k - 1])
    return float(total / max(tail_mass, 1e-12))


def byram_regime(intensity_kw_m: float, safety: SafetyConfig) -> str:
    """Classify fireline intensity into low / moderate / extreme [VERIFY]."""
    val = float(intensity_kw_m)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite fireline intensity: {val}")
    if val < 0.0:
        raise ValueError(f"Negative fireline intensity: {val}")
    if val < safety.byram_low_kw_m:
        return "low"
    if val < safety.byram_high_kw_m:
        return "moderate"
    return "extreme"


def allowed_tactics_for_intensity(
    intensity_kw_m: float,
    safety: SafetyConfig,
    *,
    buffer_fraction: float = 0.0,
) -> tuple[str, ...]:
    """Return allowed tactics under Byram gate [VERIFY] with optional conservative buffer."""
    effective_i = float(intensity_kw_m) * (1.0 + max(0.0, buffer_fraction))
    regime = byram_regime(effective_i, safety)
    return safety.tactics_by_regime[regime]


def is_tactic_allowed(
    tactic: str,
    intensity_kw_m: float,
    safety: SafetyConfig,
    *,
    buffer_fraction: float = 0.0,
) -> bool:
    return tactic in allowed_tactics_for_intensity(intensity_kw_m, safety, buffer_fraction=buffer_fraction)


def check_margin_of_safety(
    t_total_s: float,
    p20_s: float,
    safety: SafetyConfig,
    *,
    override_fraction: float | None = None,
) -> tuple[bool, float]:
    """Evaluate margin-of-safety rule against p20 arrival time.

    Returns (passes, slack_s). Only positive infinity passes automatically;
    NaN and -inf fail closed returning (False, -inf).
    """
    if math.isnan(p20_s) or (math.isinf(p20_s) and p20_s < 0.0):
        return False, -math.inf
    if math.isnan(t_total_s) or (math.isinf(t_total_s) and t_total_s > 0.0):
        return False, -math.inf
    if math.isinf(p20_s) and p20_s > 0.0:
        return True, math.inf
    if safety.margin_mode == "additive":
        limit = p20_s - safety.margin_additive_s
    elif safety.margin_mode == "multiplicative":
        frac = safety.margin_fraction if override_fraction is None else float(override_fraction)
        if not (0.0 <= frac < 1.0):
            raise ValueError(f"margin fraction must be in [0, 1), got {frac}")
        limit = p20_s * (1.0 - frac)
    else:
        raise ValueError(f"Unknown margin_mode {safety.margin_mode!r}")
    slack = limit - float(t_total_s)
    return slack > 0.0, slack


def score_candidate_line_cvar(
    *,
    candidate_cells: list[tuple[int, int]],
    total_time_s: float,
    ensemble_arrivals: list[np.ndarray],
    assets: list[dict[str, Any]],
    dt_s: float,
    safety: SafetyConfig,
    use_cvar: bool | None = None,
) -> dict[str, Any]:
    """Score a candidate containment line across ensemble arrival members using CVaR (or mean)."""
    if not ensemble_arrivals:
        raise ValueError("ensemble_arrivals must be non-empty")
    cvar_on = safety.cvar_enabled if use_cvar is None else bool(use_cvar)
    member_losses: list[float] = []
    breached_count = 0

    for arr in ensemble_arrivals:
        # Check whether fire arrives at any candidate line cell before line completion;
        # an empty candidate line provides no containment and breaches whenever any cell burns.
        line_breached = False
        max_violation_s = 0.0
        if not candidate_cells:
            if np.any(np.isfinite(arr)):
                line_breached = True
                max_violation_s = max(0.0, float(total_time_s))
        else:
            for r, c in candidate_cells:
                t_arr = float(arr[r, c])
                if math.isfinite(t_arr) and t_arr <= total_time_s:
                    line_breached = True
                    max_violation_s = max(max_violation_s, total_time_s - t_arr)
        if line_breached:
            breached_count += 1

        asset_loss = 0.0
        if line_breached:
            for a in assets:
                ar, ac = int(a["cell"][0]), int(a["cell"][1])
                if math.isfinite(float(arr[ar, ac])):
                    asset_loss += float(a["value"])

        # Estimated area exposed when breached (cells reached within horizon)
        area_loss = float(np.sum(np.isfinite(arr))) if line_breached else float(len(candidate_cells))
        viol_term = max_violation_s / max(dt_s, 1e-6)
        loss = (
            safety.asset_loss_weight * asset_loss
            + safety.area_loss_weight * area_loss
            + safety.margin_violation_weight * viol_term
        )
        member_losses.append(loss)

    mean_loss = float(np.mean(member_losses))
    cvar_loss = compute_cvar(member_losses, safety.cvar_alpha)
    return {
        "score": cvar_loss if cvar_on else mean_loss,
        "mean_loss": mean_loss,
        "cvar_loss": cvar_loss,
        "cvar_alpha": safety.cvar_alpha,
        "cvar_enabled": cvar_on,
        "breach_prob": float(breached_count / len(ensemble_arrivals)),
        "member_losses": member_losses,
        "disclaimer": SAFETY_DISCLAIMER,
    }
