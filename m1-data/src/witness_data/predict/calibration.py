"""In-fold calibration (isotonic/Platt), split-conformal risk control, model cards, and ArrivalFields risk maps (S10)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .. import VALID_TAGS
from ..contract import assert_valid, save_npz_deterministic, validate_arrival_fields
from ..events.scoring import compute_calibration
from ..hashing import write_json_canonical


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def fit_calibrator(raw_probs: np.ndarray, y_true: np.ndarray, method: str = "isotonic", seed: int = 0):
    """Fit a probability calibrator strictly on the supplied calibration/training split."""
    rp_raw = np.asarray(raw_probs, dtype=np.float64)
    if not np.all(np.isfinite(rp_raw)):
        raise ValueError("fit_calibrator requires finite raw_probs (no NaN/Inf)")
    rp = np.clip(rp_raw, 0.0, 1.0)
    yt = np.asarray(y_true, dtype=np.int32)
    if rp.size != yt.size or rp.size == 0:
        raise ValueError(f"fit_calibrator expects non-empty matching arrays, got rp={rp.size}, yt={yt.size}")
    method_key = method.strip().lower()
    if method_key not in ("isotonic", "platt"):
        raise ValueError(f"Unsupported calibration method '{method}'; choose 'isotonic' or 'platt'")
    if np.unique(yt).size < 2:
        const_val = float(np.mean(yt))
        return lambda p: np.full(np.asarray(p).shape, const_val, dtype=np.float64)
    if method_key == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(rp, yt)
        return lambda p: np.clip(iso.predict(np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)), 0.0, 1.0)
    lr = LogisticRegression(max_iter=500, random_state=int(seed))
    lr.fit(_logit(rp).reshape(-1, 1), yt)
    return lambda p: np.clip(lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0)


def calibrate_in_fold(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    method: str = "isotonic",
) -> dict[str, Any]:
    """Apply isotonic or Platt scaling strictly inside each CV fold (zero validation leakage)."""
    rp = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
    yt = np.asarray(y_true, dtype=np.int32)
    n = yt.size
    if rp.size != n:
        raise ValueError(f"raw_probs length {rp.size} != y_true length {n}")
    method_key = method.strip().lower()
    if method_key not in ("isotonic", "platt"):
        raise ValueError(f"Unsupported calibration method '{method}'; choose 'isotonic' or 'platt'")

    cal = np.full(n, np.nan, dtype=np.float64)
    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        tr = np.asarray(tr_idx, dtype=np.int64)
        va = np.asarray(va_idx, dtype=np.int64)
        if np.intersect1d(tr, va).size > 0:
            raise ValueError(f"Calibration fold {f_idx} overlaps train and val")
        y_tr = yt[tr]
        p_tr = rp[tr]
        p_va = rp[va]
        fin_tr = np.isfinite(p_tr)
        fin_va = np.isfinite(p_va)
        if not np.any(fin_va):
            continue
        if not np.any(fin_tr) or np.unique(y_tr[fin_tr]).size < 2:
            fill_v = float(np.mean(y_tr[fin_tr])) if np.any(fin_tr) else float(np.mean(y_tr))
            cal[va[fin_va]] = fill_v
        elif method_key == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p_tr[fin_tr], y_tr[fin_tr])
            cal[va[fin_va]] = iso.predict(p_va[fin_va])
        else:
            lr = LogisticRegression(max_iter=500, random_state=f_idx)
            lr.fit(_logit(p_tr[fin_tr]).reshape(-1, 1), y_tr[fin_tr])
            cal[va[fin_va]] = lr.predict_proba(_logit(p_va[fin_va]).reshape(-1, 1))[:, 1]

    covered = np.isfinite(cal) & np.isfinite(rp)
    cal_final = np.where(np.isfinite(cal), np.clip(cal, 0.0, 1.0), np.nan)
    brier_before = float(brier_score_loss(yt[covered], rp[covered])) if np.any(covered) else float("nan")
    brier_after = float(brier_score_loss(yt[covered], cal_final[covered])) if np.any(covered) else float("nan")
    ece_before, _ = compute_calibration(yt[covered], rp[covered]) if np.any(covered) else (float("nan"), [])
    ece_after, bins_after = compute_calibration(yt[covered], cal_final[covered]) if np.any(covered) else (float("nan"), [])

    return {
        "method": method_key,
        "in_fold": True,
        "cal_prob": np.ascontiguousarray(cal_final, dtype=np.float32),
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "calibration_bins_after": bins_after,
    }


def split_conformal_risk_control(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    cal_event_ids: np.ndarray,
    test_probs: np.ndarray,
    test_y: np.ndarray,
    test_event_ids: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Event-disjoint split-conformal thresholding reporting BOTH miss rate and flagged area.

    Scores positive calibration examples with nonconformity s_i = 1 - p_i and selects the
    finite-sample empirical quantile at level ceil((n_pos + 1) * (1 - alpha)) / n_pos.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    cal_ids = np.asarray(cal_event_ids)
    test_ids = np.asarray(test_event_ids)
    cal_set = {str(x) for x in cal_ids.tolist()}
    test_set = {str(x) for x in test_ids.tolist()}
    overlap = cal_set & test_set
    if overlap:
        raise ValueError(
            f"Split-conformal calibration requires event-disjoint sets; overlap={sorted(overlap)[:5]}"
        )

    cp_raw = np.asarray(cal_probs, dtype=np.float64)
    tp_raw = np.asarray(test_probs, dtype=np.float64)
    if np.any(~np.isfinite(cp_raw)) or np.any(~np.isfinite(tp_raw)):
        raise ValueError("split_conformal_risk_control requires finite cal_probs and test_probs (no NaN/Inf)")
    cp = np.clip(cp_raw, 0.0, 1.0)
    cy = np.asarray(cal_y, dtype=np.int32)
    tp = np.clip(tp_raw, 0.0, 1.0)
    ty = np.asarray(test_y, dtype=np.int32)
    if not (cp.size == cy.size == cal_ids.size):
        raise ValueError(f"Calibration array lengths must match: probs={cp.size}, y={cy.size}, event_ids={cal_ids.size}")
    if not (tp.size == ty.size == test_ids.size):
        raise ValueError(f"Test array lengths must match: probs={tp.size}, y={ty.size}, event_ids={test_ids.size}")
    if tp.size == 0:
        raise ValueError("split_conformal_risk_control requires non-empty test split")

    pos_scores = 1.0 - cp[cy == 1]
    n_pos = int(pos_scores.size)
    if n_pos == 0:
        raise ValueError("Calibration split has zero positive examples")

    raw_rank = int(math.ceil((n_pos + 1) * (1.0 - float(alpha))))
    sorted_s = np.sort(pos_scores)
    if raw_rank > n_pos:
        # Standard finite-sample conservative conformal rule: q_hat = +inf (flag all cells, threshold=0.0)
        q_hat = 1.0
        threshold = 0.0
    else:
        q_idx = max(0, raw_rank - 1)
        q_hat = float(sorted_s[q_idx])
        threshold = float(np.clip(1.0 - q_hat, 0.0, 1.0))

    flagged = tp >= threshold
    flagged_area_fraction = float(np.mean(flagged)) if flagged.size > 0 else 0.0
    test_pos = ty == 1
    if np.any(test_pos):
        miss_rate = float(np.mean(~flagged[test_pos]))
    else:
        miss_rate = float("nan")

    return {
        "alpha": float(alpha),
        "n_cal_pos": n_pos,
        "q_hat": round(q_hat, 6),
        "threshold": round(threshold, 6),
        "miss_rate": round(miss_rate, 6) if np.isfinite(miss_rate) else None,
        "flagged_area_fraction": round(flagged_area_fraction, 6),
        "event_disjoint": True,
        "note": (
            "Empirical finite-sample split-conformal coverage under exchangeability; "
            "distribution shift across wildfire events can increase realized miss rate. "
            "Always interpret miss_rate jointly with flagged_area_fraction."
        ),
    }


def generate_model_card(
    out_path: str | Path,
    model_name: str,
    metrics: dict[str, Any],
    conformal: dict[str, Any] | None,
    tag: str,
    calibration_method: str,
    feature_names: list[str],
    extra_notes: str = "",
) -> Path:
    """Generate a deterministic markdown model card without overclaiming words."""
    if tag not in VALID_TAGS:
        raise ValueError(f"Invalid tag '{tag}'")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Model Card: {model_name}",
        "",
        f"- **Provenance tag:** `{tag}`",
        f"- **Calibration method:** `{calibration_method}` (fit in-fold)",
        f"- **Feature count:** {len(feature_names)} (no raw coordinates; no future weather inputs)",
        "- **Offline runtime:** Yes (zero network, CDN, tile, or LLM calls)",
        "",
        "## Intended Use & Scope",
        "",
        "Produces relative wildfire susceptibility / burn-risk scores aligned to the configured",
        "Landscape grid (`ArrivalFields.npz`-compatible `burn_prob`). Intended for evidence-scoped",
        "decision-support evaluation and ablation studies alongside `m2-physics` and `m3-decision`.",
        "Not intended for autonomous operational dispatch without domain review and real-event validation.",
        "",
        "## Measured Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for k, v in sorted(metrics.items()):
        lines.append(f"| `{k}` | `{v}` |")

    if conformal is not None:
        lines.extend(
            [
                "",
                "## Split-Conformal Risk Control (Event-Disjoint)",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Target `alpha` | `{conformal.get('alpha')}` |",
                f"| Probability threshold | `{conformal.get('threshold')}` |",
                f"| Empirical miss rate | `{conformal.get('miss_rate')}` |",
                f"| Flagged area fraction | `{conformal.get('flagged_area_fraction')}` |",
                "",
                "Miss rate is reported strictly alongside flagged area fraction. Under distribution shift",
                "between calibration and deployment events, empirical miss rates may exceed `alpha`.",
            ]
        )

    lines.extend(
        [
            "",
            "## Features Used",
            "",
            ", ".join(f"`{n}`" for n in feature_names),
            "",
            "## Limitations & Assumptions",
            "",
            "- `[ASSUMPTION]` Scores trained on synthetic fixtures carry `tag=simulated` and must never be presented as observed wildfire outcomes.",
            "- Probabilities depend on sensor footprint, weather inputs, and local fuel taxonomy (`QUESTIONS.md` Q3).",
            "- Arrival quantiles (`p20_min`, `p50_min`, `p80_min`) are set to `inf` when emitted by M1 static risk models (`QUESTIONS.md` Q5).",
            "- Finite-sample conformal calibration assumes exchangeability and offers no absolute bound under regime shift.",
        ]
    )
    if extra_notes:
        lines.extend(["", "## Notes", "", extra_notes])
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out


def emit_risk_arrival_fields(
    out_dir: str | Path,
    burn_prob: np.ndarray,
    model_name: str,
    calibration_method: str,
    tag: str = "derived",
    filename: str = "RiskArrivalFields.npz",
) -> dict[str, Path]:
    """Emit Landscape-aligned ArrivalFields-compatible .npz carrying calibrated burn_prob."""
    if tag not in VALID_TAGS:
        raise ValueError(f"Invalid tag '{tag}'")
    bp = np.ascontiguousarray(np.clip(np.asarray(burn_prob, dtype=np.float32), 0.0, 1.0))
    if bp.ndim != 2:
        raise ValueError(f"burn_prob must be 2D, got {bp.ndim}D")
    inf_arr = np.full(bp.shape, np.inf, dtype=np.float32)
    arrays = {
        "p20_min": np.ascontiguousarray(inf_arr.copy(), dtype=np.float32),
        "p50_min": np.ascontiguousarray(inf_arr.copy(), dtype=np.float32),
        "p80_min": np.ascontiguousarray(inf_arr.copy(), dtype=np.float32),
        "burn_prob": bp,
    }
    assert_valid(validate_arrival_fields(arrays, expected_shape=bp.shape), filename)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = save_npz_deterministic(out / filename, arrays)
    meta_path = write_json_canonical(
        out / "risk_meta.json",
        {
            "artifact": filename,
            "model_name": model_name,
            "calibration_method": calibration_method,
            "calibrated": calibration_method in ("isotonic", "platt"),
            "tag": tag,
            "shape": [int(bp.shape[0]), int(bp.shape[1])],
            "arrival_quantiles_note": "Set to inf by M1 static risk model; m2-physics produces arrival quantiles (QUESTIONS.md Q5).",
        },
    )
    return {"npz_path": npz_path, "meta_path": meta_path}
