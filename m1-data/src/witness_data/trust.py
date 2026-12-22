"""Per-cell trust map based on cross-estimate disagreement (S6).

Formula documented in docs/TRUST_FORMULA.md ([ASSUMPTION] exponential decay on MAD-to-median).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_trust_map(
    estimates: Sequence[np.ndarray],
    scale: float | None = None,
    missing_or_imputed_penalty: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-cell trust in [0, 1] (float32, C-contiguous) across independent estimates."""
    if not estimates:
        raise ValueError("Need at least one estimate array to compute trust map")

    ref_shape = np.asarray(estimates[0]).shape
    if len(ref_shape) != 2:
        raise ValueError(f"Expected 2D estimate arrays, got shape {ref_shape}")

    stack_list = []
    for i, est in enumerate(estimates):
        arr = np.asarray(est, dtype=np.float64)
        if arr.shape != ref_shape:
            raise ValueError(f"Estimate {i} shape {arr.shape} != expected {ref_shape}")
        stack_list.append(arr)
    stack = np.stack(stack_list, axis=0)  # (K, rows, cols)

    finite = np.isfinite(stack)
    count = np.sum(finite, axis=0)

    safe_stack = np.where(finite, stack, np.nan)
    with np.errstate(all="ignore"):
        median = np.nanmedian(safe_stack, axis=0)
        abs_dev = np.where(finite, np.abs(stack - median[None, :, :]), np.nan)
        disagreement = np.nanmean(abs_dev, axis=0)
    disagreement = np.where(count > 0, np.nan_to_num(disagreement, nan=0.0), np.inf)

    if scale is None:
        if stack.shape[0] >= 2:
            fin_dev = abs_dev[finite]
            if fin_dev.size > 0:
                q75, q25 = np.percentile(fin_dev, [75, 25])
                iqr = float(q75 - q25)
                std = float(np.std(fin_dev))
                char_scale = max(iqr, std, 1e-6)
            else:
                char_scale = 1.0
        else:
            all_finite = stack[finite]
            if all_finite.size > 0:
                q75, q25 = np.percentile(all_finite, [75, 25])
                char_scale = max(float(q75 - q25) * 0.5, float(np.std(all_finite)) * 0.5, 1e-6)
            else:
                char_scale = 1.0
    else:
        sc_f = float(scale)
        if not np.isfinite(sc_f) or sc_f <= 0.0:
            raise ValueError(f"scale must be finite and positive, got {scale}")
        char_scale = max(sc_f, 1e-6)

    # Single-source cells lack cross-source disagreement checks; cap trust at 0.85 [ASSUMPTION]
    single_source_cap = 0.85
    trust = np.where(count > 0, np.exp(-disagreement / char_scale), 0.0)
    trust = np.where(count == 1, np.minimum(trust, single_source_cap), trust)

    if missing_or_imputed_penalty is not None:
        pen = np.asarray(missing_or_imputed_penalty, dtype=np.float64)
        if pen.shape != ref_shape:
            raise ValueError(f"Penalty shape {pen.shape} != expected {ref_shape}")
        pen = np.clip(np.nan_to_num(pen, nan=1.0), 0.0, 1.0)
        trust = trust * (1.0 - pen)

    trust = np.clip(trust, 0.0, 1.0)
    return np.ascontiguousarray(trust, dtype=np.float32)
