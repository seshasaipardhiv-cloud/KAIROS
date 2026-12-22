"""Leakage-free cross-validation splitters: spatial blocks, whole-event, forward chaining (S9)."""

from __future__ import annotations

import numpy as np


def spatial_block_splits(
    shape: tuple[int, int],
    block_rows: int,
    block_cols: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-spatial-block-out CV folds (block dimensions supplied from config)."""
    rows, cols = int(shape[0]), int(shape[1])
    br = int(block_rows)
    bc = int(block_cols)
    if br <= 0 or bc <= 0:
        raise ValueError(f"block_rows/block_cols must be positive, got ({block_rows}, {block_cols})")
    rr, cc = np.indices((rows, cols))
    n_bc = int(np.ceil(cols / bc))
    block_id = ((rr // br) * n_bc + (cc // bc)).ravel()
    unique_blocks = sorted(int(b) for b in np.unique(block_id))
    if len(unique_blocks) < 2:
        raise ValueError(
            f"Spatial grid {shape} with block ({br}, {bc}) yields < 2 blocks; reduce block size."
        )
    all_idx = np.arange(rows * cols, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for b in unique_blocks:
        va_mask = block_id == b
        folds.append((all_idx[~va_mask], all_idx[va_mask]))
    return folds


def whole_event_splits(event_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-event-out CV folds ensuring zero event overlap between train and val."""
    eids = np.asarray(event_ids)
    unique_events = sorted(set(eids.tolist()))
    if len(unique_events) < 2:
        raise ValueError("whole_event_splits requires at least 2 distinct events")
    all_idx = np.arange(eids.size, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for eid in unique_events:
        va_mask = eids == eid
        folds.append((all_idx[~va_mask], all_idx[va_mask]))
    return folds


def forward_chaining_splits(
    timestamps: np.ndarray,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window chronological folds (train strictly earlier than val)."""
    if isinstance(n_splits, bool) or int(n_splits) < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits!r}")
    ts = np.asarray(timestamps, dtype=np.float64)
    if not np.all(np.isfinite(ts)):
        raise ValueError("forward_chaining_splits requires finite timestamps (no NaN/Inf)")
    unique_t = np.sort(np.unique(ts))
    if unique_t.size < 2:
        raise ValueError("forward_chaining_splits requires at least 2 unique timestamps")
    max_splits = min(int(n_splits), int(unique_t.size) - 1)
    step = max(1, int(unique_t.size) // (max_splits + 1))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(ts.size, dtype=np.int64)
    for k in range(1, max_splits + 1):
        cut_idx = min(k * step, unique_t.size - 1)
        end_idx = min((k + 1) * step, unique_t.size)
        t_cut = unique_t[cut_idx]
        t_end = unique_t[end_idx - 1]
        tr_mask = ts < t_cut
        if k == max_splits:
            va_mask = ts >= t_cut
        elif end_idx < unique_t.size and unique_t[end_idx] > t_cut:
            va_mask = (ts >= t_cut) & (ts < unique_t[end_idx])
        else:
            va_mask = (ts >= t_cut) & (ts <= t_end)
        if np.any(tr_mask) and np.any(va_mask):
            folds.append((all_idx[tr_mask], all_idx[va_mask]))
    return folds
