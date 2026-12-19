"""S7: Replan trigger detection (wind shift >30deg, speed >30%, new ignition, unit loss, obs residual)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .contract import CellState


def circular_angle_diff_deg(a: float, b: float) -> float:
    """Smallest angular difference in [0, 180] degrees."""
    diff = abs((float(a) - float(b)) % 360.0)
    return min(diff, 360.0 - diff)


@dataclass(frozen=True)
class PlanSnapshot:
    step_idx: int
    wind_speed_mps: float
    wind_dir_deg: float
    burning_mask: np.ndarray
    units_lost: int
    scar_mask: np.ndarray | None = None  # BURNING | BURNED at snapshot time


@dataclass(frozen=True)
class ReplanThresholds:
    wind_shift_deg: float = 30.0
    wind_speed_change_frac: float = 0.30
    obs_residual_threshold: float = 0.15
    cooldown_steps: int = 2


def _has_new_disconnected_ignition(current_state: np.ndarray, prior_scar: np.ndarray) -> bool:
    """True iff some currently BURNING connected component has zero overlap with prior_scar.

    Using 8-connected components of (BURNING | BURNED) distinguishes genuine new spot/ignition
    events from normal continuous growth of an existing fire front.
    """
    h, w = current_state.shape
    cur_scar = (current_state == CellState.BURNING) | (current_state == CellState.BURNED)
    cur_burn = current_state == CellState.BURNING
    visited = np.zeros((h, w), dtype=bool)

    for r, c in np.argwhere(cur_burn):
        sr, sc = int(r), int(c)
        if visited[sr, sc]:
            continue
        q: deque[tuple[int, int]] = deque([(sr, sc)])
        visited[sr, sc] = True
        touches_prior = False
        while q:
            cr, cc = q.popleft()
            if prior_scar[cr, cc]:
                touches_prior = True
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and cur_scar[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
        if not touches_prior:
            return True
    return False


def evaluate_replan_triggers(
    *,
    step_idx: int,
    snapshot: PlanSnapshot | None,
    wind_speed_mps: float,
    wind_dir_deg: float,
    current_state: np.ndarray,
    units_lost: int,
    obs_residual: float = 0.0,
    thresholds: ReplanThresholds | None = None,
) -> tuple[bool, list[str]]:
    """Return (should_replan, list_of_trigger_reasons)."""
    th = thresholds or ReplanThresholds()
    if snapshot is None:
        return True, ["initial_plan"]

    reasons: list[str] = []
    # Safety-critical triggers bypass cooldown hysteresis
    critical = False

    if units_lost > snapshot.units_lost:
        reasons.append("unit_loss")
        critical = True

    prior_scar = snapshot.scar_mask if snapshot.scar_mask is not None else snapshot.burning_mask
    if _has_new_disconnected_ignition(current_state, prior_scar):
        reasons.append("new_ignition")
        critical = True

    if not math.isfinite(wind_dir_deg) or not math.isfinite(wind_speed_mps) or not math.isfinite(obs_residual):
        # Non-finite sensor/weather inputs fail safe by forcing an immediate replan
        return True, ["non_finite_input"]

    if circular_angle_diff_deg(wind_dir_deg, snapshot.wind_dir_deg) > th.wind_shift_deg:
        reasons.append("wind_shift_gt_30deg")

    ref_ws = max(abs(snapshot.wind_speed_mps), 0.5)
    if abs(wind_speed_mps - snapshot.wind_speed_mps) / ref_ws > th.wind_speed_change_frac:
        reasons.append("wind_speed_change_gt_30pct")

    if obs_residual > th.obs_residual_threshold:
        reasons.append("observation_residual")

    if not reasons:
        return False, []
    if not critical and (step_idx - snapshot.step_idx) < th.cooldown_steps:
        return False, []
    return True, reasons
