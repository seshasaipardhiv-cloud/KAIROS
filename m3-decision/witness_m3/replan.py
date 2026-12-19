"""S7: Replan trigger detection (wind shift >30deg, speed >30%, new ignition, unit loss, obs residual)."""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True)
class ReplanThresholds:
    wind_shift_deg: float = 30.0
    wind_speed_change_frac: float = 0.30
    obs_residual_threshold: float = 0.15
    cooldown_steps: int = 2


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

    # New ignition: burning cell not present in snapshot and not 8-adjacent to prior burning mask
    cur_burn = current_state == CellState.BURNING
    if np.any(cur_burn):
        prev = snapshot.burning_mask
        h, w = prev.shape
        dilated = prev.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                r0 = max(0, dr)
                r1 = h + min(0, dr)
                c0 = max(0, dc)
                c1 = w + min(0, dc)
                dilated[r0:r1, c0:c1] |= prev[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
        if np.any(cur_burn & ~dilated):
            reasons.append("new_ignition")
            critical = True

    if circular_angle_diff_deg(wind_dir_deg, snapshot.wind_dir_deg) > th.wind_shift_deg:
        reasons.append("wind_shift_gt_30deg")

    ref_ws = max(abs(snapshot.wind_speed_mps), 1e-6)
    if abs(wind_speed_mps - snapshot.wind_speed_mps) / ref_ws > th.wind_speed_change_frac:
        reasons.append("wind_speed_change_gt_30pct")

    if obs_residual > th.obs_residual_threshold:
        reasons.append("observation_residual")

    if not reasons:
        return False, []
    if not critical and (step_idx - snapshot.step_idx) < th.cooldown_steps:
        return False, []
    return True, reasons
