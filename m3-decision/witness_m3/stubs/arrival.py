"""S1(b): StubArrivalFields generator producing p20/p50/p80/burn_prob from radial spread ensemble.

Strictly deterministic and tagged `simulated`. Never presented as `observed`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..config import clone_config, validate_scenario
from ..contract import ArrivalFields, CellState
from ..provenance import config_hash, make_provenance
from .engine import StubEngine


def _wrap_deg(deg: float) -> float:
    val = float(deg) % 360.0
    if val >= 360.0 or val == 0.0:
        return 0.0
    return val


class StubArrivalFields:
    """Generate radial-spread ensemble ArrivalFields obeying provisional contract."""

    def __init__(
        self,
        *,
        ensemble_size: int = 16,
        wind_speed_sigma_frac: float = 0.20,
        wind_dir_sigma_deg: float = 18.0,
        spread_scale_sigma: float = 0.15,
    ) -> None:
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be >= 1")
        if wind_speed_sigma_frac < 0.0 or wind_dir_sigma_deg < 0.0 or spread_scale_sigma < 0.0:
            raise ValueError("noise sigma parameters must be non-negative")
        self.ensemble_size = int(ensemble_size)
        self.wind_speed_sigma_frac = float(wind_speed_sigma_frac)
        self.wind_dir_sigma_deg = float(wind_dir_sigma_deg)
        self.spread_scale_sigma = float(spread_scale_sigma)

    def generate(
        self,
        config: dict[str, Any],
        seed: int,
        *,
        current_state: np.ndarray | None = None,
        current_time_s: float = 0.0,
        current_step_idx: int | None = None,
        base_wind_speed_mps: float | None = None,
        base_wind_dir_deg: float | None = None,
        wind_bias_deg: float = 0.0,
    ) -> ArrivalFields:
        """Run a deterministic perturbed ensemble of StubEngine to build ArrivalFields."""
        validate_scenario(config)
        rng = np.random.default_rng(int(seed))
        h = int(config["grid"]["rows"])
        w = int(config["grid"]["cols"])
        dt_s = float(config["time"]["dt_s"])
        horizon = int(config["time"]["horizon_steps"])
        step_offset = (
            int(current_step_idx)
            if current_step_idx is not None
            else max(0, int(round(float(current_time_s) / max(dt_s, 1e-6))))
        )
        if current_state is not None and current_state.shape != (h, w):
            raise ValueError(f"current_state shape {current_state.shape} != grid {(h, w)}")
        base_ws = (
            float(base_wind_speed_mps)
            if base_wind_speed_mps is not None
            else float(config["weather"]["wind_speed_mps"])
        )
        base_wd = (
            float(base_wind_dir_deg)
            if base_wind_dir_deg is not None
            else float(config["weather"]["wind_dir_deg"])
        )

        members: list[np.ndarray] = []
        if current_state is not None and not np.any(current_state == CellState.BURNING):
            # No active burning cells: never resurrect initial config ignitions as phantom fires
            all_inf = np.full((h, w), np.inf, dtype=np.float32)
            members = [all_inf.copy() for _ in range(self.ensemble_size)]
            burn_prob = np.zeros((h, w), dtype=np.float32)
            p20 = all_inf.copy()
            p50 = all_inf.copy()
            p80 = all_inf.copy()
        else:
            for idx in range(self.ensemble_size):
                m_cfg = clone_config(config)
                ws_mult = float(max(0.1, 1.0 + rng.normal(0.0, self.wind_speed_sigma_frac)))
                wd_shift = float(rng.normal(wind_bias_deg, self.wind_dir_sigma_deg))
                sp_scale = float(max(0.25, 1.0 + rng.normal(0.0, self.spread_scale_sigma)))
                m_cfg["weather"]["wind_speed_mps"] = max(0.0, base_ws * ws_mult)
                m_cfg["weather"]["wind_dir_deg"] = _wrap_deg(base_wd + wd_shift)
                # Shift future wind events relative to step_offset and drop already-elapsed ones
                if "wind_events" in m_cfg:
                    perturbed_events = []
                    for ev in m_cfg["wind_events"]:
                        rel_step = int(ev["step"]) - step_offset
                        if rel_step <= 0:
                            continue
                        ev_copy = dict(ev)
                        ev_copy["step"] = rel_step
                        ev_copy["wind_speed_mps"] = max(0.0, float(ev["wind_speed_mps"]) * ws_mult)
                        ev_copy["wind_dir_deg"] = _wrap_deg(float(ev["wind_dir_deg"]) + wd_shift)
                        perturbed_events.append(ev_copy)
                    m_cfg["wind_events"] = perturbed_events
                if current_state is not None:
                    # Clamp remaining forecast horizon so replans never overshoot episode end
                    m_cfg["time"]["horizon_steps"] = max(1, horizon - step_offset)
                    # Re-seed ignitions from BURNING; treat BOTH BARRIER and BURNED as non-burnable
                    m_cfg["ignitions"] = np.argwhere(current_state == CellState.BURNING).tolist()
                    non_burn = (current_state == CellState.BARRIER) | (current_state == CellState.BURNED)
                    m_cfg["barriers"] = np.argwhere(non_burn).tolist()
                engine = StubEngine(spread_scale=sp_scale)
                member_seed = int(rng.integers(0, 2**31 - 1))
                trace = engine.run_trace(m_cfg, member_seed)
                arr = trace.arrival_time_s.astype(np.float32) + np.float32(current_time_s)
                members.append(arr)

            stack = np.stack(members, axis=0)  # (M, H, W)
            burn_prob = np.mean(np.isfinite(stack), axis=0).astype(np.float32)

            # Compute exact order statistics with inf preserved as unburned sentinel
            sorted_stack = np.sort(stack, axis=0)
            p20 = self._quantile_with_inf(sorted_stack, 0.20)
            p50 = self._quantile_with_inf(sorted_stack, 0.50)
            p80 = self._quantile_with_inf(sorted_stack, 0.80)

        metadata = {
            "provenance": make_provenance(
                data_tag="simulated",
                source="witness_m3.stubs.StubArrivalFields",
                generator="m3-decision/witness_m3/stubs/arrival.py",
                seed=seed,
                cfg_hash=config_hash(config),
                notes=[
                    "[ASSUMPTION] Perturbed radial-spread ensemble; NOT calibrated forecast.",
                ],
            ),
            "grid": {
                "rows": h,
                "cols": w,
                "cell_size_m": float(config["grid"]["cell_size_m"]),
            },
            "time_unit": "s",
            "unburned_sentinel": "inf",
            "ensemble_size": self.ensemble_size,
            "quantiles": ["p20", "p50", "p80"],
        }
        af = ArrivalFields(
            p20=p20,
            p50=p50,
            p80=p80,
            burn_prob=burn_prob,
            metadata=metadata,
            members=members,
        )
        af.validate()
        return af

    @staticmethod
    def _quantile_with_inf(sorted_stack: np.ndarray, q: float) -> np.ndarray:
        m = sorted_stack.shape[0]
        pos = int(math.floor(q * (m - 1)))
        pos = max(0, min(m - 1, pos))
        return sorted_stack[pos].astype(np.float32)
