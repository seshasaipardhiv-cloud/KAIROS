"""S1(a): Trivial wind-biased radial-spread StubEngine obeying provisional contract API.

All outputs are tagged `simulated` and NEVER presented as `observed`.
This is a lightweight deterministic test double for M3 — NOT a physical wildfire solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import validate_scenario
from ..contract import CellState, Trace
from ..contract_v01 import splitmix64_noise_stub
from ..provenance import config_hash, make_provenance


def _stub_intensity_kw_m(
    *,
    heat_yield_kj_kg: float,
    fuel_kg_m2: float,
    base_spread_mps: float,
    wind_coeff: float,
    wind_speed_mps: float,
) -> float:
    """Shared Byram-like synthetic intensity helper used identically in init() and step()."""
    return float(
        max(
            0.0,
            heat_yield_kj_kg * (float(fuel_kg_m2) * 0.45) * (base_spread_mps * (1.0 + wind_coeff * wind_speed_mps)) * 0.12,
        )
    )


@dataclass
class EngineState:
    step_idx: int
    time_s: float
    state: np.ndarray            # (H, W) uint8
    fuel: np.ndarray             # (H, W) float32
    intensity_kw_m: np.ndarray   # (H, W) float32
    arrival_time_s: np.ndarray   # (H, W) float32
    progress: np.ndarray         # (H, W) float32 continuous arrival progress [0, 1+]
    wind_speed_mps: float
    wind_dir_deg: float
    config: dict[str, Any]
    seed: int
    rng_state: dict[str, Any]


class StubEngine:
    """Deterministic radial-spread stub engine obeying init / step / run_trace."""

    def __init__(
        self,
        *,
        spread_scale: float = 1.0,
        burn_duration_s: float = 300.0,
        wind_coeff: float = 0.25,
    ) -> None:
        self.spread_scale = float(spread_scale)
        self.burn_duration_s = float(burn_duration_s)  # [ASSUMPTION]
        self.wind_coeff = float(wind_coeff)            # [ASSUMPTION]

    def init(self, config: dict[str, Any], seed: int) -> EngineState:
        validate_scenario(config)
        h = int(config["grid"]["rows"])
        w = int(config["grid"]["cols"])
        fuel_load = float(config.get("fuel_load_kg_m2", 1.2))
        rng = np.random.default_rng(int(seed))

        state = np.full((h, w), CellState.UNBURNED, dtype=np.uint8)
        fuel = np.full((h, w), fuel_load, dtype=np.float32)
        intensity = np.zeros((h, w), dtype=np.float32)
        arrival = np.full((h, w), np.inf, dtype=np.float32)
        progress = np.zeros((h, w), dtype=np.float32)

        for r, c in config.get("barriers", []):
            state[r, c] = CellState.BARRIER
            fuel[r, c] = 0.0

        init_ws = float(config["weather"]["wind_speed_mps"])
        init_wd = float(config["weather"]["wind_dir_deg"]) % 360.0
        if init_wd >= 360.0:
            init_wd = 0.0
        for ev in config.get("wind_events", []):
            if int(ev["step"]) == 0:
                init_ws = float(ev["wind_speed_mps"])
                init_wd = float(ev["wind_dir_deg"]) % 360.0
                if init_wd >= 360.0:
                    init_wd = 0.0

        heat_yield = float(config.get("heat_yield_kj_kg", 18000.0))
        base_spread = float(config.get("base_spread_mps", 0.25)) * self.spread_scale
        init_intensity = _stub_intensity_kw_m(
            heat_yield_kj_kg=heat_yield,
            fuel_kg_m2=fuel_load,
            base_spread_mps=base_spread,
            wind_coeff=self.wind_coeff,
            wind_speed_mps=init_ws,
        )

        for r, c in config["ignitions"]:
            if state[r, c] != CellState.BARRIER:
                state[r, c] = CellState.BURNING
                arrival[r, c] = 0.0
                progress[r, c] = 1.0
                intensity[r, c] = init_intensity

        return EngineState(
            step_idx=0,
            time_s=0.0,
            state=state,
            fuel=fuel,
            intensity_kw_m=intensity,
            arrival_time_s=arrival,
            progress=progress,
            wind_speed_mps=init_ws,
            wind_dir_deg=init_wd,
            config=config,
            seed=int(seed),
            rng_state=rng.bit_generator.state,
        )

    def _apply_wind_events(self, st: EngineState, next_step: int) -> tuple[float, float]:
        ws = st.wind_speed_mps
        wd = st.wind_dir_deg
        for ev in st.config.get("wind_events", []):
            if int(ev["step"]) == next_step:
                ws = float(ev["wind_speed_mps"])
                wd = float(ev["wind_dir_deg"]) % 360.0
                if wd >= 360.0:
                    wd = 0.0
        return ws, wd

    def step(self, st: EngineState, actions: list[dict[str, Any]] | None = None) -> EngineState:
        cfg = st.config
        h, w = st.state.shape
        dt_s = float(cfg["time"]["dt_s"])
        cell_size_m = float(cfg["grid"]["cell_size_m"])
        base_spread = float(cfg.get("base_spread_mps", 0.25)) * self.spread_scale
        heat_yield = float(cfg.get("heat_yield_kj_kg", 18000.0))
        fuel_load = float(cfg.get("fuel_load_kg_m2", 1.2))
        next_step = st.step_idx + 1
        next_time = next_step * dt_s

        rng = np.random.default_rng()
        rng.bit_generator.state = st.rng_state

        new_state = st.state.copy()
        new_fuel = st.fuel.copy()
        new_intensity = np.zeros((h, w), dtype=np.float32)
        new_arrival = st.arrival_time_s.copy()
        new_progress = st.progress.copy()

        # Apply suppression / line-build actions before spread step
        if actions:
            for act in actions:
                kind = act.get("action")
                if kind in ("BUILD_LINE", "SUPPRESS"):
                    target = act.get("target_cell")
                else:
                    target = act.get("target_cell") or act.get("to_cell")
                if target is None:
                    continue
                tr, tc = int(target[0]), int(target[1])
                if not (0 <= tr < h and 0 <= tc < w):
                    continue
                if kind == "BUILD_LINE":
                    if new_state[tr, tc] == CellState.UNBURNED:
                        new_state[tr, tc] = CellState.BARRIER
                        new_fuel[tr, tc] = 0.0
                elif kind == "SUPPRESS":
                    if new_state[tr, tc] == CellState.BURNING:
                        eff = float(act.get("suppression_effect", 0.85))
                        if not math.isfinite(eff) or eff < 0.0:
                            raise ValueError(f"suppression_effect must be finite and >= 0, got {eff}")
                        new_fuel[tr, tc] = max(0.0, new_fuel[tr, tc] * (1.0 - min(1.0, eff)))
                        if new_fuel[tr, tc] <= 0.25 * fuel_load:
                            new_fuel[tr, tc] = 0.0
                            new_state[tr, tc] = CellState.BURNED
                            new_intensity[tr, tc] = 0.0

        ws, wd = self._apply_wind_events(st, next_step)
        rad = math.radians(wd)
        # 0 deg = N (-row), 90 deg = E (+col)
        wx = math.sin(rad)   # +col component
        wy = -math.cos(rad)  # +row component

        # Fuel depletion for currently burning cells (strictly monotone -> BURNED)
        burn_rate = fuel_load / max(self.burn_duration_s, dt_s)
        burning_mask = new_state == CellState.BURNING
        br_indices = np.argwhere(burning_mask)

        # Accumulate radial spread progress from active burning cells to 8-neighbors BEFORE burnout
        progress_delta = np.zeros((h, w), dtype=np.float32)
        for r, c in br_indices:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    if new_state[nr, nc] != CellState.UNBURNED:
                        continue
                    dist = math.hypot(dr, dc)
                    dir_dot = (dr * wy + dc * wx) / dist
                    wind_factor = max(0.25, 1.0 + self.wind_coeff * ws * dir_dot)
                    local_ros = base_spread * wind_factor
                    # Counter-based deterministic jitter (order-independent across cells)
                    cell_id = int(nr) * w + int(nc)
                    u01 = (splitmix64_noise_stub(st.seed, cell_id, st.step_idx, 0) >> 11) * (1.0 / (1 << 53))
                    jitter = 0.95 + 0.10 * u01
                    dp = (local_ros * jitter * dt_s) / (dist * cell_size_m)
                    progress_delta[nr, nc] = max(progress_delta[nr, nc], dp)

            new_fuel[r, c] = max(0.0, new_fuel[r, c] - burn_rate * dt_s)
            if new_fuel[r, c] <= 1e-6:
                new_fuel[r, c] = 0.0
                new_state[r, c] = CellState.BURNED
                continue

            new_intensity[r, c] = _stub_intensity_kw_m(
                heat_yield_kj_kg=heat_yield,
                fuel_kg_m2=float(new_fuel[r, c]),
                base_spread_mps=base_spread,
                wind_coeff=self.wind_coeff,
                wind_speed_mps=ws,
            )

        new_progress += progress_delta
        ignite_mask = (new_state == CellState.UNBURNED) & (new_progress >= 1.0)
        new_cell_i = _stub_intensity_kw_m(
            heat_yield_kj_kg=heat_yield,
            fuel_kg_m2=fuel_load,
            base_spread_mps=base_spread,
            wind_coeff=self.wind_coeff,
            wind_speed_mps=ws,
        )
        for r, c in np.argwhere(ignite_mask):
            new_state[r, c] = CellState.BURNING
            new_arrival[r, c] = np.float32(next_time)
            new_intensity[r, c] = new_cell_i

        return EngineState(
            step_idx=next_step,
            time_s=next_time,
            state=new_state,
            fuel=new_fuel,
            intensity_kw_m=new_intensity,
            arrival_time_s=new_arrival,
            progress=new_progress,
            wind_speed_mps=ws,
            wind_dir_deg=wd,
            config=cfg,
            seed=st.seed,
            rng_state=rng.bit_generator.state,
        )

    def run_trace(
        self,
        config: dict[str, Any],
        seed: int,
        actions_by_step: dict[int, list[dict[str, Any]]] | None = None,
    ) -> Trace:
        horizon = int(config["time"]["horizon_steps"])
        dt_s = float(config["time"]["dt_s"])
        h = int(config["grid"]["rows"])
        w = int(config["grid"]["cols"])

        states = np.zeros((horizon + 1, h, w), dtype=np.uint8)
        fuels = np.zeros((horizon + 1, h, w), dtype=np.float32)
        intensities = np.zeros((horizon + 1, h, w), dtype=np.float32)
        times = np.zeros((horizon + 1,), dtype=np.float32)

        st = self.init(config, seed)
        states[0] = st.state
        fuels[0] = st.fuel
        intensities[0] = st.intensity_kw_m
        times[0] = 0.0

        for step_idx in range(horizon):
            step_actions = actions_by_step.get(step_idx) if actions_by_step else None
            st = self.step(st, step_actions)
            states[step_idx + 1] = st.state
            fuels[step_idx + 1] = st.fuel
            intensities[step_idx + 1] = st.intensity_kw_m
            times[step_idx + 1] = np.float32(st.time_s)

        metadata = {
            "provenance": make_provenance(
                data_tag="simulated",
                source="witness_m3.stubs.StubEngine",
                generator="m3-decision/witness_m3/stubs/engine.py",
                seed=seed,
                cfg_hash=config_hash(config),
                notes=[
                    "[ASSUMPTION] Trivial wind-biased radial-spread stub engine; NOT physical fire model.",
                ],
            ),
            "scenario_id": config.get("scenario_id", "unnamed"),
            "grid": {
                "rows": h,
                "cols": w,
                "cell_size_m": float(config["grid"]["cell_size_m"]),
            },
            "time": {
                "dt_s": dt_s,
                "horizon_steps": horizon,
            },
            "seed": int(seed),
        }
        trace = Trace(
            state=states,
            fuel=fuels,
            intensity_kw_m=intensities,
            arrival_time_s=st.arrival_time_s,
            time_s=times,
            metadata=metadata,
        )
        trace.validate()
        return trace
