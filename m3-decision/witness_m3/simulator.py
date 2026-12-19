"""Coupled deterministic episode runner: StubEngine + Units + Policy -> Trace, Actions, Metrics."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import build_slope_raster, validate_scenario
from .contract import Trace, validate_against_schema
from .metrics import compute_metrics
from .pathing import ReservationTable
from .provenance import config_hash, make_provenance
from .stubs.engine import EngineState, StubEngine
from .units import Unit, UnitSpec, create_units_from_config, load_unit_specs


class DispatchPolicy(Protocol):
    name: str
    replan_count: int

    def reset(self, config: dict[str, Any], seed: int, units: list[Unit]) -> None: ...

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]: ...


@dataclass
class EpisodeResult:
    policy_name: str
    trace: Trace
    actions_log: dict[str, Any]
    metrics: dict[str, Any]
    units: list[Unit]

    def save_actions_json(self, path: str | Path) -> Path:
        validate_against_schema(self.actions_log, "actions.schema.json")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.actions_log, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out


def run_episode(
    config: dict[str, Any],
    seed: int,
    policy: DispatchPolicy,
    *,
    engine: StubEngine | None = None,
    unit_specs: dict[str, UnitSpec] | None = None,
) -> EpisodeResult:
    """Run one deterministic episode from config+seed with strict contract validation."""
    validate_scenario(config)
    eng = engine if engine is not None else StubEngine()
    specs = unit_specs if unit_specs is not None else load_unit_specs()
    units = create_units_from_config(config, specs)
    slope_deg = build_slope_raster(config)
    reservations = ReservationTable()

    h = int(config["grid"]["rows"])
    w = int(config["grid"]["cols"])
    dt_s = float(config["time"]["dt_s"])
    horizon = int(config["time"]["horizon_steps"])

    t0 = time.perf_counter()
    st = eng.init(config, seed)
    policy.reset(config, seed, units)

    states = np.zeros((horizon + 1, h, w), dtype=np.uint8)
    fuels = np.zeros((horizon + 1, h, w), dtype=np.float32)
    intensities = np.zeros((horizon + 1, h, w), dtype=np.float32)
    times = np.zeros((horizon + 1,), dtype=np.float32)
    states[0] = st.state
    fuels[0] = st.fuel
    intensities[0] = st.intensity_kw_m
    times[0] = 0.0

    step_logs: list[dict[str, Any]] = []
    for step_idx in range(horizon):
        step_actions = policy.decide_step(step_idx, st, units, slope_deg, reservations)
        # Verify no two active units end up on the same cell at the same step
        occupied: dict[tuple[int, int], str] = {}
        for act in step_actions:
            if act["state"] == "LOST":
                continue
            cell = (int(act["to_cell"][0]), int(act["to_cell"][1]))
            if cell in occupied and occupied[cell] != act["unit_id"]:
                raise RuntimeError(
                    f"Reservation violation at step {step_idx}: {act['unit_id']} and {occupied[cell]} on {cell}"
                )
            occupied[cell] = act["unit_id"]

        step_logs.append(
            {
                "step": int(step_idx),
                "time_s": float(st.time_s),
                "actions": step_actions,
            }
        )
        st = eng.step(st, step_actions)
        states[step_idx + 1] = st.state
        fuels[step_idx + 1] = st.fuel
        intensities[step_idx + 1] = st.intensity_kw_m
        times[step_idx + 1] = np.float32(st.time_s)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    cfg_digest = config_hash(config)
    trace = Trace(
        state=states,
        fuel=fuels,
        intensity_kw_m=intensities,
        arrival_time_s=st.arrival_time_s,
        time_s=times,
        metadata={
            "provenance": make_provenance(
                data_tag="simulated",
                source=f"witness_m3.simulator:{policy.name}",
                generator="m3-decision/witness_m3/simulator.py",
                seed=seed,
                cfg_hash=cfg_digest,
            ),
            "scenario_id": config.get("scenario_id", "unnamed"),
            "grid": {"rows": h, "cols": w, "cell_size_m": float(config["grid"]["cell_size_m"])},
            "time": {"dt_s": dt_s, "horizon_steps": horizon},
            "seed": int(seed),
        },
    )
    trace.validate()

    actions_log: dict[str, Any] = {
        "provenance": make_provenance(
            data_tag="simulated",
            source=f"witness_m3.policy:{policy.name}",
            generator="m3-decision/witness_m3/simulator.py",
            seed=seed,
            cfg_hash=cfg_digest,
        ),
        "policy_name": policy.name,
        "grid": {"rows": h, "cols": w, "cell_size_m": float(config["grid"]["cell_size_m"])},
        "time": {"dt_s": dt_s, "horizon_steps": horizon},
        "steps": step_logs,
    }
    validate_against_schema(actions_log, "actions.schema.json")

    metrics = compute_metrics(
        config=config,
        seed=seed,
        policy_name=policy.name,
        trace=trace,
        units=units,
        runtime_ms=runtime_ms,
        replan_count=getattr(policy, "replan_count", 0),
    )
    return EpisodeResult(
        policy_name=policy.name,
        trace=trace,
        actions_log=actions_log,
        metrics=metrics,
        units=units,
    )
