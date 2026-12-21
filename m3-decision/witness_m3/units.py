"""S2: Unit types, state machine, and contract-compliant action records.

States: IDLE, MOVING, SUPPRESSING, COOLDOWN, REFILLING, LOST.
Enforces capacity >= 0, cooldown steps, refill duration, and no double-tasking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .config import CONFIGS_DIR, load_yaml
from .contract import CellState


class UnitState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    SUPPRESSING = "SUPPRESSING"
    COOLDOWN = "COOLDOWN"
    REFILLING = "REFILLING"
    LOST = "LOST"


@dataclass(frozen=True)
class UnitSpec:
    unit_type: str
    speed_cells_per_step: int
    capacity: float
    cooldown_steps: int
    refill_steps: int
    max_slope_deg: float
    suppression_effect: float
    line_build_cost_s: float
    can_observe: bool
    observe_radius_cells: int
    observe_cost_steps: int
    can_build_line: bool
    can_suppress: bool
    is_aerial: bool = False


def load_unit_specs(path: str | Path | None = None) -> dict[str, UnitSpec]:
    yaml_path = Path(path) if path is not None else CONFIGS_DIR / "units.yaml"
    raw = load_yaml(yaml_path)
    specs: dict[str, UnitSpec] = {}
    for name, d in raw["unit_types"].items():
        max_slope = float(d["max_slope_deg"])
        is_aerial = bool(d["is_aerial"]) if "is_aerial" in d else max_slope >= 89.0
        specs[name] = UnitSpec(
            unit_type=str(name),
            speed_cells_per_step=int(d["speed_cells_per_step"]),
            capacity=float(d["capacity"]),
            cooldown_steps=int(d["cooldown_steps"]),
            refill_steps=int(d["refill_steps"]),
            max_slope_deg=max_slope,
            suppression_effect=float(d["suppression_effect"]),
            line_build_cost_s=float(d["line_build_cost_s"]),
            can_observe=bool(d.get("can_observe", False)),
            observe_radius_cells=int(d.get("observe_radius_cells", 0)),
            observe_cost_steps=int(d.get("observe_cost_steps", 0)),
            can_build_line=bool(d.get("can_build_line", True)),
            can_suppress=bool(d.get("can_suppress", True)),
            is_aerial=is_aerial,
        )
    return specs


@dataclass
class Unit:
    unit_id: str
    spec: UnitSpec
    cell: tuple[int, int]
    state: UnitState = UnitState.IDLE
    capacity: float | None = None
    cooldown_remaining: int = 0
    refill_remaining: int = 0
    assigned_target: tuple[int, int] | None = None
    travel_cells: int = 0
    cells_suppressed: int = 0
    line_cells_built: int = 0
    observe_count: int = 0
    withdraw_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.capacity is None:
            self.capacity = self.spec.capacity
        else:
            self.capacity = float(self.capacity)

    def check_invariants(self) -> None:
        if self.capacity < -1e-9:
            raise ValueError(f"Unit {self.unit_id} capacity went negative: {self.capacity}")
        if self.cooldown_remaining < 0:
            raise ValueError(f"Unit {self.unit_id} cooldown went negative")
        if self.refill_remaining < 0:
            raise ValueError(f"Unit {self.unit_id} refill went negative")

    def tick_status(self, fire_state_at_cell: int, dt_s: float) -> dict[str, Any] | None:
        """Advance passive LOST / COOLDOWN / REFILLING states before taking new action.

        Returns an action dict if the unit is consumed by LOST/COOLDOWN/REFILLING this step.
        """
        if self.state == UnitState.LOST:
            return self._record("IDLE", self.cell, None, "unit_already_lost", dt_s)

        if fire_state_at_cell == CellState.BURNING and not self.spec.is_aerial:
            self.state = UnitState.LOST
            self.assigned_target = None
            return self._record("WITHDRAW", self.cell, None, "overtaken_by_fire", dt_s)

        if self.cooldown_remaining > 0:
            self.state = UnitState.COOLDOWN
            self.cooldown_remaining -= 1
            return self._record("COOLDOWN", self.cell, None, "cooldown_recovery", dt_s)

        if self.refill_remaining > 0:
            self.state = UnitState.REFILLING
            self.refill_remaining -= 1
            if self.refill_remaining == 0:
                self.capacity = self.spec.capacity
                self.state = UnitState.IDLE
            return self._record("REFILL", self.cell, None, "refilling_at_depot", dt_s)

        if self.state in (UnitState.COOLDOWN, UnitState.REFILLING):
            self.state = UnitState.IDLE
        return None

    def start_refill(self, dt_s: float) -> dict[str, Any]:
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot refill")
        if self.cooldown_remaining > 0:
            raise ValueError(f"Unit {self.unit_id} is in cooldown and cannot refill")
        if self.refill_remaining > 0:
            raise ValueError(f"Unit {self.unit_id} is already refilling")
        self.refill_remaining = max(0, self.spec.refill_steps - 1)
        if self.refill_remaining == 0:
            self.capacity = self.spec.capacity
            self.state = UnitState.IDLE
        else:
            self.state = UnitState.REFILLING
        self.assigned_target = None
        return self._record("REFILL", self.cell, self.cell, "start_refill", dt_s)

    def move_to(
        self,
        next_cell: tuple[int, int],
        reason: str,
        dt_s: float,
        *,
        travel_steps: int | None = None,
    ) -> dict[str, Any]:
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot move")
        old = self.cell
        if travel_steps is not None:
            self.travel_cells += max(0, int(travel_steps))
        else:
            self.travel_cells += abs(next_cell[0] - old[0]) + abs(next_cell[1] - old[1])
        self.cell = next_cell
        self.state = UnitState.MOVING
        return self._record("MOVE", old, next_cell, reason, dt_s)

    def suppress(self, target_cell: tuple[int, int], reason: str, dt_s: float) -> dict[str, Any]:
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot suppress")
        if not self.spec.can_suppress:
            raise ValueError(f"Unit {self.unit_id} ({self.spec.unit_type}) cannot suppress")
        if self.capacity < 1.0:
            raise ValueError(f"Unit {self.unit_id} lacks capacity to suppress ({self.capacity})")
        if self.cooldown_remaining > 0:
            raise ValueError(f"Unit {self.unit_id} is in cooldown")
        if self.refill_remaining > 0 or self.state == UnitState.REFILLING:
            raise ValueError(f"Unit {self.unit_id} is refilling")
        self.capacity = max(0.0, self.capacity - 1.0)
        self.cells_suppressed += 1
        self.state = UnitState.SUPPRESSING
        self.cooldown_remaining = self.spec.cooldown_steps
        act = self._record("SUPPRESS", self.cell, target_cell, reason, dt_s)
        act["suppression_effect"] = self.spec.suppression_effect
        return act

    def build_line(self, target_cell: tuple[int, int], reason: str, dt_s: float) -> dict[str, Any]:
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot build line")
        if not self.spec.can_build_line:
            raise ValueError(f"Unit {self.unit_id} ({self.spec.unit_type}) cannot build line")
        if self.capacity < 1.0:
            raise ValueError(f"Unit {self.unit_id} lacks capacity to build line ({self.capacity})")
        if self.cooldown_remaining > 0:
            raise ValueError(f"Unit {self.unit_id} is in cooldown")
        if self.refill_remaining > 0 or self.state == UnitState.REFILLING:
            raise ValueError(f"Unit {self.unit_id} is refilling")
        self.capacity = max(0.0, self.capacity - 1.0)
        self.line_cells_built += 1
        self.state = UnitState.SUPPRESSING
        self.cooldown_remaining = self.spec.cooldown_steps
        return self._record("BUILD_LINE", self.cell, target_cell, reason, dt_s)

    def observe(self, target_cell: tuple[int, int], reason: str, dt_s: float) -> dict[str, Any]:
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot observe")
        if not self.spec.can_observe:
            raise ValueError(f"Unit {self.unit_id} ({self.spec.unit_type}) cannot observe")
        if self.cooldown_remaining > 0:
            raise ValueError(f"Unit {self.unit_id} is in cooldown and cannot observe")
        if self.refill_remaining > 0 or self.state == UnitState.REFILLING:
            raise ValueError(f"Unit {self.unit_id} is refilling and cannot observe")
        self.observe_count += 1
        self.state = UnitState.IDLE
        self.cooldown_remaining = self.spec.observe_cost_steps
        return self._record("OBSERVE", self.cell, target_cell, reason, dt_s)

    def idle(self, reason: str, dt_s: float) -> dict[str, Any]:
        if self.state != UnitState.LOST:
            self.state = UnitState.IDLE
        return self._record("IDLE", self.cell, None, reason, dt_s)

    def withdraw(
        self,
        safe_cell: tuple[int, int],
        reason: str,
        dt_s: float,
        *,
        travel_steps: int | None = None,
    ) -> dict[str, Any]:
        """Tactical safety retreat toward `safe_cell` (records WITHDRAW action)."""
        if self.state == UnitState.LOST:
            raise ValueError(f"Unit {self.unit_id} is LOST and cannot withdraw")
        old = self.cell
        if travel_steps is not None:
            self.travel_cells += max(0, int(travel_steps))
        else:
            self.travel_cells += abs(safe_cell[0] - old[0]) + abs(safe_cell[1] - old[1])
        self.cell = safe_cell
        self.assigned_target = None
        self.state = UnitState.MOVING
        self.withdraw_count += 1
        return self._record("WITHDRAW", old, safe_cell, reason, dt_s)

    def _record(
        self,
        action: str,
        from_cell: tuple[int, int],
        target_cell: tuple[int, int] | None,
        reason: str,
        dt_s: float,
    ) -> dict[str, Any]:
        self.check_invariants()
        rec: dict[str, Any] = {
            "unit_id": self.unit_id,
            "unit_type": self.spec.unit_type,
            "action": action,
            "state": self.state.value,
            "from_cell": [int(from_cell[0]), int(from_cell[1])],
            "to_cell": [int(self.cell[0]), int(self.cell[1])],
            "target_cell": [int(target_cell[0]), int(target_cell[1])] if target_cell is not None else None,
            "reason": str(reason),
            "capacity_remaining": float(round(self.capacity, 6)),
            "cooldown_remaining_s": float(self.cooldown_remaining * dt_s),
        }
        self.history.append(rec)
        return rec


def create_units_from_config(cfg: dict[str, Any], specs: dict[str, UnitSpec] | None = None) -> list[Unit]:
    unit_specs = specs if specs is not None else load_unit_specs()
    units: list[Unit] = []
    seen_ids: set[str] = set()
    for ucfg in cfg["units"]:
        uid = str(ucfg["id"])
        if uid in seen_ids:
            raise ValueError(f"Duplicate unit_id: {uid}")
        seen_ids.add(uid)
        utype = str(ucfg["type"])
        if utype not in unit_specs:
            raise ValueError(f"Unknown unit type {utype!r}")
        r, c = int(ucfg["cell"][0]), int(ucfg["cell"][1])
        units.append(Unit(unit_id=uid, spec=unit_specs[utype], cell=(r, c)))
    return units
