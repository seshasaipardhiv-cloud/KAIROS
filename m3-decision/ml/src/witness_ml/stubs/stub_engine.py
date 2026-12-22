"""Deterministic stub wildfire cellular engine matching CONTRACT_v0.1.md §5-§8, §11.

Used strictly standalone until Part C integrates m2-physics.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contract import validate_metrics, validate_scenario
from ..repro import uniform01

# SimState integer codes (CONTRACT_v0.1.md §5)
UNBURNED = 0
BURNING = 1
BURNED = 2
CONTAINED = 3
NON_BURNABLE = 4

_NEIGHBORS_8 = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
)


def min_water_required(kind: str, amount: float) -> float:
    """Shared exact minimum water requirement for suppressant actions."""
    if kind == "drop":
        return max(float(amount), 1.0)
    if kind == "direct_attack":
        return max(float(amount), 0.5)
    return 0.0


def _clamp_step_toward(row: int, col: int, target_r: int, target_c: int, max_cells: float, rows: int, cols: int) -> tuple[int, int, float, bool]:
    dr = float(target_r - row)
    dc = float(target_c - col)
    dist = float(np.hypot(dr, dc))
    if dist <= max_cells + 1e-6:
        return int(target_r), int(target_c), dist, True
    scale = max_cells / max(dist, 1e-9)
    nr = int(np.clip(round(row + dr * scale), 0, rows - 1))
    nc = int(np.clip(round(col + dc * scale), 0, cols - 1))
    # Ensure clamped discrete move does not exceed max_cells
    while float(np.hypot(nr - row, nc - col)) > max_cells + 1e-6 and (nr != row or nc != col):
        if abs(nr - row) >= abs(nc - col) and nr != row:
            nr += -1 if nr > row else 1
        elif nc != col:
            nc += -1 if nc > col else 1
    actual_d = float(np.hypot(nr - row, nc - col))
    return nr, nc, actual_d, (nr == target_r and nc == target_c)


@dataclass
class UnitRuntime:
    unit_id: int
    unit_type: str
    row: int
    col: int
    water: float
    cooldown: int
    max_water: float


@dataclass
class StubState:
    state: np.ndarray            # int8 (rows, cols)
    arrival_min: np.ndarray      # float32 (rows, cols)
    burnout_min: np.ndarray      # float32 (rows, cols)
    suppression: np.ndarray      # float32 (rows, cols)
    ros_mult: np.ndarray         # float32 (rows, cols)
    moist_boost: np.ndarray      # float32 (rows, cols)
    fuel_remaining: np.ndarray   # float32 (rows, cols)
    units: list[UnitRuntime]
    tick: int = 0
    water_used: float = 0.0
    line_cells: int = 0
    travel_km: float = 0.0
    t_contain_min: float | None = None
    history_states: list[np.ndarray] = field(default_factory=list)
    history_units: list[np.ndarray] = field(default_factory=list)

    def copy(self) -> "StubState":
        return StubState(
            state=self.state.copy(),
            arrival_min=self.arrival_min.copy(),
            burnout_min=self.burnout_min.copy(),
            suppression=self.suppression.copy(),
            ros_mult=self.ros_mult.copy(),
            moist_boost=self.moist_boost.copy(),
            fuel_remaining=self.fuel_remaining.copy(),
            units=[UnitRuntime(**vars(u)) for u in self.units],
            tick=self.tick,
            water_used=self.water_used,
            line_cells=self.line_cells,
            travel_km=self.travel_km,
            t_contain_min=self.t_contain_min,
            history_states=[s.copy() for s in self.history_states],
            history_units=[u.copy() for u in self.history_units],
        )


def _horn_slope_aspect(elev: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Horn 3x3 slope/aspect with row 0 = north and aspect_rad = downslope azimuth (0=N clockwise)."""
    z = np.asarray(elev, dtype=np.float64)
    padded = np.pad(z, pad_width=1, mode="edge")
    z_nw, z_n, z_ne = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    z_w, z_e = padded[1:-1, :-2], padded[1:-1, 2:]
    z_sw, z_s, z_se = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
    dz_dx = ((z_ne + 2.0 * z_e + z_se) - (z_nw + 2.0 * z_w + z_sw)) / (8.0 * float(cell_m))
    dz_dy = ((z_nw + 2.0 * z_n + z_ne) - (z_sw + 2.0 * z_s + z_se)) / (8.0 * float(cell_m))
    grad = np.hypot(dz_dx, dz_dy)
    slope = np.clip(np.arctan(grad), 0.0, float(np.deg2rad(85.0)))
    aspect = np.mod(np.arctan2(-dz_dx, -dz_dy), 2.0 * np.pi)
    aspect = np.where(grad < 1e-12, 0.0, aspect)
    return np.ascontiguousarray(slope, dtype=np.float32), np.ascontiguousarray(aspect, dtype=np.float32)


def _nearest_valid_rc(r: int, c: int, blocked: np.ndarray) -> tuple[int, int]:
    """Return nearest unblocked (row, col), or original if entire grid is blocked."""
    rows, cols = blocked.shape
    if not blocked[r, c]:
        return int(r), int(c)
    open_rc = np.argwhere(~blocked)
    if open_rc.size == 0:
        return int(r), int(c)
    dists = (open_rc[:, 0] - r) ** 2 + (open_rc[:, 1] - c) ** 2
    idx = int(np.argmin(dists))
    return int(open_rc[idx, 0]), int(open_rc[idx, 1])


def make_stub_scenario(
    seed: int,
    cfg: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Build deterministic (landscape, weather, scenario) conforming to CONTRACT_v0.1.md."""
    g = cfg["grid"]
    sc = cfg["scenario"]
    rows, cols = int(g["rows"]), int(g["cols"])
    cell_m, dt_min = float(g["cell_m"]), float(g["dt_min"])
    horizon = int(sc["horizon_steps"])
    ov = dict(overrides or {})

    # Deterministic PRNG seeded solely by scenario seed
    def u(cell_id: int, step: int, stream: int) -> float:
        return uniform01(int(seed), cell_id, step, stream)

    yy, xx = np.indices((rows, cols), dtype=np.float64)
    elev = (300.0 + 90.0 * np.sin(yy / max(rows, 1) * np.pi) + 60.0 * np.cos(xx / max(cols, 1) * 1.4 * np.pi)).astype(np.float32)
    slope, aspect = _horn_slope_aspect(elev, cell_m)

    fuel_load = np.zeros((rows, cols), dtype=np.float32)
    canopy = np.zeros((rows, cols), dtype=np.float32)
    m_dead = np.zeros((rows, cols), dtype=np.float32)
    base_m = float(ov.get("moisture_base", 0.07 + 0.08 * u(0, 0, 1)))
    for r in range(rows):
        for c in range(cols):
            cid = r * cols + c
            fuel_load[r, c] = float(0.8 + 2.4 * u(cid, 0, 2))
            canopy[r, c] = float(0.1 + 0.7 * u(cid, 0, 3))
            m_dead[r, c] = float(np.clip(base_m + 0.06 * (u(cid, 0, 4) - 0.5), 0.02, 0.45))

    fuel_id = np.where(fuel_load > 2.2, 3, np.where(fuel_load > 1.4, 2, 1)).astype(np.int16)
    road_mask = np.zeros((rows, cols), dtype=np.uint8)
    water_mask = np.zeros((rows, cols), dtype=np.uint8)
    road_r = rows // 2
    if rows >= 3:
        road_r = max(1, min(rows - 2, int(rows * (0.3 + 0.4 * u(1, 0, 5)))))
        road_mask[road_r, :] = 1
    if cols >= 3:
        water_c = max(1, min(cols - 2, int(cols * (0.72 + 0.18 * u(2, 0, 6)))))
        water_mask[:, water_c] = 1
        if rows >= 3:
            water_mask[road_r, water_c] = 0
    fuel_id[road_mask == 1] = 5
    fuel_id[water_mask == 1] = 6

    valid_mask = np.ones((rows, cols), dtype=np.uint8)
    asset_value = np.zeros((rows, cols), dtype=np.float32)
    # Place assets along the road/WUI strip
    for r in range(max(0, road_r - 2), min(rows, road_r + 3)):
        for c in range(cols):
            if water_mask[r, c] == 0 and road_mask[r, c] == 0:
                asset_value[r, c] = float(1.0 + 3.0 * u(r * cols + c, 0, 7))
    trust = np.clip(0.96 - 0.18 * (slope / (np.pi / 2.0)), 0.5, 1.0).astype(np.float32)

    landscape = {
        "elevation_m": np.ascontiguousarray(elev),
        "slope_rad": np.ascontiguousarray(slope),
        "aspect_rad": np.ascontiguousarray(aspect),
        "fuel_id": np.ascontiguousarray(fuel_id),
        "fuel_load_kgm2": np.ascontiguousarray(fuel_load),
        "canopy_cover": np.ascontiguousarray(canopy),
        "m_dead": np.ascontiguousarray(m_dead),
        "road_mask": np.ascontiguousarray(road_mask),
        "water_mask": np.ascontiguousarray(water_mask),
        "valid_mask": np.ascontiguousarray(valid_mask),
        "asset_value": np.ascontiguousarray(asset_value),
        "trust": np.ascontiguousarray(trust),
    }

    t_min = np.arange(horizon, dtype=np.float64) * dt_min
    w_before = float(ov.get("wind_to_deg_before", 360.0 * u(3, 0, 8))) % 360.0
    w_after = float(ov.get("wind_to_deg_after", (w_before + 90.0 + 90.0 * (u(4, 0, 9) - 0.5)) % 360.0)) % 360.0
    shift_step = int(ov.get("wind_shift_step", max(2, int(horizon * (0.35 + 0.35 * u(5, 0, 10))))))
    base_wind = float(ov.get("wind_speed_ms", 4.0 + 10.0 * u(6, 0, 11)))
    wind_to_deg = np.zeros(horizon, dtype=np.float32)
    wind_speed = np.zeros(horizon, dtype=np.float32)
    temp_c = np.zeros(horizon, dtype=np.float32)
    rh_pct = np.zeros(horizon, dtype=np.float32)
    precip = np.zeros(horizon, dtype=np.float32)
    for t in range(horizon):
        b = 1.0 if t >= shift_step else 0.0
        rad_a, rad_b = np.deg2rad(w_before), np.deg2rad(w_after)
        u_w = (1.0 - b) * np.sin(rad_a) + b * np.sin(rad_b)
        v_w = (1.0 - b) * np.cos(rad_a) + b * np.cos(rad_b)
        wd = float(np.mod(np.rad2deg(np.arctan2(u_w, v_w)), 360.0))
        wind_to_deg[t] = 0.0 if wd >= 360.0 else wd
        wind_speed[t] = float(np.clip(base_wind + 2.0 * b + (u(7, t, 12) - 0.5), 0.5, 40.0))
        temp_c[t] = float(24.0 + 6.0 * np.sin(2.0 * np.pi * t / max(horizon, 1)))
        rh_pct[t] = float(np.clip(35.0 - 15.0 * np.sin(2.0 * np.pi * t / max(horizon, 1)) + 8.0 * (u(8, t, 13) - 0.5), 8.0, 95.0))
        precip[t] = 0.0

    weather = {
        "t_min": np.ascontiguousarray(t_min, dtype=np.float64),
        "wind_speed_ms": np.ascontiguousarray(wind_speed, dtype=np.float32),
        "wind_to_deg": np.ascontiguousarray(wind_to_deg, dtype=np.float32),
        "temp_c": np.ascontiguousarray(temp_c, dtype=np.float32),
        "rh_pct": np.ascontiguousarray(rh_pct, dtype=np.float32),
        "precip_mm": np.ascontiguousarray(precip, dtype=np.float32),
    }

    if "ignitions" in ov:
        ignitions = list(ov["ignitions"])
    else:
        n_ig = int(ov.get("n_ignitions", 1 + (1 if u(9, 0, 14) > 0.65 else 0)))
        ignitions = []
        blocked_ig = (road_mask == 1) | (water_mask == 1) | (valid_mask == 0)
        for i in range(n_ig):
            ir = int(np.clip(int(rows * (0.2 + 0.6 * u(10 + i, 0, 15))), 0, rows - 1))
            ic = int(np.clip(int(cols * (0.15 + 0.5 * u(20 + i, 0, 16))), 0, cols - 1))
            ir, ic = _nearest_valid_rc(ir, ic, blocked_ig)
            t0 = 0.0 if i == 0 else float(dt_min * (1 + int(u(30 + i, 0, 17) * 3)))
            if not any(ig["row"] == ir and ig["col"] == ic and abs(float(ig["t_min"]) - t0) < 1e-6 for ig in ignitions):
                ignitions.append({"row": ir, "col": ic, "t_min": t0})
        if not ignitions:
            ir, ic = _nearest_valid_rc(rows // 2, cols // 2, blocked_ig)
            ignitions.append({"row": ir, "col": ic, "t_min": 0.0})

    if "units" in ov:
        blocked_u = (water_mask == 1) | (valid_mask == 0)
        units = []
        for u_item in ov["units"]:
            sr, sc_u = int(u_item["start_rc"][0]), int(u_item["start_rc"][1])
            sr, sc_u = _nearest_valid_rc(max(0, min(rows - 1, sr)), max(0, min(cols - 1, sc_u)), blocked_u)
            units.append({**u_item, "start_rc": [sr, sc_u]})
    else:
        min_u = int(sc["min_units"])
        max_u = int(sc["max_units"])
        n_units = int(ov.get("n_units", min_u + int(u(40, 0, 18) * (max_u - min_u + 1))))
        n_units = max(min_u, min(max_u, n_units))
        units = []
        blocked_u = (water_mask == 1) | (valid_mask == 0)
        for i in range(n_units):
            ur = int(np.clip(int(rows * (0.1 + 0.8 * u(50 + i, 0, 19))), 0, rows - 1))
            uc = int(np.clip(int(cols * (0.1 + 0.8 * u(60 + i, 0, 20))), 0, cols - 1))
            ur, uc = _nearest_valid_rc(ur, uc, blocked_u)
            utype = "engine" if i % 2 == 0 else "crew"
            units.append({"type": utype, "count": 1, "start_rc": [ur, uc]})

    scenario = {
        "id": str(ov.get("id", f"stub_s{int(seed)}")),
        "seed": int(seed),
        "config": {
            "grid": dict(g),
            "fire": {"model": "stub_cellular_v1", "tag": "simulated"},
            "spotting": {"enabled": False},
            "noise": {"rng": "splitmix64_counter"},
            "objective": dict(sc["objective_weights"]),
        },
        "ignitions": ignitions,
        "landscape_path": "stub://landscape",
        "weather_path": "stub://weather",
        "units": units,
    }
    errs = validate_scenario(scenario)
    if errs:
        raise ValueError("Invalid stub scenario: " + "; ".join(errs))
    return landscape, weather, scenario


class StubWildfireEngine:
    """Fast, deterministic cellular wildfire stub matching init/step/metrics API."""

    def __init__(self, landscape: dict[str, np.ndarray], weather: dict[str, np.ndarray], scenario: dict[str, Any], cfg: dict[str, Any]) -> None:
        self.landscape = landscape
        self.weather = weather
        self.scenario = scenario
        self.cfg = cfg
        g = scenario["config"]["grid"]
        self.rows = int(g["rows"])
        self.cols = int(g["cols"])
        self.cell_m = float(g["cell_m"])
        self.dt_min = float(g["dt_min"])
        self.horizon = int(weather["t_min"].size)
        self.seed = int(scenario["seed"])
        self.water_cap = float(cfg["scenario"]["water_capacity"])
        self.cooldown_steps = int(cfg["scenario"]["cooldown_steps"])
        self.max_move_cells_per_step = float(cfg["scenario"]["max_move_cells_per_step"])
        self.burnout_steps = float(cfg["scenario"].get("burnout_steps", 4.0))
        self.fuel_burn_rate = float(cfg["scenario"].get("fuel_burn_rate", 0.5))
        self.moist_decay = float(cfg["scenario"].get("moist_decay", 0.90))
        self.weights = dict(cfg["scenario"]["objective_weights"])

    @staticmethod
    def _encode_units(units: list[UnitRuntime]) -> np.ndarray:
        if not units:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(
            [[u.row, u.col, 1.0 if u.cooldown > 0 else 0.0, u.water, u.cooldown] for u in units],
            dtype=np.float32,
        )

    def build_trace_arrays(self, state: StubState) -> dict[str, np.ndarray]:
        """Return CONTRACT_v0.1.md §8 Trace.npz arrays (state_t, arrival_min, units)."""
        state_t = np.stack(state.history_states, axis=0).astype("<i1") if state.history_states else state.state[None].astype("<i1")
        units_t = np.stack(state.history_units, axis=0).astype("<f4") if state.history_units else self._encode_units(state.units)[None].astype("<f4")
        return {
            "state_t": np.ascontiguousarray(state_t),
            "arrival_min": np.ascontiguousarray(state.arrival_min.astype("<f4")),
            "units": np.ascontiguousarray(units_t),
        }

    def init_state(self) -> StubState:
        st = np.full((self.rows, self.cols), UNBURNED, dtype=np.int8)
        nb = (self.landscape["water_mask"] == 1) | (self.landscape["road_mask"] == 1) | (self.landscape["valid_mask"] == 0)
        st[nb] = NON_BURNABLE
        arrival = np.full((self.rows, self.cols), np.inf, dtype=np.float32)
        burnout = np.full((self.rows, self.cols), np.inf, dtype=np.float32)
        supp = np.zeros((self.rows, self.cols), dtype=np.float32)
        ros = np.ones((self.rows, self.cols), dtype=np.float32)
        moist_b = np.zeros((self.rows, self.cols), dtype=np.float32)
        fuel_rem = np.asarray(self.landscape["fuel_load_kgm2"], dtype=np.float32).copy()

        for ig in self.scenario["ignitions"]:
            if float(ig["t_min"]) <= 0.0:
                r, c = int(ig["row"]), int(ig["col"])
                if st[r, c] != NON_BURNABLE:
                    st[r, c] = BURNING
                    arrival[r, c] = 0.0
                    burnout[r, c] = float(self.dt_min * self.burnout_steps)

        units: list[UnitRuntime] = []
        uid = 0
        for u_spec in self.scenario["units"]:
            cnt = int(u_spec["count"])
            sr, sc = int(u_spec["start_rc"][0]), int(u_spec["start_rc"][1])
            for _ in range(cnt):
                units.append(UnitRuntime(uid, str(u_spec["type"]), sr, sc, self.water_cap, 0, self.water_cap))
                uid += 1

        state = StubState(st, arrival, burnout, supp, ros, moist_b, fuel_rem, units, tick=0)
        state.history_states.append(st.copy())
        state.history_units.append(self._encode_units(units))
        return state

    def step(self, state: StubState, actions: list[dict[str, Any]], record_history: bool = True) -> tuple[StubState, list[dict[str, Any]]]:
        if state.tick >= self.horizon:
            raise ValueError(f"Cannot step past scenario horizon (tick={state.tick} >= horizon={self.horizon})")
        nxt = state.copy()
        events: list[dict[str, Any]] = []
        t_idx = nxt.tick
        t_min = float(self.weather["t_min"][t_idx])

        # Decay cooldowns and evaporative moisture boost
        for u in nxt.units:
            u.cooldown = max(0, u.cooldown - 1)
        nxt.moist_boost *= np.float32(np.clip(self.moist_decay, 0.0, 1.0))

        # Apply validated actions (CONTRACT_v0.1.md §6 semantics)
        unit_map = {u.unit_id: u for u in nxt.units}
        for act in actions:
            uid = int(act["unit_id"])
            kind = str(act["kind"])
            cells = act.get("cells", [])
            amt = float(act.get("amount", 0.0))
            u = unit_map.get(uid)
            if u is None or kind == "hold" or kind == "observe" or u.cooldown > 0:
                continue
            reached = True
            if cells:
                tr, tc = int(cells[0][0]), int(cells[0][1])
                nr, nc, dist_cells, reached = _clamp_step_toward(
                    u.row, u.col, tr, tc, self.max_move_cells_per_step, self.rows, self.cols
                )
                nxt.travel_km += dist_cells * self.cell_m / 1000.0
                u.row, u.col = nr, nc
            if not reached:
                events.append({"kind": "move_clamped", "unit_id": uid, "rc": [u.row, u.col], "target_rc": [int(cells[0][0]), int(cells[0][1])]})
                continue
            # Filter secondary cells to reachable cells within max_move_cells_per_step of unit
            reachable_cells = [
                (int(rc[0]), int(rc[1]))
                for rc in cells
                if float(np.hypot(int(rc[0]) - u.row, int(rc[1]) - u.col)) <= self.max_move_cells_per_step + 1e-6
            ]
            if kind == "build_line":
                built = 0
                for r, c in reachable_cells:
                    if nxt.state[r, c] == UNBURNED:
                        nxt.suppression[r, c] = 1.0
                        nxt.state[r, c] = CONTAINED
                        nxt.line_cells += 1
                        built += 1
                if built > 0:
                    u.cooldown = max(u.cooldown, self.cooldown_steps)
            elif kind == "drop":
                req = min_water_required("drop", amt)
                valid_drop_cells = [(r, c) for r, c in reachable_cells if nxt.state[r, c] in (UNBURNED, BURNING)]
                if not valid_drop_cells:
                    continue
                spend = min(u.water, req)
                if spend < req:
                    continue
                u.water = max(0.0, u.water - spend)
                nxt.water_used += spend
                for r, c in valid_drop_cells:
                    nxt.moist_boost[r, c] = float(np.clip(nxt.moist_boost[r, c] + 0.35 * spend, 0.0, 1.5))
                    nxt.suppression[r, c] = float(np.clip(nxt.suppression[r, c] + 0.55, 0.0, 1.0))
                    # Drop suppresses only when total suppression reaches barrier threshold >= 1.0
                    if nxt.state[r, c] == BURNING and nxt.suppression[r, c] >= 1.0:
                        nxt.state[r, c] = CONTAINED
                u.cooldown = max(u.cooldown, self.cooldown_steps)
            elif kind == "direct_attack":
                req = min_water_required("direct_attack", amt)
                burning_targets = [(r, c) for r, c in reachable_cells if nxt.state[r, c] == BURNING]
                if not burning_targets:
                    continue
                spend = min(u.water, req)
                if spend < req:
                    continue
                u.water = max(0.0, u.water - spend)
                nxt.water_used += spend
                for r, c in burning_targets:
                    nxt.state[r, c] = CONTAINED
                    nxt.suppression[r, c] = 1.0
                u.cooldown = max(u.cooldown, 1)

        # Scheduled late ignitions
        next_t_min = t_min + self.dt_min
        for ig in self.scenario["ignitions"]:
            it = float(ig["t_min"])
            if t_min < it <= next_t_min:
                r, c = int(ig["row"]), int(ig["col"])
                if nxt.state[r, c] == UNBURNED:
                    nxt.state[r, c] = BURNING
                    nxt.arrival_min[r, c] = float(next_t_min)
                    nxt.burnout_min[r, c] = float(next_t_min + self.dt_min * self.burnout_steps)
                    events.append({"kind": "ignition", "rc": [r, c], "t_min": next_t_min})

        # Cellular fire spread step (wind + slope/aspect upslope alignment + ros_mult)
        w_spd = float(self.weather["wind_speed_ms"][t_idx])
        w_rad = float(np.deg2rad(float(self.weather["wind_to_deg"][t_idx])))
        w_dr, w_dc = -np.cos(w_rad), np.sin(w_rad)
        rh = float(self.weather["rh_pct"][t_idx])
        rh_factor = float(np.clip((100.0 - rh) / 70.0, 0.25, 1.5))
        slope_arr = self.landscape["slope_rad"]
        aspect_arr = self.landscape["aspect_rad"]

        burning_rc = np.argwhere(nxt.state == BURNING)
        new_ign: list[tuple[int, int]] = []
        for r, c in burning_rc:
            r, c = int(r), int(c)
            if next_t_min >= float(nxt.burnout_min[r, c]) or nxt.fuel_remaining[r, c] <= 0.0:
                nxt.state[r, c] = BURNED
                nxt.fuel_remaining[r, c] = 0.0
                continue
            nxt.fuel_remaining[r, c] = max(0.0, float(nxt.fuel_remaining[r, c]) - self.fuel_burn_rate)
            if nxt.fuel_remaining[r, c] <= 0.0:
                nxt.state[r, c] = BURNED
                continue
            for dr, dc, step_len in _NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                if nxt.state[nr, nc] != UNBURNED or nxt.suppression[nr, nc] >= 1.0:
                    continue
                cos_w = (dr * w_dr + dc * w_dc) / step_len
                asp = float(aspect_arr[nr, nc])
                up_dr, up_dc = np.cos(asp), -np.sin(asp)
                cos_s = (dr * up_dr + dc * up_dc) / step_len
                slope_f = float(np.clip(1.0 + 0.55 * np.sin(float(slope_arr[nr, nc])) * cos_s, 0.65, 1.75))
                wind_f = float(np.clip(1.0 + 0.09 * w_spd * cos_w, 0.3, 2.5))
                fuel_f = float(np.clip(self.landscape["fuel_load_kgm2"][nr, nc] / 1.8, 0.2, 1.8))
                moist_eff = float(self.landscape["m_dead"][nr, nc] + nxt.moist_boost[nr, nc])
                moist_f = float(np.clip(1.0 - 1.6 * moist_eff, 0.08, 1.0))
                supp_f = float(np.clip(1.0 - nxt.suppression[nr, nc], 0.0, 1.0))
                ros_m = float(np.clip(nxt.ros_mult[nr, nc], 0.0, 5.0))
                prob = float(np.clip((0.36 / step_len) * wind_f * slope_f * fuel_f * moist_f * rh_factor * supp_f * ros_m, 0.0, 0.95))
                # Collision-free per-cell stream ID for any grid shape (cols >= 1)
                roll = uniform01(self.seed, nr * self.cols + nc, nxt.tick + 1, stream_id=501 + r * self.cols + c)
                if roll < prob:
                    new_ign.append((nr, nc))

        for nr, nc in set(new_ign):
            if nxt.state[nr, nc] == UNBURNED:
                nxt.state[nr, nc] = BURNING
                nxt.arrival_min[nr, nc] = float(next_t_min)
                nxt.burnout_min[nr, nc] = float(next_t_min + self.dt_min * self.burnout_steps)

        nxt.tick += 1
        had_fire = bool(np.any(np.isfinite(nxt.arrival_min)))
        horizon_end_t = float(self.weather["t_min"][-1]) + self.dt_min if self.weather["t_min"].size else next_t_min
        if had_fire and nxt.t_contain_min is None and not np.any(nxt.state == BURNING) and nxt.tick >= 1:
            # Check no in-horizon future pending ignitions
            if all(float(ig["t_min"]) <= next_t_min or float(ig["t_min"]) > horizon_end_t for ig in self.scenario["ignitions"]):
                nxt.t_contain_min = float(next_t_min)
        if record_history:
            nxt.history_states.append(nxt.state.copy())
            nxt.history_units.append(self._encode_units(nxt.units))
        return nxt, events

    def compute_metrics(self, state: StubState) -> dict[str, Any]:
        # Count every cell that ever ignited (including burning cells later marked CONTAINED)
        burned_mask = (state.state == BURNING) | (state.state == BURNED) | np.isfinite(state.arrival_min)
        cell_ha = (self.cell_m * self.cell_m) / 10000.0
        burned_ha = float(np.sum(burned_mask) * cell_ha)
        assets_lost = float(np.sum(self.landscape["asset_value"][burned_mask]))
        w = self.weights
        J = (
            float(w["burned_ha"]) * burned_ha
            + float(w["assets_lost"]) * assets_lost
            + float(w["water_units"]) * float(state.water_used)
            + float(w["line_cells"]) * float(state.line_cells)
            + float(w["travel_km"]) * float(state.travel_km)
        )
        # run_hash = sha256 of little-endian bytes of state_t then arrival_min (CONTRACT_v0.1.md §8)
        state_t = np.stack(state.history_states, axis=0).astype("<i1") if state.history_states else state.state[None].astype("<i1")
        arr_le = state.arrival_min.astype("<f4")
        h = hashlib.sha256()
        h.update(state_t.tobytes(order="C"))
        h.update(arr_le.tobytes(order="C"))
        metrics = {
            "burned_ha": round(burned_ha, 6),
            "t_contain_min": round(float(state.t_contain_min), 4) if state.t_contain_min is not None else None,
            "water_units": round(float(state.water_used), 4),
            "line_cells": int(state.line_cells),
            "travel_km": round(float(state.travel_km), 4),
            "assets_lost": round(assets_lost, 6),
            "J": round(J, 6),
            "run_hash": h.hexdigest(),
        }
        errs = validate_metrics(metrics)
        if errs:
            raise ValueError("Engine metrics failed contract validation: " + "; ".join(errs))
        return metrics

    def rollout_policy(self, policy_fn, max_steps: int | None = None) -> tuple[StubState, dict[str, Any]]:
        st = self.init_state()
        steps = self.horizon if max_steps is None else min(int(max_steps), self.horizon)
        for _ in range(steps):
            acts = policy_fn(self, st)
            st, _ = self.step(st, acts, record_history=True)
        return st, self.compute_metrics(st)
