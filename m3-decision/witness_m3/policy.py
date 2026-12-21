"""S7: Full WITNESS dispatch policy integrating S4 planner, S6 CVaR/Byram, and S7 Hungarian/prices/observe/replan."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .assignment import DispatchTask, assign_units_hungarian, estimate_contention_prices
from .baselines import _BasePolicy, _act_toward_target, _build_pos_counts, _neighbors4, _pop_pos, _pre_tick_units
from .config import CONFIGS_DIR, load_yaml
from .contract import ArrivalFields, CellState
from .cut_bridge import RUST_BIN, build_cut_instance, extract_line_target_cells, solve_cut_with_rust
from .observe import rank_observe_cells
from .pathing import ReservationTable, build_cost_raster, next_step_toward
from .replan import PlanSnapshot, ReplanThresholds, evaluate_replan_triggers
from .safety import check_margin_of_safety, is_tactic_allowed, load_safety_config, score_candidate_line_cvar
from .stubs.arrival import StubArrivalFields
from .stubs.engine import EngineState
from .units import Unit, UnitState


def load_policy_config(path: str | Path | None = None) -> dict[str, Any]:
    yaml_path = Path(path) if path is not None else CONFIGS_DIR / "policy.yaml"
    return load_yaml(yaml_path)


def _local_fireline_intensity(intensity_kw_m: np.ndarray, cell: tuple[int, int]) -> float:
    """Maximum Byram intensity at `cell` or any 8-adjacent cell (checks fireline exposure)."""
    h, w = intensity_kw_m.shape
    r, c = cell
    r0, r1 = max(0, r - 1), min(h, r + 2)
    c0, c1 = max(0, c - 1), min(w, c + 2)
    return float(np.max(intensity_kw_m[r0:r1, c0:c1]))


class WitnessPolicy(_BasePolicy):
    """Configurable WITNESS policy with toggles: use_dual_prices, use_observe, use_cvar."""

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        name: str = "WITNESS_tuned",
        ensemble_size: int = 8,
    ) -> "WitnessPolicy":
        raw = load_yaml(path)
        toggles = raw.get("toggles", {})
        return cls(
            name=name,
            params=raw.get("params", {}),
            use_dual_prices=bool(toggles.get("use_dual_prices", True)),
            use_observe=bool(toggles.get("use_observe", True)),
            use_cvar=bool(toggles.get("use_cvar", True)),
            ensemble_size=ensemble_size,
        )

    def __init__(
        self,
        *,
        name: str = "WITNESS_v0",
        params: dict[str, float] | None = None,
        use_dual_prices: bool = True,
        use_observe: bool = True,
        use_cvar: bool = True,
        ensemble_size: int = 8,
        safety_path: str | Path | None = None,
        cell_shadow_prices: dict[tuple[int, int], float] | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        base = load_policy_config()
        merged_params = dict(base["params"])
        if params:
            merged_params.update({k: float(v) for k, v in params.items()})
        self.params = merged_params
        self.use_dual_prices = bool(use_dual_prices)
        self.use_observe = bool(use_observe)
        self.use_cvar = bool(use_cvar)
        self.ensemble_size = int(ensemble_size)
        self.safety = load_safety_config(safety_path)
        self.external_shadow_prices = cell_shadow_prices
        rt = base["replan_triggers"]
        self.replan_thresholds = ReplanThresholds(
            wind_shift_deg=float(rt["wind_shift_deg"]),
            wind_speed_change_frac=float(rt["wind_speed_change_frac"]),
            obs_residual_threshold=float(rt["obs_residual_threshold"]),
            cooldown_steps=max(0, int(round(self.params.get("replan_cooldown_steps", 2)))),
        )
        self._snapshot: PlanSnapshot | None = None
        self._arrival: ArrivalFields | None = None
        self._planned_line: list[tuple[int, int]] = []
        self._last_replan_reasons: list[str] = []
        self._obs_residual: float = 0.0
        self.replan_history: list[dict[str, Any]] = []

    def reset(self, config: dict[str, Any], seed: int, units: list[Unit]) -> None:
        super().reset(config, seed, units)
        self._snapshot = None
        self._arrival = None
        self._planned_line = []
        self._last_replan_reasons = []
        self._obs_residual = 0.0
        self.replan_history = []

    def _compute_plan(self, step_idx: int, st: EngineState, units: list[Unit] | None = None) -> None:
        dt_s = float(st.config["time"]["dt_s"])
        gen = StubArrivalFields(ensemble_size=self.ensemble_size)
        af = gen.generate(
            st.config,
            seed=self.seed + 1000 + step_idx,
            current_state=st.state,
            current_time_s=st.time_s,
            current_step_idx=step_idx,
            base_wind_speed_mps=st.wind_speed_mps,
            base_wind_dir_deg=st.wind_dir_deg,
        )
        self._arrival = af

        line_cells: list[tuple[int, int]] = []
        if RUST_BIN.is_file() and np.any(st.state == CellState.BURNING):
            # Convert absolute ArrivalFields consistently across p20/p50/p80/members to remaining time
            t_now = np.float32(st.time_s)
            def _to_rel(arr: np.ndarray) -> np.ndarray:
                return np.where(np.isfinite(arr), np.maximum(0.0, arr - t_now), np.inf).astype(np.float32)

            rel_members = [_to_rel(m) for m in af.members] if af.members else None
            af_rel = ArrivalFields(
                p20=_to_rel(af.p20),
                p50=_to_rel(af.p50),
                p80=_to_rel(af.p80),
                burn_prob=af.burn_prob,
                metadata=af.metadata,
                members=rel_members,
            )
            builders = [
                u for u in (units or [])
                if u.state != UnitState.LOST and u.spec.can_build_line and u.capacity >= 1.0
            ]
            n_builders = max(1, len(builders))
            cell_build_s = (
                min(float(u.spec.line_build_cost_s) for u in builders) if builders else dt_s
            )
            burning_pts = np.argwhere(st.state == CellState.BURNING)
            if builders and len(burning_pts) > 0:
                min_steps = min(
                    abs(u.cell[0] - int(b[0])) + abs(u.cell[1] - int(b[1]))
                    for u in builders
                    for b in burning_pts
                )
                fastest = max(1, max(u.spec.speed_cells_per_step for u in builders))
                travel_s = (max(0, min_steps - 1) / float(fastest)) * dt_s
            else:
                travel_s = dt_s
            margin_frac = min(0.95, max(0.0, float(self.params["safety_margin_fraction"])))
            inst = build_cut_instance(
                instance_id=f"plan_step_{step_idx}",
                state=st.state,
                arrival=af_rel,
                assets=st.config.get("assets", []),
                cell_build_time_s=cell_build_s,
                travel_s=travel_s,
                egress_s=dt_s,
                boundary_is_anchor=False,
                safety_margin_fraction=margin_frac,
            )
            sol = solve_cut_with_rust(inst)
            protected_assets = {
                (int(a["cell"][0]), int(a["cell"][1])) for a in st.config.get("assets", [])
            }
            cand_primary = extract_line_target_cells(sol, st.state, protected_assets=protected_assets)
            # Alternative candidate: tight unburned buffer ring around active burning cells
            cand_ring = [c for c in self._fallback_ring(st.state) if c not in protected_assets]
            candidates = [c for c in (cand_primary, cand_ring) if c]
            if candidates and rel_members:
                cw = float(self.params["cvar_weight"])
                scored = []
                for cand in candidates:
                    est_rel_time = travel_s + cell_build_s * max(1, math.ceil(len(cand) / float(n_builders)))
                    res = score_candidate_line_cvar(
                        candidate_cells=cand,
                        total_time_s=est_rel_time,
                        ensemble_arrivals=rel_members,
                        assets=st.config.get("assets", []),
                        dt_s=dt_s,
                        safety=self.safety,
                        use_cvar=self.use_cvar,
                    )
                    # Apply cvar_weight strictly to the tail-risk premium (cvar - mean)
                    if self.use_cvar:
                        combined = res["mean_loss"] + cw * (res["cvar_loss"] - res["mean_loss"])
                    else:
                        combined = res["mean_loss"]
                    scored.append((combined, cand))
                scored.sort(key=lambda x: x[0])
                line_cells = scored[0][1]
            elif cand_primary:
                line_cells = cand_primary
        else:
            line_cells = self._fallback_ring(st.state)

        self._planned_line = line_cells
        self._obs_residual = 0.0

    @staticmethod
    def _fallback_ring(state: np.ndarray) -> list[tuple[int, int]]:
        h, w = state.shape
        ring: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for r, c in np.argwhere(state == CellState.BURNING):
            for nb in _neighbors4((int(r), int(c)), h, w):
                if nb not in seen and state[nb[0], nb[1]] == CellState.UNBURNED:
                    seen.add(nb)
                    ring.append(nb)
        return ring

    def _compute_obs_residual(self, target: tuple[int, int], st: EngineState, radius: int) -> float:
        if self._arrival is None:
            return 0.0
        h, w = st.state.shape
        tr, tc = target
        checked = 0
        disagree = 0
        for r in range(max(0, tr - radius), min(h, tr + radius + 1)):
            for c in range(max(0, tc - radius), min(w, tc + radius + 1)):
                # Skip already-BURNED scars and BARRIER cells (built lines/terrain barriers explain non-burning)
                if st.state[r, c] in (CellState.BURNED, CellState.BARRIER):
                    continue
                checked += 1
                pred_burning = float(self._arrival.p50[r, c]) <= st.time_s
                actual_burning = st.state[r, c] == CellState.BURNING
                if pred_burning != actual_burning:
                    disagree += 1
        return float(disagree / max(1, checked))

    def decide_step(
        self,
        step_idx: int,
        engine_state: EngineState,
        units: list[Unit],
        slope_deg: np.ndarray,
        reservations: ReservationTable,
    ) -> list[dict[str, Any]]:
        dt_s = float(engine_state.config["time"]["dt_s"])
        horizon_s = float(engine_state.config["time"]["horizon_steps"]) * dt_s

        # Advance passive status FIRST (LOST, COOLDOWN, REFILLING) so unit_loss replans fire immediately on the death tick
        actions_map, active_units, _ = _pre_tick_units(step_idx, units, engine_state, reservations)
        # Track active positions as a multiset so duplicate start cells never erase another unit's occupancy
        pos_counts = _build_pos_counts(active_units)

        units_lost = sum(1 for u in units if u.state == UnitState.LOST)
        should_replan, reasons = evaluate_replan_triggers(
            step_idx=step_idx,
            snapshot=self._snapshot,
            wind_speed_mps=engine_state.wind_speed_mps,
            wind_dir_deg=engine_state.wind_dir_deg,
            current_state=engine_state.state,
            units_lost=units_lost,
            obs_residual=self._obs_residual,
            thresholds=self.replan_thresholds,
        )
        if should_replan:
            self._compute_plan(step_idx, engine_state, units=units)
            if self._snapshot is not None:
                self.replan_count += 1
            self._last_replan_reasons = reasons
            self.replan_history.append({"step": step_idx, "reasons": reasons})
            self._snapshot = PlanSnapshot(
                step_idx=step_idx,
                wind_speed_mps=engine_state.wind_speed_mps,
                wind_dir_deg=engine_state.wind_dir_deg,
                burning_mask=(engine_state.state == CellState.BURNING).copy(),
                units_lost=units_lost,
                scar_mask=((engine_state.state == CellState.BURNING) | (engine_state.state == CellState.BURNED)).copy(),
            )

        # 0. Tactical safety WITHDRAW for ground units facing imminent arrival (p20 via safety.py) or extreme Byram intensity
        still_active: list[Unit] = []
        margin_frac = min(0.95, max(0.0, float(self.params.get("safety_margin_fraction", self.safety.margin_fraction))))
        byram_buf = max(0.0, float(self.params.get("byram_buffer_fraction", 0.05)))
        for u in active_units:
            if u.spec.is_aerial:
                still_active.append(u)
                continue
            local_i = _local_fireline_intensity(engine_state.intensity_kw_m, u.cell)
            extreme = not is_tactic_allowed("BUILD_LINE", local_i, self.safety, buffer_fraction=byram_buf)
            adj_burning = any(
                engine_state.state[nr, nc] == CellState.BURNING
                for nr, nc in _neighbors4(u.cell, engine_state.state.shape[0], engine_state.state.shape[1])
            )
            imminent_p20 = False
            if self._arrival is not None:
                p20_here = float(self._arrival.p20[u.cell[0], u.cell[1]])
                p20_rem = p20_here - engine_state.time_s if math.isfinite(p20_here) else p20_here
                ok_margin, _ = check_margin_of_safety(dt_s, p20_rem, self.safety, override_fraction=margin_frac)
                if not ok_margin:
                    imminent_p20 = True
            # Retreat if extreme Byram forbids line building, OR adjacent fire threatens an out-of-capacity unit,
            # OR margin-of-safety fails against p20 near active fire.
            need_withdraw = extreme or (adj_burning and u.capacity < 1.0) or (imminent_p20 and adj_burning)
            if not need_withdraw:
                still_active.append(u)
                continue

            _pop_pos(pos_counts, u.cell)
            retreat_cell = self._choose_retreat_cell(u, step_idx, engine_state, slope_deg, reservations, set(pos_counts))
            reason = "withdraw_extreme_byram" if extreme else ("withdraw_p20_imminent" if imminent_p20 else "withdraw_empty_near_fire")
            actions_map[u.unit_id] = u.withdraw(retreat_cell, reason, dt_s)
        active_units = still_active

        # 0b. Dispatch exhausted ground fire-fighting units directly to nearest depot to refill
        ready_units: list[Unit] = []
        for u in active_units:
            if (
                u.capacity < 1.0
                and (u.spec.can_suppress or u.spec.can_build_line)
                and self.depots
            ):
                _pop_pos(pos_counts, u.cell)
                actions_map[u.unit_id] = _act_toward_target(
                    u,
                    u.cell,
                    "refill",
                    "exhausted_refill",
                    step_idx,
                    engine_state,
                    slope_deg,
                    self.roads,
                    self.depots,
                    reservations,
                    occupied_others=set(pos_counts),
                )
            else:
                ready_units.append(u)
        active_units = ready_units

        tasks: list[DispatchTask] = []
        burning = [tuple(map(int, p)) for p in np.argwhere(engine_state.state == CellState.BURNING)]
        rad = math.radians(engine_state.wind_dir_deg)
        wx, wy = math.sin(rad), -math.cos(rad)

        # 1. Planned containment-line cells (filtered by Byram gate AND check_margin_of_safety on p20)
        for idx, cell in enumerate(self._planned_line):
            if engine_state.state[cell[0], cell[1]] != CellState.UNBURNED:
                continue
            local_i = _local_fireline_intensity(engine_state.intensity_kw_m, cell)
            if not is_tactic_allowed("BUILD_LINE", local_i, self.safety, buffer_fraction=byram_buf):
                continue
            if self._arrival is not None:
                p20_cell = float(self._arrival.p20[cell[0], cell[1]])
                p20_rem = p20_cell - engine_state.time_s if math.isfinite(p20_cell) else p20_cell
                ok_margin, _ = check_margin_of_safety(dt_s, p20_rem, self.safety, override_fraction=margin_frac)
                if not ok_margin:
                    continue
            # Prioritize segments closest to assets or downwind
            asset_boost = 0.0
            for a in self.config.get("assets", []):
                d = abs(cell[0] - a["cell"][0]) + abs(cell[1] - a["cell"][1])
                asset_boost = max(asset_boost, float(a["value"]) / (1.0 + d))
            tasks.append(
                DispatchTask(
                    task_id=f"cut_{idx}",
                    mode="build_line",
                    target=cell,
                    base_value=10.0 + 0.1 * asset_boost,
                    reason="cut_segment",
                )
            )

        # 2. Direct/flank suppression tasks ranked downwind/head-first (never blindly slicing [:12])
        if burning:
            cr = sum(b[0] for b in burning) / len(burning)
            cc = sum(b[1] for b in burning) / len(burning)
            ranked_burning = sorted(
                burning,
                key=lambda b: -((b[0] - cr) * wy + (b[1] - cc) * wx),
            )
            for idx, b in enumerate(ranked_burning[:24]):
                local_i = _local_fireline_intensity(engine_state.intensity_kw_m, b)
                if not is_tactic_allowed("SUPPRESS", local_i, self.safety, buffer_fraction=byram_buf):
                    continue
                proj = (b[0] - cr) * wy + (b[1] - cc) * wx
                tasks.append(
                    DispatchTask(
                        task_id=f"sup_{idx}",
                        mode="suppress",
                        target=b,
                        base_value=6.0 + max(0.0, proj),
                        reason="head_suppress",
                    )
                )

        # 3. Optional 'observe' actions valued by EVOI expected decision-regret reduction
        if self.use_observe and self._arrival is not None and self._arrival.members and active_units:
            can_obs = any(u.spec.can_observe for u in active_units)
            if can_obs:
                ring_cells = self._fallback_ring(engine_state.state)
                planned_unburned = [c for c in self._planned_line if engine_state.state[c[0], c[1]] == CellState.UNBURNED]
                obs_candidates = list(dict.fromkeys(planned_unburned[:6] + ring_cells[:6]))[:8]
                # Compare genuinely distinct deduplicated tactical lines (8-connected asset buffer)
                asset_buffer_set: dict[tuple[int, int], None] = {}
                h_g, w_g = engine_state.state.shape
                for a in self.config.get("assets", []):
                    ar, ac = int(a["cell"][0]), int(a["cell"][1])
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = ar + dr, ac + dc
                            if 0 <= nr < h_g and 0 <= nc < w_g and engine_state.state[nr, nc] == CellState.UNBURNED:
                                asset_buffer_set[(nr, nc)] = None
                asset_buffer = list(asset_buffer_set)
                alt_lines = [ln for ln in (planned_unburned, ring_cells, asset_buffer) if ln]
                if obs_candidates and len(alt_lines) >= 2:
                    est_horizon = engine_state.time_s + dt_s * max(2, len(planned_unburned) or 4)
                    ranked = rank_observe_cells(
                        candidate_cells=obs_candidates,
                        candidate_action_cells=alt_lines,
                        ensemble_arrivals=self._arrival.members,
                        assets=self.config.get("assets", []),
                        total_time_s=min(horizon_s, est_horizon),
                        horizon_s=horizon_s,
                        asset_loss_weight=self.safety.asset_loss_weight,
                        current_time_s=engine_state.time_s,
                    )
                    thresh = float(self.params.get("observe_regret_threshold", 0.15))
                    for cell, evoi in ranked[:2]:
                        if evoi >= thresh:
                            tasks.append(
                                DispatchTask(
                                    task_id=f"obs_{cell[0]}_{cell[1]}",
                                    mode="observe",
                                    target=cell,
                                    base_value=8.0 + 10.0 * evoi,
                                    reason="regret_observe",
                                )
                            )

        # Shadow prices (positive value bonuses) vs local contention penalties (discourage clustering)
        if self.external_shadow_prices is not None:
            value_prices = self.external_shadow_prices
            contention_pens: dict[tuple[int, int], float] | None = None
        else:
            value_prices = None
            contention_pens = estimate_contention_prices(tasks)

        # Build terrain-aware Dijkstra cost rasters so unreachable targets are never assigned
        cost_rasters = {
            u.unit_id: build_cost_raster(
                engine_state.state, slope_deg, u.spec, roads=self.roads, avoid_burning=True
            )
            for u in active_units
        }

        assigned = assign_units_hungarian(
            active_units,
            tasks,
            use_dual_prices=self.use_dual_prices,
            dual_price_weight=float(self.params.get("dual_price_weight", 0.5)),
            cell_shadow_prices=value_prices,
            contention_penalties=contention_pens,
            cost_rasters=cost_rasters,
            head_attack_bias=float(self.params.get("head_attack_bias", 1.5)),
            asset_priority_weight=float(self.params.get("asset_priority_weight", 2.0)),
        )

        for u in active_units:
            _pop_pos(pos_counts, u.cell)
            task = assigned.get(u.unit_id)
            if task is None:
                reservations.reserve(step_idx, u.cell, u.unit_id)
                actions_map[u.unit_id] = u.idle("witness_no_task", dt_s)
                continue
            if task.mode == "observe":
                dist_obs = abs(u.cell[0] - task.target[0]) + abs(u.cell[1] - task.target[1])
                if dist_obs <= u.spec.observe_radius_cells:
                    reservations.reserve(step_idx, u.cell, u.unit_id)
                    act = u.observe(task.target, task.reason, dt_s)
                    self._obs_residual = max(
                        self._obs_residual,
                        self._compute_obs_residual(task.target, engine_state, u.spec.observe_radius_cells),
                    )
                    actions_map[u.unit_id] = act
                else:
                    # Transit into sensor range before executing OBSERVE (no map-wide teleport sensing)
                    actions_map[u.unit_id] = _act_toward_target(
                        u,
                        task.target,
                        "observe",
                        "transit_to_observe",
                        step_idx,
                        engine_state,
                        slope_deg,
                        self.roads,
                        self.depots,
                        reservations,
                        occupied_others=set(pos_counts),
                    )
            else:
                actions_map[u.unit_id] = _act_toward_target(
                    u,
                    task.target,
                    task.mode,
                    task.reason,
                    step_idx,
                    engine_state,
                    slope_deg,
                    self.roads,
                    self.depots,
                    reservations,
                    occupied_others=set(pos_counts),
                )

        return [actions_map[u.unit_id] for u in units]

    def _choose_retreat_cell(
        self,
        u: Unit,
        step_idx: int,
        st: EngineState,
        slope_deg: np.ndarray,
        reservations: ReservationTable,
        occupied_others: set[tuple[int, int]],
    ) -> tuple[int, int]:
        """Move ground unit away from burning cells toward highest-p20 / safest reachable neighbor."""
        h, w = st.state.shape
        cost = build_cost_raster(st.state, slope_deg, u.spec, roads=self.roads, avoid_burning=True)
        burning = np.argwhere(st.state == CellState.BURNING)
        cur_min_fire_dist = (
            float(min(abs(u.cell[0] - int(b[0])) + abs(u.cell[1] - int(b[1])) for b in burning))
            if len(burning) > 0
            else 1e6
        )
        candidates = [
            nb for nb in _neighbors4(u.cell, h, w)
            if math.isfinite(float(cost[nb[0], nb[1]]))
            and nb not in occupied_others
            and reservations.is_available(step_idx, nb, u.unit_id)
        ]
        # Only retreat toward nearest depot if that step strictly does NOT move closer to active fire
        if self.depots:
            depot = min(self.depots, key=lambda d: abs(d[0] - u.cell[0]) + abs(d[1] - u.cell[1]))
            if depot != u.cell and math.isfinite(float(cost[depot[0], depot[1]])):
                # Preview next step safely without mutating reservations yet
                tmp_res = ReservationTable()
                preview, _ = next_step_toward(
                    cost, u.cell, depot, u.spec.speed_cells_per_step,
                    step_idx, u.unit_id, tmp_res, occupied_cells=occupied_others,
                )
                prev_fire_dist = (
                    float(min(abs(preview[0] - int(b[0])) + abs(preview[1] - int(b[1])) for b in burning))
                    if len(burning) > 0
                    else 1e6
                )
                if (
                    preview != u.cell
                    and prev_fire_dist > cur_min_fire_dist
                    and reservations.reserve(step_idx, preview, u.unit_id)
                ):
                    return preview
        if not candidates:
            reservations.reserve(step_idx, u.cell, u.unit_id)
            return u.cell

        def _safety_score(cell: tuple[int, int]) -> tuple[float, float]:
            p20_val = float(self._arrival.p20[cell[0], cell[1]]) if self._arrival is not None else 0.0
            p20_score = 1e9 if not math.isfinite(p20_val) else p20_val
            min_fire_dist = (
                float(min(abs(cell[0] - int(b[0])) + abs(cell[1] - int(b[1])) for b in burning))
                if len(burning) > 0
                else 1e6
            )
            return (min_fire_dist, p20_score)

        best = max(candidates, key=_safety_score)
        if reservations.reserve(step_idx, best, u.unit_id):
            return best
        reservations.reserve(step_idx, u.cell, u.unit_id)
        return u.cell
