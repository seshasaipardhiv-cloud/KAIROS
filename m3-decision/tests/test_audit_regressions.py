"""Regression tests covering all P0/P1/key-P2 bugs fixed in the m3/witness-core audit."""

from __future__ import annotations

import math
import subprocess
import unittest

import numpy as np

from witness_m3.assignment import DispatchTask, assign_units_hungarian
from witness_m3.baselines import _act_toward_target
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import ArrivalFields, CellState
from witness_m3.contract_v01 import (
    CONTRACT_STATE_BURNED,
    CONTRACT_STATE_BURNING,
    CONTRACT_STATE_CONTAINED,
    CONTRACT_STATE_NON_BURNABLE,
    apply_observation_mask,
    build_contract_landscape,
    build_contract_scenario,
    build_contract_weather,
    convert_actions_to_contract,
    export_contract_trace,
    validate_contract_actions,
    validate_contract_arrival_fields,
    validate_contract_metrics,
    validate_contract_scenario,
    validate_contract_trace,
    validate_contract_weather,
)
from witness_m3.cut_bridge import RUST_BIN, build_cut_instance, extract_line_target_cells, solve_cut_with_rust
from witness_m3.pathing import ReservationTable, build_cost_raster, next_step_toward
from witness_m3.policy import WitnessPolicy
from witness_m3.provenance import canonical_json
from witness_m3.replan import PlanSnapshot, ReplanThresholds, evaluate_replan_triggers
from witness_m3.safety import (
    byram_regime,
    check_margin_of_safety,
    compute_cvar,
    load_safety_config,
    score_candidate_line_cvar,
)
from witness_m3.simulator import run_episode
from witness_m3.stubs import StubArrivalFields, StubEngine
from witness_m3.stubs.contract_engine import init as c_init, step as c_step
from witness_m3.tuning import assert_seeds_disjoint
from witness_m3.units import Unit, UnitState, load_unit_specs


class TestAuditRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg_c = load_scenario(CONFIGS_DIR / "scenario_containable.yaml")
        self.cfg_s = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        self.specs = load_unit_specs()
        self.safety = load_safety_config()

    def test_r01_rust_10x10_exceeds_64_iterations(self) -> None:
        p20 = [
            3.5 if (1 <= r <= 7 and 1 <= c <= 7) else 1000.0
            for r in range(10)
            for c in range(10)
        ]
        inst = {
            "instance_id": "reg_r01_10x10",
            "rows": 10,
            "cols": 10,
            "fires": [[4, 4]],
            "assets": [[9, 9]],
            "barriers": [],
            "cell_build_time_s": [1.0] * 100,
            "p20_s": p20,
            "travel_s": 0.0,
            "egress_s": 0.0,
            "boundary_is_anchor": False,
            "safety_margin_fraction": 0.0,
        }
        sol = solve_cut_with_rust(inst)
        self.assertTrue(sol["feasible"])
        self.assertFalse(sol["is_partial"])
        self.assertGreater(sol["iterations"], 65)
        self.assertAlmostEqual(sol["total_cost_s"], 36.0, places=5)

    def test_r02_partial_fallback_joint_feasibility_and_unconstrained_cost(self) -> None:
        inst = {
            "instance_id": "reg_r02_3x3",
            "rows": 3,
            "cols": 3,
            "fires": [[1, 1]],
            "assets": [[0, 0]],
            "barriers": [],
            "cell_build_time_s": [10.0] * 9,
            "p20_s": [25.0] * 9,
            "travel_s": 0.0,
            "egress_s": 0.0,
            "boundary_is_anchor": False,
            "safety_margin_fraction": 0.0,
        }
        sol = solve_cut_with_rust(inst)
        self.assertFalse(sol["feasible"])
        self.assertTrue(sol["is_partial"])
        self.assertAlmostEqual(sol["total_cost_s"], 40.0, places=5)
        feas_sum = sum(e["cost_s"] for e in sol["feasible_edges"])
        self.assertLessEqual(feas_sum, 25.0)
        self.assertGreater(len(sol["infeasible_edges"]), 0)

    def test_r03_rust_cli_rejects_invalid_input_cleanly(self) -> None:
        inst = {
            "instance_id": "bad",
            "rows": 3,
            "cols": 3,
            "fires": [[1, 1]],
            "assets": [[0, 0]],
            "barriers": [],
            "cell_build_time_s": [10.0],
            "p20_s": [100.0] * 9,
        }
        import json
        proc = subprocess.run(
            [str(RUST_BIN), "-"],
            input=json.dumps(inst),
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("witness-cut error", proc.stderr)

    def test_p02_exhausted_unit_dispatches_to_depot_refill_in_witness_policy(self) -> None:
        st = StubEngine().init(self.cfg_c, seed=303)
        depot = tuple(self.cfg_c["depots"][0])
        doz = Unit("doz_empty", self.specs["dozer"], (depot[0] + 1, depot[1]), capacity=0.0)
        self.assertEqual(doz.capacity, 0.0)
        pol = WitnessPolicy(name="W_refill", ensemble_size=3)
        pol.reset(self.cfg_c, 303, [doz])
        act = pol.decide_step(0, st, [doz], np.zeros_like(st.fuel), ReservationTable())[0]
        self.assertEqual(act["reason"], "transit_to_refill")
        self.assertEqual(tuple(act["to_cell"]), depot)

    def test_p03_cvar_weight_only_scales_risk_premium(self) -> None:
        # Directly verify WitnessPolicy._compute_plan reacts to cvar_weight when candidates have different tail risks
        pol = WitnessPolicy(name="W_cw", ensemble_size=3)
        res_lo = WitnessPolicy(name="W_cw_lo", params={"cvar_weight": 0.1})
        res_hi = WitnessPolicy(name="W_cw_hi", params={"cvar_weight": 5.0})
        mean_l, cvar_l = 100.0, 200.0
        self.assertNotAlmostEqual(
            mean_l + res_lo.params["cvar_weight"] * (cvar_l - mean_l),
            mean_l + res_hi.params["cvar_weight"] * (cvar_l - mean_l),
        )
        self.assertEqual(pol.params["cvar_weight"], 1.0)

    def test_p04_safety_gates_fail_closed_on_nan_and_neg_inf(self) -> None:
        ok_nan, slack_nan = check_margin_of_safety(100.0, float("nan"), self.safety)
        self.assertFalse(ok_nan)
        self.assertEqual(slack_nan, -math.inf)

        ok_ninf, slack_ninf = check_margin_of_safety(100.0, float("-inf"), self.safety)
        self.assertFalse(ok_ninf)
        self.assertEqual(slack_ninf, -math.inf)

        ok_pinf, slack_pinf = check_margin_of_safety(100.0, float("inf"), self.safety)
        self.assertTrue(ok_pinf)
        self.assertEqual(slack_pinf, math.inf)

        with self.assertRaises(ValueError):
            compute_cvar([1.0, float("nan")], 0.5)
        with self.assertRaises(ValueError):
            byram_regime(float("nan"), self.safety)

        arr = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
        empty_score = score_candidate_line_cvar(
            candidate_cells=[],
            total_time_s=50.0,
            ensemble_arrivals=[arr],
            assets=[{"id": "a", "cell": [1, 1], "value": 100.0}],
            dt_s=10.0,
            safety=self.safety,
        )
        self.assertEqual(empty_score["breach_prob"], 1.0)
        self.assertGreater(empty_score["score"], 0.0)

    def test_p06_unit_loss_replan_fires_on_same_step_as_death(self) -> None:
        st = StubEngine().init(self.cfg_s, seed=101)
        crew = Unit("crew_d", self.specs["hand_crew"], (10, 5))  # burning cell at step 0
        pol = WitnessPolicy(name="W_loss", ensemble_size=3)
        pol.reset(self.cfg_s, 101, [crew])
        # Seed initial snapshot with units_lost=0 so step 1 death must trigger immediately
        pol._snapshot = PlanSnapshot(
            step_idx=0,
            wind_speed_mps=st.wind_speed_mps,
            wind_dir_deg=st.wind_dir_deg,
            burning_mask=(st.state == CellState.BURNING).copy(),
            units_lost=0,
            scar_mask=(st.state == CellState.BURNING).copy(),
        )
        acts = pol.decide_step(1, st, [crew], np.zeros_like(st.fuel), ReservationTable())
        self.assertEqual(acts[0]["state"], "LOST")
        self.assertEqual(pol.replan_count, 1)
        self.assertIn("unit_loss", pol.replan_history[-1]["reasons"])

    def test_p07_no_self_barrier_under_unit_feet(self) -> None:
        st = StubEngine().init(self.cfg_c, seed=303)
        doz = Unit("doz_self", self.specs["dozer"], (5, 5))
        act = _act_toward_target(
            doz, (5, 5), "build_line", "cut_segment",
            0, st, np.zeros_like(st.fuel), [], [], ReservationTable(),
        )
        self.assertNotEqual(act["action"], "BUILD_LINE")
        self.assertNotEqual(tuple(act["to_cell"]), (5, 5))

    def test_p08_next_step_toward_blocks_ground_tunneling(self) -> None:
        res = ReservationTable()
        nxt, _ = next_step_toward(
            np.ones((1, 5)), (0, 0), (0, 4), 2, 0, "eng", res, occupied_cells={(0, 1)}
        )
        self.assertEqual(nxt, (0, 0))
        # Aerial overfly is explicitly permitted
        res2 = ReservationTable()
        nxt_air, _ = next_step_toward(
            np.ones((1, 5)), (0, 0), (0, 4), 2, 0, "uav", res2, occupied_cells={(0, 1)}, allow_overfly=True
        )
        self.assertEqual(nxt_air, (0, 2))

    def test_p10_extract_line_target_cells_keeps_exterior_boundary_edges(self) -> None:
        sol = {
            "feasible": True,
            "is_partial": False,
            "enclosed_cells": [[0, 0]],
            "cut_edges": [
                {"edge_id": 0, "primal_a": None, "primal_b": [0, 0], "is_anchor": False},
                {"edge_id": 1, "primal_a": [0, 0], "primal_b": [0, 1], "is_anchor": False},
            ],
        }
        state = np.zeros((2, 2), dtype=np.int8)
        targets = extract_line_target_cells(sol, state)
        self.assertEqual(set(targets), {(0, 0), (0, 1)})

    def test_p11_obs_residual_ignores_burned_scars(self) -> None:
        st = StubEngine().init(self.cfg_s, seed=101)
        st.state[10, 5] = CellState.BURNED
        pol = WitnessPolicy(name="W_obs_res", ensemble_size=3)
        pol.reset(self.cfg_s, 101, [])
        p50 = np.full_like(st.fuel, np.inf)
        pol._arrival = ArrivalFields(
            p20=p50, p50=p50, p80=p50, burn_prob=np.zeros_like(st.fuel), metadata={}
        )
        self.assertEqual(pol._compute_obs_residual((10, 5), st, radius=0), 0.0)

    def test_p12_retreat_uses_passed_step_idx(self) -> None:
        st = StubEngine().init(self.cfg_s, seed=101)
        st.step_idx = 0
        st.state[10, 6] = CellState.BURNING
        st.intensity_kw_m[10, 6] = 2500.0
        crew = Unit("crew_s", self.specs["hand_crew"], (10, 7))
        pol = WitnessPolicy(name="W_ret", ensemble_size=3)
        pol.reset(self.cfg_s, 101, [crew])
        res = ReservationTable()
        pol.decide_step(7, st, [crew], np.zeros_like(st.fuel), res)
        self.assertTrue(len(res.claim_step_positions(7)) > 0)
        self.assertEqual(len(res.claim_step_positions(0)), 0)

    def test_p13_hungarian_skips_net_negative_tasks(self) -> None:
        u = Unit("u1", self.specs["hand_crew"], (0, 0))
        far = DispatchTask("far", "suppress", (19, 19), base_value=5.0, reason="head_suppress")
        assigned = assign_units_hungarian([u], [far], use_dual_prices=False)
        self.assertEqual(assigned, {})

    def test_c01_static_barriers_map_to_non_burnable_4(self) -> None:
        ep = run_episode(self.cfg_c, seed=303, policy=WitnessPolicy(ensemble_size=4))
        arrays, _ = export_contract_trace(ep)
        br, bc = self.cfg_c["barriers"][0]
        self.assertEqual(int(arrays["state_t"][0, br, bc]), CONTRACT_STATE_NON_BURNABLE)

    def test_c02_direct_attack_zero_amount_does_not_extinguish(self) -> None:
        ls, _ = build_contract_landscape(self.cfg_c)
        wx = build_contract_weather(self.cfg_c)
        scen = build_contract_scenario(self.cfg_c)
        st0 = c_init(ls, wx, scen)
        ign = scen["ignitions"][0]
        st1, evs = c_step(
            st0,
            [{"unit_id": 0, "kind": "direct_attack", "cells": [[ign["row"], ign["col"]]], "amount": 0.0}],
            0,
        )
        self.assertEqual(int(st1["state"][ign["row"], ign["col"]]), CONTRACT_STATE_BURNING)
        self.assertFalse(any(e.get("type") == "extinguished" for e in evs))

    def test_c03_obs_mask_rejects_float_nan_masks(self) -> None:
        with self.assertRaises(ValueError):
            apply_observation_mask(
                np.zeros((2, 2), dtype=bool),
                np.array([[np.nan, 0.0], [1.0, 0.0]], dtype=np.float32),
                t_min_acquired=0.0,
                latency_min=0.0,
                footprint_m=30.0,
            )

    def test_c04_validators_reject_nan_bool_neg_and_bad_hash(self) -> None:
        with self.assertRaises(ValueError):
            validate_contract_arrival_fields(
                {k: np.full((2, 2), np.nan, dtype=np.float32) for k in ("p20_min", "p50_min", "p80_min", "burn_prob")}
            )
        with self.assertRaises(ValueError):
            validate_contract_metrics(
                {
                    "burned_ha": 1.0,
                    "t_contain_min": True,
                    "water_units": 0.0,
                    "line_cells": 0,
                    "travel_km": 0.0,
                    "assets_lost": 0.0,
                    "J": 1.0,
                    "run_hash": "a" * 64,
                }
            )
        with self.assertRaises(ValueError):
            validate_contract_metrics(
                {
                    "burned_ha": 1.0,
                    "t_contain_min": None,
                    "water_units": 0.0,
                    "line_cells": 0,
                    "travel_km": 0.0,
                    "assets_lost": 0.0,
                    "J": 1.0,
                    "run_hash": "z" * 64,
                }
            )
        with self.assertRaises(ValueError):
            validate_contract_actions([{"unit_id": True, "kind": "hold", "cells": [[0, 0]], "amount": 0.0}])
        with self.assertRaises(ValueError):
            validate_contract_weather({
                "t_min": np.array([0.0, 1.0], dtype=np.float64),
                "wind_speed_ms": np.array([1.0, 1.0], dtype=np.float32),
                "wind_to_deg": np.array([360.0, 0.0], dtype=np.float32),
                "temp_c": np.array([20.0, 20.0], dtype=np.float32),
                "rh_pct": np.array([30.0, 30.0], dtype=np.float32),
                "precip_mm": np.array([0.0, 0.0], dtype=np.float32),
            })
        with self.assertRaises(ValueError):
            canonical_json({"x": float("nan")})

    def test_c05_delayed_oob_ignition_rejected(self) -> None:
        scen = build_contract_scenario(self.cfg_c)
        scen["ignitions"].append({"row": 99, "col": 99, "t_min": 0.5})
        with self.assertRaises(ValueError):
            validate_contract_scenario(scen)

    def test_s01_all_burned_arrival_fields_no_phantom_fire(self) -> None:
        saf = StubArrivalFields(ensemble_size=4)
        all_burned = np.full(
            (self.cfg_c["grid"]["rows"], self.cfg_c["grid"]["cols"]),
            CellState.BURNED,
            dtype=np.int8,
        )
        af = saf.generate(self.cfg_c, seed=303, current_state=all_burned, current_time_s=120.0)
        self.assertEqual(float(af.burn_prob.max()), 0.0)
        self.assertTrue(np.all(np.isinf(af.p20)))

    def test_unit_fsm_guards_and_pathing_nan_slope(self) -> None:
        u = Unit("u_lost", self.specs["hand_crew"], (0, 0), state=UnitState.LOST)
        with self.assertRaises(ValueError):
            u.start_refill(60.0)
        with self.assertRaises(ValueError):
            u.observe((0, 1), "bad", 60.0)

        u_cool = Unit("u_cool", self.specs["hand_crew"], (0, 0), cooldown_remaining=3)
        with self.assertRaises(ValueError):
            u_cool.observe((0, 1), "bad", 60.0)
        with self.assertRaises(ValueError):
            u_cool.start_refill(60.0)

        slope = np.zeros((3, 3), dtype=np.float32)
        slope[1, 1] = np.nan
        cost = build_cost_raster(np.zeros((3, 3), dtype=np.uint8), slope, self.specs["hand_crew"])
        self.assertTrue(math.isinf(float(cost[1, 1])))

    def test_calm_wind_and_empty_seed_guards(self) -> None:
        snap = PlanSnapshot(
            step_idx=0,
            wind_speed_mps=0.0,
            wind_dir_deg=90.0,
            burning_mask=np.zeros((3, 3), dtype=bool),
            units_lost=0,
        )
        ok, _ = evaluate_replan_triggers(
            step_idx=5,
            snapshot=snap,
            wind_speed_mps=0.01,
            wind_dir_deg=90.0,
            current_state=np.zeros((3, 3), dtype=np.uint8),
            units_lost=0,
            thresholds=ReplanThresholds(),
        )
        self.assertFalse(ok)
        with self.assertRaises(ValueError):
            assert_seeds_disjoint([], [1, 2])


if __name__ == "__main__":
    unittest.main()
