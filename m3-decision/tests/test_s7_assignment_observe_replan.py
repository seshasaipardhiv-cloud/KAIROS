import unittest

import numpy as np

from witness_m3.assignment import DispatchTask, assign_units_hungarian
from witness_m3.config import CONFIGS_DIR, load_scenario
from witness_m3.contract import CellState
from witness_m3.observe import estimate_observe_regret_reduction
from witness_m3.policy import WitnessPolicy
from witness_m3.replan import PlanSnapshot, ReplanThresholds, evaluate_replan_triggers
from witness_m3.simulator import run_episode
from witness_m3.units import Unit, load_unit_specs


class TestS7AssignmentObserveReplan(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        self.specs = load_unit_specs()

    def test_hungarian_assignment_respects_dual_prices(self) -> None:
        u1 = Unit("u1", self.specs["hand_crew"], (0, 0))
        u2 = Unit("u2", self.specs["hand_crew"], (0, 5))
        t_low = DispatchTask("t1", "build_line", (0, 1), base_value=1.0, reason="cut_segment")
        t_high = DispatchTask("t2", "build_line", (0, 4), base_value=1.0, reason="cut_segment")
        assigned = assign_units_hungarian(
            [u1, u2],
            [t_low, t_high],
            use_dual_prices=True,
            dual_price_weight=1.0,
            cell_shadow_prices={(0, 4): 20.0},
        )
        self.assertEqual(set(assigned.keys()), {"u1", "u2"})
        self.assertEqual(assigned["u2"].task_id, "t2")

    def test_observe_evoi_nonnegative_and_positive_when_informative(self) -> None:
        # Action 0 beats Action 1 on members 0,1; Action 1 beats Action 0 on members 2,3.
        # Cell (0,0) separates early arrival {0,1} from late {2,3} => positive regret reduction!
        loss_mat = np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 0.0, 0.0]])
        arrs = [
            np.array([[10.0]]),
            np.array([[10.0]]),
            np.array([[np.inf]]),
            np.array([[np.inf]]),
        ]
        evoi = estimate_observe_regret_reduction(
            cell=(0, 0), loss_matrix=loss_mat, ensemble_arrivals=arrs, horizon_s=100.0
        )
        self.assertAlmostEqual(evoi, 5.0, places=6)

        # Uninformative cell gives 0 regret reduction
        same_arrs = [np.array([[10.0]]) for _ in range(4)]
        evoi0 = estimate_observe_regret_reduction(
            cell=(0, 0), loss_matrix=loss_mat, ensemble_arrivals=same_arrs, horizon_s=100.0
        )
        self.assertAlmostEqual(evoi0, 0.0, places=6)

    def test_replan_triggers_cover_all_five_conditions(self) -> None:
        mask = np.zeros((6, 6), dtype=bool)
        mask[2, 2] = True
        snap = PlanSnapshot(step_idx=0, wind_speed_mps=4.0, wind_dir_deg=90.0, burning_mask=mask, units_lost=0)
        th = ReplanThresholds(wind_shift_deg=30.0, wind_speed_change_frac=0.30, obs_residual_threshold=0.15, cooldown_steps=2)
        state = np.full((6, 6), CellState.UNBURNED, dtype=np.uint8)
        state[2, 2] = CellState.BURNING

        # Wind shift > 30 deg
        ok, reasons = evaluate_replan_triggers(
            step_idx=3, snapshot=snap, wind_speed_mps=4.0, wind_dir_deg=135.0, current_state=state, units_lost=0, thresholds=th
        )
        self.assertTrue(ok)
        self.assertIn("wind_shift_gt_30deg", reasons)

        # Wind speed > 30%
        ok, reasons = evaluate_replan_triggers(
            step_idx=3, snapshot=snap, wind_speed_mps=6.0, wind_dir_deg=90.0, current_state=state, units_lost=0, thresholds=th
        )
        self.assertTrue(ok)
        self.assertIn("wind_speed_change_gt_30pct", reasons)

        # New ignition (distant cell)
        state_ign = state.copy()
        state_ign[5, 5] = CellState.BURNING
        ok, reasons = evaluate_replan_triggers(
            step_idx=1, snapshot=snap, wind_speed_mps=4.0, wind_dir_deg=90.0, current_state=state_ign, units_lost=0, thresholds=th
        )
        self.assertTrue(ok)
        self.assertIn("new_ignition", reasons)

        # Unit loss
        ok, reasons = evaluate_replan_triggers(
            step_idx=1, snapshot=snap, wind_speed_mps=4.0, wind_dir_deg=90.0, current_state=state, units_lost=1, thresholds=th
        )
        self.assertTrue(ok)
        self.assertIn("unit_loss", reasons)

        # Normal continuous fire spread (connected via BURNED scar) must NOT trigger new_ignition
        scar = np.zeros((6, 6), dtype=bool)
        scar[2, 2] = True
        snap_scar = PlanSnapshot(
            step_idx=0, wind_speed_mps=4.0, wind_dir_deg=90.0,
            burning_mask=mask, units_lost=0, scar_mask=scar,
        )
        cont = np.full((6, 6), CellState.UNBURNED, dtype=np.uint8)
        cont[2, 2] = CellState.BURNED
        cont[2, 3] = CellState.BURNED
        cont[2, 4] = CellState.BURNING  # 2 cells away, but connected through burned scar!
        ok_cont, reasons_cont = evaluate_replan_triggers(
            step_idx=5, snapshot=snap_scar, wind_speed_mps=4.0, wind_dir_deg=90.0,
            current_state=cont, units_lost=0, thresholds=th,
        )
        self.assertFalse(ok_cont, f"False new_ignition triggered: {reasons_cont}")

        # Observation residual
        ok, reasons = evaluate_replan_triggers(
            step_idx=3, snapshot=snap, wind_speed_mps=4.0, wind_dir_deg=90.0, current_state=state, units_lost=0, obs_residual=0.25, thresholds=th
        )
        self.assertTrue(ok)
        self.assertIn("observation_residual", reasons)

    def test_policy_toggles_and_determinism(self) -> None:
        combos = [
            (True, True, True),
            (False, True, True),
            (True, False, True),
            (True, True, False),
        ]
        for prices, obs, cvar in combos:
            p1 = WitnessPolicy(name=f"W_{int(prices)}{int(obs)}{int(cvar)}", use_dual_prices=prices, use_observe=obs, use_cvar=cvar, ensemble_size=4)
            p2 = WitnessPolicy(name=f"W_{int(prices)}{int(obs)}{int(cvar)}", use_dual_prices=prices, use_observe=obs, use_cvar=cvar, ensemble_size=4)
            r1 = run_episode(self.cfg, seed=101, policy=p1)
            r2 = run_episode(self.cfg, seed=101, policy=p2)
            self.assertEqual(r1.actions_log["steps"], r2.actions_log["steps"])
            if not obs:
                self.assertEqual(r1.metrics["metrics"]["observe_actions"], 0)

    def test_tactical_withdraw_on_extreme_byram_intensity(self) -> None:
        from witness_m3.pathing import ReservationTable
        from witness_m3.stubs import StubEngine

        cfg = load_scenario(CONFIGS_DIR / "scenario_small.yaml")
        st = StubEngine().init(cfg, seed=101)
        # Put a ground unit adjacent to an extreme-intensity burning cell (> 1730 kW/m)
        st.state[10, 6] = CellState.BURNING
        st.intensity_kw_m[10, 6] = 2500.0
        crew = Unit("crew_test", self.specs["hand_crew"], (10, 7))
        policy = WitnessPolicy(name="W_withdraw_test", ensemble_size=3)
        policy.reset(cfg, 101, [crew])
        slope = np.zeros_like(st.fuel)
        actions = policy.decide_step(0, st, [crew], slope, ReservationTable())
        self.assertEqual(actions[0]["action"], "WITHDRAW")
        self.assertIn("withdraw", actions[0]["reason"])
        self.assertNotEqual(tuple(actions[0]["to_cell"]), (10, 6))

    def test_toggles_change_decisions_on_sensitive_cases(self) -> None:
        # 1. Observe toggle enables/disables observe actions on a genuinely informative ensemble
        from witness_m3.contract import ArrivalFields
        from witness_m3.pathing import ReservationTable
        from witness_m3.stubs import StubEngine

        cfg_ab = load_scenario(CONFIGS_DIR / "scenario_ablation.yaml")
        cfg_obs = dict(cfg_ab)
        asset_rc = tuple(cfg_ab["assets"][0]["cell"])
        cfg_obs["assets"] = [cfg_ab["assets"][0]]
        st = StubEngine().init(cfg_obs, seed=cfg_obs["seed"])
        h, w = st.state.shape
        # Two distinct candidate lines: planned [(5, 5)] vs fallback ring (includes (6, 4)).
        # In members 0..2 fire breaches (5, 5) + asset_buffer (ring wins).
        # In members 3..5 fire breaches (6, 4) + asset_buffer (planned wins).
        members = []
        ar, ac = asset_rc
        for m in range(6):
            arr = np.full((h, w), np.inf, dtype=np.float32)
            arr[ar, ac] = 200.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if 0 <= ar + dr < h and 0 <= ac + dc < w:
                    arr[ar + dr, ac + dc] = 10.0
            if m < 3:
                arr[4, 5] = 10.0
            else:
                arr[6, 4] = 10.0
            members.append(arr)
        af = ArrivalFields(
            p20=np.min(np.stack(members), axis=0),
            p50=np.median(np.stack(members), axis=0),
            p80=np.max(np.stack(members), axis=0),
            burn_prob=np.mean(np.isfinite(np.stack(members)), axis=0).astype(np.float32),
            metadata={"provenance": {"data_tag": "simulated"}},
            members=members,
        )
        from witness_m3.replan import PlanSnapshot
        uav = Unit("uav_test", self.specs["scout_uav"], (10, 10))
        pol_on = WitnessPolicy(name="obs_on", use_observe=True, ensemble_size=6)
        pol_off = WitnessPolicy(name="obs_off", use_observe=False, ensemble_size=6)
        for pol in (pol_on, pol_off):
            pol.reset(cfg_obs, cfg_obs["seed"], [uav])
            pol._arrival = af
            pol._planned_line = [(4, 5)]
            pol._snapshot = PlanSnapshot(
                step_idx=0,
                wind_speed_mps=st.wind_speed_mps,
                wind_dir_deg=st.wind_dir_deg,
                burning_mask=(st.state == CellState.BURNING).copy(),
                units_lost=0,
                scar_mask=((st.state == CellState.BURNING) | (st.state == CellState.BURNED)).copy(),
            )
        act_on = pol_on.decide_step(0, st, [uav], np.zeros((h, w), dtype=np.float32), ReservationTable())[0]
        act_off = pol_off.decide_step(0, st, [uav], np.zeros((h, w), dtype=np.float32), ReservationTable())[0]
        self.assertEqual(act_on["action"], "OBSERVE")
        self.assertNotEqual(act_off["action"], "OBSERVE")

        # 2. Dual-price toggle flips assignment toward higher shadow-price task
        u = Unit("u_single", self.specs["hand_crew"], (0, 2))
        t_near = DispatchTask("near", "build_line", (0, 1), base_value=5.0, reason="cut_segment")
        t_far = DispatchTask("far", "build_line", (0, 6), base_value=5.0, reason="cut_segment")
        a_off = assign_units_hungarian([u], [t_near, t_far], use_dual_prices=False, cell_shadow_prices={(0, 6): 50.0})
        a_on = assign_units_hungarian([u], [t_near, t_far], use_dual_prices=True, dual_price_weight=1.0, cell_shadow_prices={(0, 6): 50.0})
        self.assertEqual(a_off["u_single"].task_id, "near")
        self.assertEqual(a_on["u_single"].task_id, "far")

        # 3. CVaR toggle reverses candidate line preference under tail risk
        from witness_m3.safety import load_safety_config, score_candidate_line_cvar
        safety = load_safety_config()
        # Line A: safe in 9/10 members, catastrophic breach in 1/10 (low mean, high CVaR)
        arrs_a = [np.full((4, 4), np.inf, dtype=np.float32)] * 9 + [np.full((4, 4), 10.0, dtype=np.float32)]
        # Line B: never breaches (0 asset loss), slightly longer line cost
        arrs_b = [np.full((4, 4), np.inf, dtype=np.float32)] * 10
        assets = [{"id": "a1", "cell": [3, 3], "value": 200.0}]
        a_mean = score_candidate_line_cvar(candidate_cells=[(1, 1)], total_time_s=60.0, ensemble_arrivals=arrs_a, assets=assets, dt_s=60.0, safety=safety, use_cvar=False)["score"]
        b_mean = score_candidate_line_cvar(candidate_cells=[(1, 1)] * 250, total_time_s=60.0, ensemble_arrivals=arrs_b, assets=assets, dt_s=60.0, safety=safety, use_cvar=False)["score"]
        a_cvar = score_candidate_line_cvar(candidate_cells=[(1, 1)], total_time_s=60.0, ensemble_arrivals=arrs_a, assets=assets, dt_s=60.0, safety=safety, use_cvar=True)["score"]
        b_cvar = score_candidate_line_cvar(candidate_cells=[(1, 1)] * 250, total_time_s=60.0, ensemble_arrivals=arrs_b, assets=assets, dt_s=60.0, safety=safety, use_cvar=True)["score"]
        # Under mean, A (204.9) beats B (250.0); under CVaR_0.90, B (250.0) beats A (2049.3)!
        self.assertLess(a_mean, b_mean)
        self.assertLess(b_cvar, a_cvar)


if __name__ == "__main__":
    unittest.main()
