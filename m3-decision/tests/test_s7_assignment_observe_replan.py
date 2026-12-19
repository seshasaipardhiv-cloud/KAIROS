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


if __name__ == "__main__":
    unittest.main()
