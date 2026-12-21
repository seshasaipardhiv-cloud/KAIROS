use proptest::prelude::*;
use witness_cut::state_model::{Cell, CellEvent, CellState, UnitAction, UnitMode, UnitModel};
use witness_cut::{build_dual_edges, shortest_dual_cycle_around_cell, solve_containment_cut, CutInstance};

fn arb_cell_event() -> impl Strategy<Value = CellEvent> {
    prop_oneof![
        Just(CellEvent::Ignite),
        (0u16..500u16).prop_map(|d| CellEvent::BurnTick { fuel_delta: d }),
        (0u16..500u16).prop_map(|d| CellEvent::Suppress { fuel_delta: d }),
        Just(CellEvent::BuildLine),
    ]
}

fn arb_unit_action() -> impl Strategy<Value = UnitAction> {
    prop_oneof![
        Just(UnitAction::Tick),
        (0u16..10u16).prop_map(|t| UnitAction::Assign { task_id: t }),
        Just(UnitAction::Suppress),
        Just(UnitAction::BuildLine),
        Just(UnitAction::StartRefill),
        Just(UnitAction::MarkLost),
        Just(UnitAction::ReleaseTask),
    ]
}

proptest! {
    #[test]
    fn prop_no_reburn_and_fuel_nonnegative(
        init_state_tag in 0u8..4u8,
        init_fuel in 0u32..5000u32,
        events in prop::collection::vec(arb_cell_event(), 1..60),
    ) {
        let init_state = match init_state_tag {
            0 => CellState::Unburned,
            1 => CellState::Burning,
            2 => CellState::Burned,
            _ => CellState::Barrier,
        };
        let mut cell = Cell { state: init_state, fuel_milli: init_fuel };
        let mut burned_seen = init_state == CellState::Burned;
        for ev in events {
            let prev_fuel = cell.fuel_milli;
            cell = cell.step(ev);
            prop_assert!(cell.fuel_milli <= prev_fuel);
            if burned_seen {
                prop_assert_eq!(cell.state, CellState::Burned);
            }
            if cell.state == CellState::Burned {
                burned_seen = true;
            }
        }
    }

    #[test]
    fn prop_unit_capacity_cooldown_no_double_tasking(
        max_cap in 0u16..12u16,
        cd_steps in 0u8..4u8,
        rf_steps in 0u8..5u8,
        actions in prop::collection::vec(arb_unit_action(), 1..80),
    ) {
        let mut u = UnitModel {
            mode: UnitMode::Idle,
            capacity: max_cap,
            max_capacity: max_cap,
            cooldown_remaining: 0,
            cooldown_steps: cd_steps,
            refill_remaining: 0,
            refill_steps: rf_steps,
            active_task: None,
        };
        for act in actions {
            let prev = u;
            let (next, accepted) = u.step(act);
            prop_assert!(next.capacity <= next.max_capacity);
            if (prev.cooldown_remaining > 0
                || prev.refill_remaining > 0
                || matches!(prev.mode, UnitMode::Cooldown | UnitMode::Refilling))
                && matches!(act, UnitAction::Suppress | UnitAction::BuildLine | UnitAction::StartRefill)
            {
                prop_assert!(!accepted);
                prop_assert_eq!(next.capacity, prev.capacity);
            }
            if prev.capacity == 0 && matches!(act, UnitAction::Suppress | UnitAction::BuildLine) {
                prop_assert!(!accepted);
            }
            if (prev.active_task.is_some()
                || prev.mode != UnitMode::Idle
                || prev.cooldown_remaining > 0
                || prev.refill_remaining > 0)
                && matches!(act, UnitAction::Assign { .. })
            {
                prop_assert!(!accepted);
                if prev.mode != UnitMode::Lost {
                    prop_assert_eq!(next.active_task, prev.active_task);
                }
            }
            u = next;
        }
    }

    #[test]
    fn prop_dual_cycle_matches_mincut_non_power_of_two_grids(
        rows in 1usize..=6usize,
        cols in 1usize..=6usize,
        fire_r_frac in 0.0f64..1.0f64,
        fire_c_frac in 0.0f64..1.0f64,
        cost_seed in prop::collection::vec(1u8..15u8, 36),
    ) {
        let n = rows * cols;
        let cell_build_time_s: Vec<f64> = cost_seed.iter().take(n).map(|&v| v as f64).collect();
        let fr = ((fire_r_frac * rows as f64) as usize).min(rows - 1);
        let fc = ((fire_c_frac * cols as f64) as usize).min(cols - 1);
        let fire = [fr, fc];
        let inst = CutInstance {
            instance_id: format!("prop_{}x{}", rows, cols),
            rows,
            cols,
            fires: vec![fire],
            assets: vec![],
            barriers: vec![],
            cell_build_time_s,
            p20_s: vec![Some(10_000.0); n],
            travel_s: 0.0,
            egress_s: 0.0,
            boundary_is_anchor: false,
            safety_margin_fraction: 0.0,
        };
        let edges = build_dual_edges(&inst);
        let cycle_cost = shortest_dual_cycle_around_cell(rows, cols, &edges, fire).unwrap();
        let sol = solve_containment_cut(&inst);
        prop_assert!(sol.feasible);
        prop_assert!(
            (cycle_cost - sol.total_cost_s).abs() < 1e-6,
            "Mismatch on {}x{}: cycle={} mincut={}", rows, cols, cycle_cost, sol.total_cost_s
        );
    }
}
