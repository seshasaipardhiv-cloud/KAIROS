use proptest::prelude::*;
use witness_cut::state_model::{Cell, CellEvent, CellState, UnitAction, UnitMode, UnitModel};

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
        init_fuel in 0u32..5000u32,
        events in prop::collection::vec(arb_cell_event(), 1..60),
    ) {
        let mut cell = Cell { state: CellState::Unburned, fuel_milli: init_fuel };
        let mut burned_seen = false;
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
        max_cap in 1u16..12u16,
        cd_steps in 0u8..4u8,
        rf_steps in 1u8..5u8,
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
            if prev.cooldown_remaining > 0 && matches!(act, UnitAction::Suppress | UnitAction::BuildLine) {
                prop_assert!(!accepted);
                prop_assert_eq!(next.capacity, prev.capacity);
            }
            if prev.capacity == 0 && matches!(act, UnitAction::Suppress | UnitAction::BuildLine) {
                prop_assert!(!accepted);
            }
            if prev.active_task.is_some() && matches!(act, UnitAction::Assign { .. }) {
                prop_assert!(!accepted);
                prop_assert_eq!(next.active_task, prev.active_task);
            }
            u = next;
        }
    }
}
