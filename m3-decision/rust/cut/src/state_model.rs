//! S8: Verified state-transition model for WITNESS m3-decision invariants.
//!
//! Explicitly scoped to the canonical cell + unit state-transition model matching
//! `schemas/PROVISIONAL_CONTRACT_v0.1.md` (NOT M2's full PDE physics solver).
//!
//! Proven invariants (Kani bounded proofs + proptest fuzzing):
//!   1. No reburn: once a cell enters `Burned`, it never returns to `Burning` or `Unburned`.
//!   2. Fuel nonnegative: `fuel_q >= 0` preserved across every transition.
//!   3. Capacity nonnegative: `capacity >= 0` preserved across every unit transition.
//!   4. Cooldown respected: suppress/build-line actions cannot fire while `cooldown > 0`.
//!   5. No double-tasking: a unit holds at most one active task and cannot be assigned
//!      a second task while busy/cooling/refilling/lost.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellState {
    Unburned,
    Burning,
    Burned,
    Barrier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellEvent {
    Ignite,
    BurnTick { fuel_delta: u16 },
    Suppress { fuel_delta: u16 },
    BuildLine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub state: CellState,
    /// Fuel in fixed-point milli-units (always >= 0 by type and checked transitions).
    pub fuel_milli: u32,
}

impl Cell {
    pub fn step(self, ev: CellEvent) -> Self {
        match (self.state, ev) {
            // Terminal Burned state: strictly NO reburn and NO transition out.
            (CellState::Burned, _) => self,
            // Barrier state: non-burnable and terminal under fire events.
            (CellState::Barrier, _) => Cell {
                state: CellState::Barrier,
                fuel_milli: 0,
            },
            (CellState::Unburned, CellEvent::Ignite) => Cell {
                state: if self.fuel_milli > 0 {
                    CellState::Burning
                } else {
                    CellState::Burned
                },
                fuel_milli: self.fuel_milli,
            },
            (CellState::Unburned, CellEvent::BuildLine) => Cell {
                state: CellState::Barrier,
                fuel_milli: 0,
            },
            (CellState::Unburned, _) => self,
            (CellState::Burning, CellEvent::BurnTick { fuel_delta })
            | (CellState::Burning, CellEvent::Suppress { fuel_delta }) => {
                let rem = self.fuel_milli.saturating_sub(fuel_delta as u32);
                let next_state = if rem == 0 {
                    CellState::Burned
                } else {
                    CellState::Burning
                };
                Cell {
                    state: next_state,
                    fuel_milli: rem,
                }
            }
            (CellState::Burning, _) => self,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitMode {
    Idle,
    Moving,
    Suppressing,
    Cooldown,
    Refilling,
    Lost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitAction {
    Tick,
    Assign { task_id: u16 },
    Suppress,
    BuildLine,
    StartRefill,
    MarkLost,
    ReleaseTask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitModel {
    pub mode: UnitMode,
    pub capacity: u16,
    pub max_capacity: u16,
    pub cooldown_remaining: u8,
    pub cooldown_steps: u8,
    pub refill_remaining: u8,
    pub refill_steps: u8,
    pub active_task: Option<u16>,
}

impl UnitModel {
    pub fn step(self, action: UnitAction) -> (Self, bool) {
        if self.mode == UnitMode::Lost {
            return (
                UnitModel {
                    active_task: None,
                    ..self
                },
                false,
            );
        }
        match action {
            UnitAction::MarkLost => (
                UnitModel {
                    mode: UnitMode::Lost,
                    active_task: None,
                    ..self
                },
                true,
            ),
            UnitAction::Tick => {
                if self.cooldown_remaining > 0 {
                    let cd = self.cooldown_remaining - 1;
                    let mode = if cd > 0 {
                        UnitMode::Cooldown
                    } else if self.refill_remaining > 0 {
                        UnitMode::Refilling
                    } else if self.active_task.is_some() {
                        UnitMode::Moving
                    } else {
                        UnitMode::Idle
                    };
                    (
                        UnitModel {
                            mode,
                            cooldown_remaining: cd,
                            ..self
                        },
                        true,
                    )
                } else if self.refill_remaining > 0 {
                    let rf = self.refill_remaining - 1;
                    let (mode, cap) = if rf == 0 {
                        (UnitMode::Idle, self.max_capacity)
                    } else {
                        (UnitMode::Refilling, self.capacity)
                    };
                    (
                        UnitModel {
                            mode,
                            capacity: cap,
                            refill_remaining: rf,
                            ..self
                        },
                        true,
                    )
                } else if self.mode == UnitMode::Cooldown {
                    let mode = if self.active_task.is_some() {
                        UnitMode::Moving
                    } else {
                        UnitMode::Idle
                    };
                    (UnitModel { mode, ..self }, true)
                } else if self.mode == UnitMode::Refilling {
                    (UnitModel { mode: UnitMode::Idle, ..self }, true)
                } else {
                    (self, true)
                }
            }
            UnitAction::Assign { task_id } => {
                // No double-tasking: only assignable when Idle and no active task and not cooling/refilling
                if self.active_task.is_some()
                    || self.cooldown_remaining > 0
                    || self.refill_remaining > 0
                    || self.mode != UnitMode::Idle
                {
                    return (self, false);
                }
                (
                    UnitModel {
                        mode: UnitMode::Moving,
                        active_task: Some(task_id),
                        ..self
                    },
                    true,
                )
            }
            UnitAction::ReleaseTask => {
                if self.mode == UnitMode::Cooldown || self.mode == UnitMode::Refilling {
                    return (self, false);
                }
                (
                    UnitModel {
                        mode: UnitMode::Idle,
                        active_task: None,
                        ..self
                    },
                    true,
                )
            }
            UnitAction::Suppress | UnitAction::BuildLine => {
                // Enforce capacity >= 1 AND cooldown == 0 AND not cooling/refilling
                if self.capacity == 0
                    || self.cooldown_remaining > 0
                    || self.refill_remaining > 0
                    || self.mode == UnitMode::Cooldown
                    || self.mode == UnitMode::Refilling
                {
                    return (self, false);
                }
                let next_cap = self.capacity - 1;
                let next_cd = self.cooldown_steps;
                let next_mode = if next_cd > 0 {
                    UnitMode::Cooldown
                } else {
                    UnitMode::Suppressing
                };
                (
                    UnitModel {
                        mode: next_mode,
                        capacity: next_cap,
                        cooldown_remaining: next_cd,
                        ..self
                    },
                    true,
                )
            }
            UnitAction::StartRefill => {
                // Never bypass active cooldown or refill!
                if self.cooldown_remaining > 0
                    || self.refill_remaining > 0
                    || self.mode == UnitMode::Cooldown
                    || self.mode == UnitMode::Refilling
                {
                    return (self, false);
                }
                if self.refill_steps == 0 {
                    (
                        UnitModel {
                            mode: UnitMode::Idle,
                            capacity: self.max_capacity,
                            active_task: None,
                            ..self
                        },
                        true,
                    )
                } else {
                    (
                        UnitModel {
                            mode: UnitMode::Refilling,
                            refill_remaining: self.refill_steps,
                            active_task: None,
                            ..self
                        },
                        true,
                    )
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_cell_event() -> CellEvent {
        let tag: u8 = kani::any();
        match tag % 4 {
            0 => CellEvent::Ignite,
            1 => CellEvent::BurnTick {
                fuel_delta: kani::any(),
            },
            2 => CellEvent::Suppress {
                fuel_delta: kani::any(),
            },
            _ => CellEvent::BuildLine,
        }
    }

    fn any_cell_state() -> CellState {
        let tag: u8 = kani::any();
        match tag % 4 {
            0 => CellState::Unburned,
            1 => CellState::Burning,
            2 => CellState::Burned,
            _ => CellState::Barrier,
        }
    }

    fn any_unit_action() -> UnitAction {
        let tag: u8 = kani::any();
        match tag % 7 {
            0 => UnitAction::Tick,
            1 => UnitAction::Assign {
                task_id: kani::any(),
            },
            2 => UnitAction::Suppress,
            3 => UnitAction::BuildLine,
            4 => UnitAction::StartRefill,
            5 => UnitAction::MarkLost,
            _ => UnitAction::ReleaseTask,
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn prove_no_reburn_and_fuel_nonnegative() {
        let mut cell = Cell {
            state: any_cell_state(),
            fuel_milli: kani::any(),
        };
        let mut seen_burned = cell.state == CellState::Burned;
        for _ in 0..5 {
            let ev = any_cell_event();
            let prev = cell;
            cell = cell.step(ev);
            // Fuel never increases and is non-negative (u32 + saturating_sub)
            assert!(cell.fuel_milli <= prev.fuel_milli);
            if seen_burned {
                assert!(cell.state == CellState::Burned);
            }
            if cell.state == CellState::Burned {
                seen_burned = true;
            }
        }
    }

    fn any_unit_mode() -> UnitMode {
        let tag: u8 = kani::any();
        match tag % 6 {
            0 => UnitMode::Idle,
            1 => UnitMode::Moving,
            2 => UnitMode::Suppressing,
            3 => UnitMode::Cooldown,
            4 => UnitMode::Refilling,
            _ => UnitMode::Lost,
        }
    }

    #[kani::proof]
    fn prove_cooldown_respected_and_capacity_nonnegative() {
        let max_cap: u16 = kani::any();
        let cap: u16 = kani::any();
        kani::assume(cap <= max_cap);
        let cd_steps: u8 = kani::any();
        let cd_rem: u8 = kani::any();
        let rf_steps: u8 = kani::any();
        let rf_rem: u8 = kani::any();
        let has_task: bool = kani::any();
        let tid: u16 = kani::any();
        let u = UnitModel {
            mode: any_unit_mode(),
            capacity: cap,
            max_capacity: max_cap,
            cooldown_remaining: cd_rem,
            cooldown_steps: cd_steps,
            refill_remaining: rf_rem,
            refill_steps: rf_steps,
            active_task: if has_task { Some(tid) } else { None },
        };
        let action = any_unit_action();
        let (next, accepted) = u.step(action);
        // Capacity never exceeds max_capacity and is always >= 0 (u16)
        assert!(next.capacity <= next.max_capacity);
        // If cooling down or refilling, suppress/build_line/start_refill must be rejected
        if (u.cooldown_remaining > 0
            || u.refill_remaining > 0
            || matches!(u.mode, UnitMode::Cooldown | UnitMode::Refilling))
            && matches!(
                action,
                UnitAction::Suppress | UnitAction::BuildLine | UnitAction::StartRefill
            )
        {
            assert!(!accepted);
            assert!(next.capacity == u.capacity);
        }
        // If capacity is zero, suppress/build_line must be rejected
        if u.capacity == 0 && matches!(action, UnitAction::Suppress | UnitAction::BuildLine) {
            assert!(!accepted);
        }
    }

    #[kani::proof]
    fn prove_no_double_tasking() {
        let max_cap: u16 = kani::any();
        let cap: u16 = kani::any();
        kani::assume(cap <= max_cap);
        let has_task: bool = kani::any();
        let task_a: u16 = kani::any();
        let task_b: u16 = kani::any();
        let mode = any_unit_mode();
        let cd_rem: u8 = kani::any();
        let rf_rem: u8 = kani::any();
        let u = UnitModel {
            mode,
            capacity: cap,
            max_capacity: max_cap,
            cooldown_remaining: cd_rem,
            cooldown_steps: kani::any(),
            refill_remaining: rf_rem,
            refill_steps: kani::any(),
            active_task: if has_task { Some(task_a) } else { None },
        };
        let (next, accepted) = u.step(UnitAction::Assign { task_id: task_b });
        if has_task || mode != UnitMode::Idle || cd_rem > 0 || rf_rem > 0 {
            assert!(!accepted);
            if mode != UnitMode::Lost {
                assert!(next.active_task == u.active_task);
            } else {
                assert!(next.active_task.is_none());
            }
        } else {
            assert!(accepted);
            assert!(next.active_task == Some(task_b));
        }
    }
}
