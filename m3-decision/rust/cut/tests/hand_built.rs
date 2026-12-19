use witness_cut::{solve_containment_cut, CutInstance};

#[test]
fn hand_built_single_fire_optimal_perimeter() {
    // 3x3 grid, single fire in center (1, 1), uniform cell build time = 10.0s, boundary NOT anchored.
    // Optimal closed cycle around (1,1) uses 4 dual edges * 10.0s = 40.0s.
    let inst = CutInstance {
        instance_id: "center_3x3".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 9],
        p20_s: vec![Some(100.0); 9],
        travel_s: 5.0,
        egress_s: 5.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible);
    assert!(!sol.is_partial);
    assert_eq!(sol.cut_edges.len(), 4);
    assert!((sol.total_cost_s - 40.0).abs() < 1e-6);
    assert!((sol.dual_cycle_cost_s.unwrap() - 40.0).abs() < 1e-6);
}

#[test]
fn hand_built_boundary_anchored_uses_free_edges() {
    // Same 3x3 grid with boundary_is_anchor=true: isolating corner asset (0,0) with 2 edges
    // anchored to the zero-cost map boundary costs 20.0s (< 40.0s).
    let inst = CutInstance {
        instance_id: "boundary_anchor_3x3".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 9],
        p20_s: vec![Some(100.0); 9],
        travel_s: 5.0,
        egress_s: 5.0,
        boundary_is_anchor: true,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible);
    assert!((sol.total_cost_s - 20.0).abs() < 1e-6);
}

#[test]
fn hand_built_barrier_anchored_cut_cheaper() {
    // 3x3 grid, fire at (1, 1), barriers on (0, 1) and (2, 1) give zero-cost dual edges on top & bottom.
    // Remaining 2 vertical sides cost 10.0 each => total 20.0s (even with boundary_is_anchor=false).
    let inst = CutInstance {
        instance_id: "anchored_3x3".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[1, 0]],
        barriers: vec![[0, 1], [2, 1]],
        cell_build_time_s: vec![10.0; 9],
        p20_s: vec![Some(100.0); 9],
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible);
    assert!((sol.total_cost_s - 20.0).abs() < 1e-6);
}

#[test]
fn hand_built_infeasible_returns_partial_flag() {
    // Tight p20 = 15s cannot complete a 40s cut -> must return feasible=false, is_partial=true
    let inst = CutInstance {
        instance_id: "infeasible_3x3".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 9],
        p20_s: vec![Some(15.0); 9],
        travel_s: 5.0,
        egress_s: 5.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(!sol.feasible);
    assert!(sol.is_partial);
    assert!(!sol.cut_edges.is_empty());
}

#[test]
fn hand_built_two_fires_with_asset() {
    // 5x5 grid with two fires and an asset at (2,4), boundary_is_anchor=false.
    // Two disjoint 4-cycles = 80s (same as enclosing 1x3 rectangle).
    let inst = CutInstance {
        instance_id: "two_fires_5x5".to_string(),
        rows: 5,
        cols: 5,
        fires: vec![[1, 1], [3, 1]],
        assets: vec![[2, 4]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 25],
        p20_s: vec![Some(200.0); 25],
        travel_s: 5.0,
        egress_s: 5.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible);
    assert!((sol.total_cost_s - 80.0).abs() < 1e-6);
    assert!(sol.enclosed_cells.contains(&[1, 1]));
    assert!(sol.enclosed_cells.contains(&[3, 1]));
    assert!(!sol.enclosed_cells.contains(&[2, 4]));
}

#[test]
fn regression_r01_10x10_exceeds_64_iterations_finds_feasible_outer_cut() {
    let mut p20 = vec![Some(1000.0); 100];
    for r in 1..=7 {
        for c in 1..=7 {
            p20[r * 10 + c] = Some(3.5);
        }
    }
    let inst = CutInstance {
        instance_id: "outer_10x10".to_string(),
        rows: 10,
        cols: 10,
        fires: vec![[4, 4]],
        assets: vec![[9, 9]],
        barriers: vec![],
        cell_build_time_s: vec![1.0; 100],
        p20_s: p20,
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible, "expected feasible outer cut on 10x10, got {:?}", sol.method);
    assert!(!sol.is_partial);
    assert!(sol.iterations > 65);
    // Enclosing 0..=8 x 0..=8 (avoiding inner 7x7 p20=3.5) has 4*9 = 36 edges = 36.0s (< 40.0s grid border)
    assert!((sol.total_cost_s - 36.0).abs() < 1e-6, "got cost {}", sol.total_cost_s);
}

#[test]
fn regression_r02_partial_fallback_returns_unconstrained_mincut_and_joint_feasible_prefix() {
    let inst = CutInstance {
        instance_id: "partial_joint_3x3".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 9],
        p20_s: vec![Some(25.0); 9],
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    let sol = solve_containment_cut(&inst);
    assert!(!sol.feasible);
    assert!(sol.is_partial);
    // Unconstrained min-cut around (1,1) is 4 edges = 40.0s (not 60.0s from a late iteration)
    assert!((sol.total_cost_s - 40.0).abs() < 1e-6);
    let feas_cost: f64 = sol.feasible_edges.iter().map(|e| e.cost_s).sum();
    assert!(feas_cost + 1e-6 <= 25.0, "feasible_edges cost {} exceeds p20=25.0", feas_cost);
    assert!(!sol.infeasible_edges.is_empty());
}

#[test]
fn regression_r03_validation_and_edge_cases() {
    use witness_cut::try_solve_containment_cut;
    // Short cell_build_time_s returns Err (no panic)
    let short = CutInstance {
        instance_id: "short".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0],
        p20_s: vec![Some(100.0); 9],
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    assert!(try_solve_containment_cut(&short).is_err());

    // Negative safety_margin_fraction rejected
    let neg_m = CutInstance {
        cell_build_time_s: vec![10.0; 9],
        safety_margin_fraction: -0.5,
        ..short.clone()
    };
    assert!(try_solve_containment_cut(&neg_m).is_err());

    // NaN build cost rejected
    let nan_c = CutInstance {
        cell_build_time_s: vec![f64::NAN; 9],
        safety_margin_fraction: 0.0,
        ..short.clone()
    };
    assert!(try_solve_containment_cut(&nan_c).is_err());

    // fire == asset cleanly infeasible with +0.0 cost (not -0.0)
    let fa = CutInstance {
        fires: vec![[1, 1]],
        assets: vec![[1, 1]],
        cell_build_time_s: vec![10.0; 9],
        safety_margin_fraction: 0.0,
        ..short.clone()
    };
    let sol_fa = try_solve_containment_cut(&fa).unwrap();
    assert!(!sol_fa.feasible);
    assert!(sol_fa.total_cost_s == 0.0 && sol_fa.total_cost_s.is_sign_positive());

    // fire == barrier must not make perimeter zero-cost anchors
    let fb = CutInstance {
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![[1, 1]],
        cell_build_time_s: vec![10.0; 9],
        safety_margin_fraction: 0.0,
        ..short.clone()
    };
    let sol_fb = try_solve_containment_cut(&fb).unwrap();
    assert!(sol_fb.feasible);
    assert!((sol_fb.total_cost_s - 40.0).abs() < 1e-6);

    // High legitimate cost (8e11 < 1e15) must not hit fixed INF_COST cutoff
    let huge = CutInstance {
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![2e11; 9],
        p20_s: vec![Some(1e15); 9],
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
        instance_id: "huge".to_string(),
        rows: 3,
        cols: 3,
    };
    let sol_huge = try_solve_containment_cut(&huge).unwrap();
    assert!(sol_huge.feasible);
    assert!((sol_huge.total_cost_s - 8e11).abs() < 1e2);
}

#[test]
fn regression_b01_active_fire_p20_zero_uses_unburned_side_deadline() {
    // Active fire at (1, 1) has p20 = 0.0, while all neighbors have p20 = 120.0.
    // The tight containment cut around (1, 1) has cost 40.0 <= 120.0 and MUST be feasible.
    let mut p20 = vec![Some(120.0); 9];
    p20[4] = Some(0.0); // cell (1, 1)
    let inst = CutInstance {
        instance_id: "active_fire_p20_zero".to_string(),
        rows: 3,
        cols: 3,
        fires: vec![[1, 1]],
        assets: vec![[0, 0]],
        barriers: vec![],
        cell_build_time_s: vec![10.0; 9],
        p20_s: p20,
        travel_s: 10.0,
        egress_s: 10.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.15,
    };
    let sol = solve_containment_cut(&inst);
    assert!(sol.feasible, "expected feasible cut around p20=0 fire, got {}", sol.method);
    assert!(!sol.is_partial);
    assert!((sol.total_cost_s - 40.0).abs() < 1e-6);
    assert_eq!(sol.min_active_p20_s, Some(120.0));
}

#[test]
fn regression_b24_rejects_zero_dimensions() {
    use witness_cut::try_solve_containment_cut;
    let zero = CutInstance {
        instance_id: "zero_grid".to_string(),
        rows: 0,
        cols: 0,
        fires: vec![],
        assets: vec![],
        barriers: vec![],
        cell_build_time_s: vec![],
        p20_s: vec![],
        travel_s: 0.0,
        egress_s: 0.0,
        boundary_is_anchor: false,
        safety_margin_fraction: 0.0,
    };
    assert!(try_solve_containment_cut(&zero).is_err());
}

#[test]
fn regression_b34_state_model_recovers_malformed_cooldown_refill_on_tick() {
    use witness_cut::state_model::{UnitAction, UnitMode, UnitModel};
    let stuck_cd = UnitModel {
        mode: UnitMode::Cooldown,
        capacity: 4,
        max_capacity: 6,
        cooldown_remaining: 0,
        cooldown_steps: 1,
        refill_remaining: 0,
        refill_steps: 2,
        active_task: None,
    };
    let (next_cd, ok) = stuck_cd.step(UnitAction::Tick);
    assert!(ok);
    assert_eq!(next_cd.mode, UnitMode::Idle);

    let stuck_rf = UnitModel {
        mode: UnitMode::Refilling,
        ..stuck_cd
    };
    let (next_rf, ok2) = stuck_rf.step(UnitAction::Tick);
    assert!(ok2);
    assert_eq!(next_rf.mode, UnitMode::Idle);
    assert_eq!(next_rf.capacity, 4); // never invents capacity
}
