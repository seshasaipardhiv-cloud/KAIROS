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
