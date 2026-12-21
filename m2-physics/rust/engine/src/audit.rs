use super::*;

fn f32_array(shape: Vec<usize>, values: &[f64]) -> NpyArray {
    NpyArray::from_f32(shape, values).unwrap()
}

fn i16_array(shape: Vec<usize>, values: &[i16]) -> NpyArray {
    NpyArray::new(
        "<i2",
        shape,
        values.iter().flat_map(|value| value.to_le_bytes()).collect(),
    )
    .unwrap()
}

fn u8_array(shape: Vec<usize>, values: &[u8]) -> NpyArray {
    NpyArray::new("|u1", shape, values.to_vec()).unwrap()
}

fn landscape(
    rows: usize,
    cols: usize,
    slope: f64,
    aspect: f64,
    water_cells: &[usize],
) -> HashMap<String, NpyArray> {
    let size = rows * cols;
    let mut water = vec![0; size];
    for cell in water_cells {
        water[*cell] = 1;
    }
    HashMap::from([
        ("fuel_id".to_owned(), i16_array(vec![rows, cols], &vec![1; size])),
        ("fuel_load_kgm2".to_owned(), f32_array(vec![rows, cols], &vec![0.4; size])),
        ("slope_rad".to_owned(), f32_array(vec![rows, cols], &vec![slope; size])),
        ("aspect_rad".to_owned(), f32_array(vec![rows, cols], &vec![aspect; size])),
        ("m_dead".to_owned(), f32_array(vec![rows, cols], &vec![0.05; size])),
        ("valid_mask".to_owned(), u8_array(vec![rows, cols], &vec![1; size])),
        ("water_mask".to_owned(), u8_array(vec![rows, cols], &water)),
    ])
}

fn weather(ticks: usize, dt: f64, wind_speed: f64, wind_to: f64) -> HashMap<String, NpyArray> {
    HashMap::from([
        (
            "t_min".to_owned(),
            f32_array(vec![ticks], &(0..ticks).map(|tick| tick as f64 * dt).collect::<Vec<_>>()),
        ),
        ("wind_speed_ms".to_owned(), f32_array(vec![ticks], &vec![wind_speed; ticks])),
        ("wind_to_deg".to_owned(), f32_array(vec![ticks], &vec![wind_to; ticks])),
    ])
}

fn scenario(rows: usize, cols: usize, _ticks: usize, dt: f64, cell_m: f64, ignition: (usize, usize)) -> serde_json::Value {
    serde_json::json!({
        "seed": 2026,
        "config": {
            "grid": {"rows": rows, "cols": cols, "dt_min": dt, "cell_m": cell_m},
            "fire": {"ellipse_lbr": 2.0, "burn_duration_min": 120.0},
            "spotting": {"enabled": false},
        },
        "ignitions": [{"row": ignition.0, "col": ignition.1, "t_min": 0.0}],
        "units": [],
    })
}

fn run_case(
    rows: usize,
    cols: usize,
    ticks: usize,
    dt: f64,
    cell_m: f64,
    wind_speed: f64,
    wind_to: f64,
    slope: f64,
    aspect: f64,
) -> SimulationState {
    let scenario = scenario(rows, cols, ticks, dt, cell_m, (rows / 2, cols / 2));
    let landscape = landscape(rows, cols, slope, aspect, &[]);
    let weather = weather(ticks, dt, wind_speed, wind_to);
    run(&landscape, &weather, &scenario, &[]).unwrap()
}

#[test]
fn zero_wind_circle_is_within_sector_tolerance() {
    let state = run_case(21, 21, 8, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    let center = state.rows / 2;
    let mut radii = [0.0_f64; 8];
    for row in 0..state.rows {
        for col in 0..state.cols {
            let dr = row as f64 - center as f64;
            let dc = col as f64 - center as f64;
            let cell = row * state.cols + col;
            if (dr != 0.0 || dc != 0.0) && state.arrival_min[cell] <= 60.0 {
                let bearing = dc.atan2(-dr).to_degrees().rem_euclid(360.0);
                let sector = (((bearing + 22.5) / 45.0).floor() as usize) % 8;
                radii[sector] = radii[sector].max(state.cell_m * dr.hypot(dc));
            }
        }
    }
    assert!(radii.iter().all(|radius| *radius > 0.0), "{radii:?}");
    let max = radii.iter().copied().fold(0.0_f64, f64::max);
    let min = radii.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(max / min <= 1.20, "{radii:?}");
}

#[test]
fn directional_rate_matches_ellipse_formula() {
    let parameters = (1, 0.4, 0.05, 4.0, 180.0, 0.0, 0.0);
    let (head, heading) = head_spread(
        parameters.0, parameters.1, parameters.2, parameters.3, parameters.4, parameters.5, parameters.6,
    ).unwrap();
    let heading = heading.unwrap();
    let lbr: f64 = 2.0;
    let eccentricity = (1.0 - 1.0 / lbr.powi(2)).sqrt();
    for bearing in (0..360).step_by(22) {
        let angle = (bearing as f64 - heading).to_radians();
        let expected = head * (1.0 - eccentricity) / (1.0 - eccentricity * angle.cos());
        let actual = directional_spread_m_min(
            parameters.0, parameters.1, parameters.2, parameters.3, parameters.4, parameters.5,
            parameters.6, bearing as f64, lbr,
        ).unwrap();
        assert!((actual - expected).abs() <= 1e-12);
    }
}

#[test]
fn uphill_rate_is_at_least_five_percent_faster_than_downhill() {
    let uphill = head_spread(1, 0.4, 0.05, 0.0, 0.0, 30_f64.to_radians(), 0.0).unwrap().0;
    let downhill = directional_spread_m_min(1, 0.4, 0.05, 0.0, 0.0, 30_f64.to_radians(), 0.0, 0.0, 2.0).unwrap();
    assert!(uphill >= downhill * 1.05, "uphill={uphill}, downhill={downhill}");
}

#[test]
fn finite_arrivals_do_not_reburn_or_change() {
    let rows = 11;
    let cols = 11;
    let landscape = landscape(rows, cols, 0.0, 0.0, &[]);
    let weather = weather(15, 10.0, 0.0, 0.0);
    let scenario = scenario(rows, cols, 15, 10.0, 5.0, (rows / 2, cols / 2));
    let mut state = init(&landscape, &weather, &scenario).unwrap();
    let mut previous_arrivals = state.arrival_min.clone();
    for tick in 0..15 {
        step(&mut state, &[], tick).unwrap();
        for (old, new) in previous_arrivals.iter().zip(&state.arrival_min) {
            if old.is_finite() {
                assert_eq!(old, new);
            }
        }
        previous_arrivals.clone_from(&state.arrival_min);
    }
    for cell in 0..state.arrival_min.len() {
        if state.arrival_min[cell].is_finite() {
            let observed: Vec<i8> = state.state_history.iter().map(|frame| frame[cell]).collect();
            if let Some(position) = observed.iter().position(|code| [BURNED, CONTAINED].contains(code)) {
                assert!(!observed[position + 1..].contains(&BURNING));
            }
        }
    }
    assert!(state.state.contains(&BURNED));
}

#[test]
fn timestep_refinement_footprint_iou_meets_threshold() {
    let coarse = run_case(21, 21, 4, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    let fine = run_case(21, 21, 7, 5.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    let coarse_burned: Vec<bool> = coarse.arrival_min.iter().map(|time| *time <= 30.0).collect();
    let fine_burned: Vec<bool> = fine.arrival_min.iter().map(|time| *time <= 30.0).collect();
    let intersection = coarse_burned.iter().zip(&fine_burned).filter(|(left, right)| **left && **right).count();
    let union = coarse_burned.iter().zip(&fine_burned).filter(|(left, right)| **left || **right).count();
    assert!(intersection as f64 / union as f64 >= 0.85);
}

#[test]
fn identical_inputs_produce_identical_trace_hashes() {
    let first = run_case(9, 9, 4, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    let second = run_case(9, 9, 4, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(first.state_history, second.state_history);
    assert_eq!(first.arrival_min, second.arrival_min);
    assert_eq!(trace_arrays(&first).unwrap(), trace_arrays(&second).unwrap());
}

#[test]
fn moisture_is_monotone_and_extinction_is_exact() {
    let rates: Vec<f64> = [0.0, 0.05, 0.10, 0.20, 0.30].into_iter()
        .map(|moisture| head_spread(1, 0.4, moisture, 0.0, 0.0, 0.0, 0.0).unwrap().0).collect();
    assert!(rates.windows(2).all(|pair| pair[0] >= pair[1]));
    assert_eq!(rates[4], 0.0);
}

#[test]
fn wind_toward_south_spreads_south_first() {
    let state = run_case(13, 13, 8, 10.0, 10.0, 4.0, 180.0, 0.0, 0.0);
    let center = 6 * state.cols + 6;
    assert!(state.arrival_min[center + state.cols] < state.arrival_min[center - state.cols]);
}

#[test]
fn supercover_barrier_blocks_knight_edge() {
    let mut simulation = init(
        &landscape(5, 5, 0.0, 0.0, &[5]),
        &weather(1, 10.0, 0.0, 0.0),
        &scenario(5, 5, 1, 10.0, 10.0, (0, 0)),
    ).unwrap();
    simulation.state[0] = BURNING;
    let reachable: Vec<usize> = neighbors(&simulation, 0).into_iter().map(|(cell, _, _, _)| cell).collect();
    assert!(!reachable.contains(&11));
    assert_eq!(simulation.state[5], NON_BURNABLE);
}

#[test]
fn action_kinds_apply_documented_simulation_effects() {
    let rows = 9;
    let cols = 9;
    let center = rows / 2 * cols + cols / 2;
    let mut simulation = init(
        &landscape(rows, cols, 0.0, 0.0, &[]),
        &weather(3, 10.0, 0.0, 0.0),
        &scenario(rows, cols, 3, 10.0, 10.0, (rows / 2, cols / 2)),
    ).unwrap();
    step(&mut simulation, &[], 0).unwrap();
    let actions = vec![
        serde_json::json!({"kind": "direct_attack", "cells": [[rows / 2, cols / 2]]}),
        serde_json::json!({"kind": "build_line", "cells": [[0, 0]]}),
        serde_json::json!({"kind": "drop", "amount": 0.5, "cells": [[rows - 1, cols - 1]]}),
    ];
    step(&mut simulation, &actions, 1).unwrap();
    assert_eq!(simulation.state[center], CONTAINED);
    assert_eq!(simulation.fuel_remaining[center], 0.0);
    assert_eq!(simulation.state[0], CONTAINED);
    let dropped = rows * cols - 1;
    assert_eq!(simulation.moist_boost[dropped], 0.5);
    assert_eq!(simulation.suppression[dropped], 0.5);
    assert!(step(
        &mut simulation,
        &[serde_json::json!({"kind": "drop", "amount": 1.1, "cells": [[1, 1]]})],
        2,
    ).is_err());
}

#[test]
fn rotation_and_reflection_symmetry_hold() {
    let east = run_case(13, 13, 5, 10.0, 10.0, 3.0, 90.0, 0.0, 0.0);
    let south = run_case(13, 13, 5, 10.0, 10.0, 3.0, 180.0, 0.0, 0.0);
    let west = run_case(13, 13, 5, 10.0, 10.0, 3.0, 270.0, 0.0, 0.0);
    let size = east.rows;
    for row in 0..size {
        for col in 0..size {
            let source = (size - 1 - col) * size + row;
            let target = row * size + col;
            assert_eq!(east.arrival_min[source].is_finite(), south.arrival_min[target].is_finite());
            if east.arrival_min[source].is_finite() {
                assert!((east.arrival_min[source] - south.arrival_min[target]).abs() <= 1e-5);
            }
            let reflected = row * size + (size - 1 - col);
            assert_eq!(east.arrival_min[reflected].is_finite(), west.arrival_min[target].is_finite());
            if east.arrival_min[reflected].is_finite() {
                assert!((east.arrival_min[reflected] - west.arrival_min[target]).abs() <= 1e-5);
            }
        }
    }
}
