use std::collections::HashMap;

use m2_engine::{NpyArray, run};
use m2_planner::{NoiseScales, PlannerConfig, plan};
use serde_json::json;

fn fixture(
    rows: usize,
    cols: usize,
    ticks: usize,
    water: &[u8],
) -> (HashMap<String, NpyArray>, HashMap<String, NpyArray>, serde_json::Value) {
    let cells = rows * cols;
    let fuel_ids = vec![1_i16; cells];
    let landscape = HashMap::from([
        (
            "fuel_id".to_owned(),
            NpyArray::new(
                "<i2",
                vec![rows, cols],
                fuel_ids.iter().flat_map(|value| value.to_le_bytes()).collect(),
            )
            .unwrap(),
        ),
        (
            "fuel_load_kgm2".to_owned(),
            NpyArray::from_f32(vec![rows, cols], &vec![0.4; cells]).unwrap(),
        ),
        (
            "slope_rad".to_owned(),
            NpyArray::from_f32(vec![rows, cols], &vec![0.0; cells]).unwrap(),
        ),
        (
            "aspect_rad".to_owned(),
            NpyArray::from_f32(vec![rows, cols], &vec![0.0; cells]).unwrap(),
        ),
        (
            "m_dead".to_owned(),
            NpyArray::from_f32(vec![rows, cols], &vec![0.05; cells]).unwrap(),
        ),
        (
            "trust".to_owned(),
            NpyArray::from_f32(vec![rows, cols], &vec![0.5; cells]).unwrap(),
        ),
        (
            "valid_mask".to_owned(),
            NpyArray::new("|u1", vec![rows, cols], vec![1; cells]).unwrap(),
        ),
        (
            "water_mask".to_owned(),
            NpyArray::new("|u1", vec![rows, cols], water.to_vec()).unwrap(),
        ),
    ]);
    let weather = HashMap::from([
        (
            "t_min".to_owned(),
            NpyArray::new(
                "<f8",
                vec![ticks],
                (0..ticks)
                    .flat_map(|tick| (tick as f64 * 10.0).to_le_bytes())
                    .collect(),
            )
            .unwrap(),
        ),
        (
            "wind_speed_ms".to_owned(),
            NpyArray::from_f32(vec![ticks], &vec![0.0; ticks]).unwrap(),
        ),
        (
            "wind_to_deg".to_owned(),
            NpyArray::from_f32(vec![ticks], &vec![0.0; ticks]).unwrap(),
        ),
    ]);
    let scenario = json!({
        "id": "planner-test",
        "seed": 7,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": 10.0, "dt_min": 10.0},
            "fire": {"ellipse_lbr": 2.0, "burn_duration_min": 60.0},
            "spotting": {"enabled": false},
            "noise": {},
            "objective": {},
        },
        "ignitions": [{"row": rows / 2, "col": 0, "t_min": 0.0}],
        "units": [],
    });
    (landscape, weather, scenario)
}

fn deterministic_config(members: usize) -> PlannerConfig {
    PlannerConfig {
        members,
        seed: 9,
        noise: NoiseScales {
            wind_speed_ms: 0.0,
            wind_direction_deg: 0.0,
            moisture_fraction: 0.0,
            ros_log_sigma: 0.0,
        },
    }
}

#[test]
fn flat_uniform_arrivals_match_the_reality_engine() {
    let (landscape, weather, scenario) = fixture(9, 9, 8, &[0; 81]);
    let expected = run(&landscape, &weather, &scenario, &[]).unwrap();
    let actual = plan(&landscape, &weather, &scenario, None, &deterministic_config(1)).unwrap();

    // Synchronous engine substeps (dt_min=10, K=max(5,...)=5 => sub_dt=2.0 min) defer
    // newly ignited cells until the next substep boundary, producing 0 <= engine - planner
    // <= (max_hops - 1) * sub_dt. For fuel_id=1 (net_load=w0*(1-S_T), r~0.623 m/min) over an
    // 80 min horizon, max_hops=4 so the exact theoretical upper bound is 3 * 2.0 = 6.0 min
    // (observed peak lag: 5.845 min on 4-orthogonal-hop cells (0,0), (4,4), (8,0)).
    let sub_dt = 10.0 / 5.0;
    let max_lag = 3.0 * sub_dt;
    for (cell, (planner, engine)) in actual
        .p50_min
        .iter()
        .zip(expected.arrival_min.iter())
        .enumerate()
    {
        if engine.is_finite() {
            assert!(planner.is_finite(), "cell {cell}: planner={planner}, engine={engine}");
            let lag = engine - f64::from(*planner);
            assert!(
                lag >= -1e-4 && lag <= max_lag,
                "cell {cell}: lag={lag} outside [-1e-4, {max_lag}] (planner={planner}, engine={engine})"
            );
        } else {
            assert!(planner.is_infinite());
        }
    }
}

#[test]
fn flat_uniform_arrivals_converge_to_planner_under_dt_refinement() {
    // Halving/refining dt_min from 10.0 to 2.0 (sub_dt = 0.4 min) proves the lag above is
    // purely O(sub_dt) synchronous substep discretization, not a physics mismatch.
    let (landscape, mut weather, mut scenario) = fixture(9, 9, 40, &[0; 81]);
    weather.insert(
        "t_min".to_owned(),
        NpyArray::new(
            "<f8",
            vec![40],
            (0..40)
                .flat_map(|tick| (tick as f64 * 2.0).to_le_bytes())
                .collect(),
        )
        .unwrap(),
    );
    scenario["config"]["grid"]["dt_min"] = json!(2.0);
    let expected = run(&landscape, &weather, &scenario, &[]).unwrap();
    let actual = plan(&landscape, &weather, &scenario, None, &deterministic_config(1)).unwrap();

    let refined_sub_dt = 2.0 / 5.0;
    let max_lag = 3.0 * refined_sub_dt;
    for (cell, (planner, engine)) in actual
        .p50_min
        .iter()
        .zip(expected.arrival_min.iter())
        .enumerate()
    {
        if engine.is_finite() {
            assert!(planner.is_finite(), "cell {cell}: planner={planner}, engine={engine}");
            let lag = engine - f64::from(*planner);
            assert!(
                lag >= -1e-4 && lag <= max_lag,
                "cell {cell}: refined lag={lag} outside [-1e-4, {max_lag}] (planner={planner}, engine={engine})"
            );
        } else {
            assert!(planner.is_infinite());
        }
    }
}

#[test]
fn water_barriers_block_paths_and_burn_probability() {
    let (landscape, weather, scenario) = fixture(1, 3, 8, &[0, 1, 0]);
    let actual = plan(&landscape, &weather, &scenario, None, &deterministic_config(4)).unwrap();

    assert_eq!(actual.burn_prob, vec![1.0, 0.0, 0.0]);
    assert!(actual.p50_min[2].is_infinite());
}

#[test]
fn ensemble_planning_is_reproducible() {
    let (landscape, weather, scenario) = fixture(7, 7, 8, &[0; 49]);
    let config = PlannerConfig {
        members: 8,
        seed: 0xfeed_beef,
        noise: NoiseScales {
            wind_speed_ms: 0.5,
            wind_direction_deg: 10.0,
            moisture_fraction: 0.02,
            ros_log_sigma: 0.1,
        },
    };

    let first = plan(&landscape, &weather, &scenario, None, &config).unwrap();
    let second = plan(&landscape, &weather, &scenario, None, &config).unwrap();
    assert_eq!(first, second);
}

#[test]
fn weather_changes_are_integrated_at_their_active_ticks() {
    let (landscape, mut weather, scenario) = fixture(1, 3, 8, &[0; 3]);
    weather.insert(
        "wind_to_deg".to_owned(),
        NpyArray::from_f32(vec![8], &vec![90.0; 8]).unwrap(),
    );
    let still_air = plan(
        &landscape,
        &weather,
        &scenario,
        None,
        &deterministic_config(1),
    )
    .unwrap();
    weather.insert(
        "wind_speed_ms".to_owned(),
        NpyArray::from_f32(vec![8], &[0.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
            .unwrap(),
    );
    let changing_wind = plan(
        &landscape,
        &weather,
        &scenario,
        None,
        &deterministic_config(1),
    )
    .unwrap();

    assert!(changing_wind.p50_min[2] < still_air.p50_min[2]);
}

#[test]
fn short_burn_duration_prevents_late_edge_completion() {
    let (landscape, weather, mut scenario) = fixture(1, 3, 8, &[0; 3]);
    scenario["config"]["fire"]["burn_duration_min"] = json!(1.0);
    let actual = plan(
        &landscape,
        &weather,
        &scenario,
        None,
        &deterministic_config(1),
    )
    .unwrap();

    assert_eq!(actual.burn_prob, vec![1.0, 0.0, 0.0]);
    assert!(actual.p50_min[1].is_infinite());
}

#[test]
fn caller_blocked_mask_prevents_crossing_a_contained_cell() {
    let (landscape, weather, scenario) = fixture(1, 3, 8, &[0; 3]);
    let actual = plan(
        &landscape,
        &weather,
        &scenario,
        Some(&[0, 1, 0]),
        &deterministic_config(1),
    )
    .unwrap();

    assert_eq!(actual.burn_prob, vec![1.0, 0.0, 0.0]);
    assert!(actual.p50_min[2].is_infinite());
}

#[test]
fn full_trust_disables_ros_noise() {
    let (mut landscape, weather, scenario) = fixture(5, 5, 8, &[0; 25]);
    landscape.insert(
        "trust".to_owned(),
        NpyArray::from_f32(vec![5, 5], &vec![1.0; 25]).unwrap(),
    );
    let with_ros_noise = PlannerConfig {
        members: 8,
        seed: 0xaced_01,
        noise: NoiseScales {
            wind_speed_ms: 0.0,
            wind_direction_deg: 0.0,
            moisture_fraction: 0.0,
            ros_log_sigma: 0.5,
        },
    };
    let without_ros_noise = PlannerConfig {
        noise: NoiseScales {
            ros_log_sigma: 0.0,
            ..with_ros_noise.noise.clone()
        },
        ..with_ros_noise.clone()
    };

    let actual = plan(
        &landscape,
        &weather,
        &scenario,
        None,
        &with_ros_noise,
    )
    .unwrap();
    let expected = plan(
        &landscape,
        &weather,
        &scenario,
        None,
        &without_ros_noise,
    )
    .unwrap();
    assert_eq!(actual, expected);
}
