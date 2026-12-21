use criterion::{criterion_group, criterion_main, Criterion};
use m2_engine::{run, NpyArray};
use serde_json::json;
use std::collections::HashMap;
use std::hint::black_box;
use std::time::Duration;

fn benchmark_rollout(criterion: &mut Criterion) {
    let rows = 64;
    let cols = 64;
    let ticks = 8;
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
            "valid_mask".to_owned(),
            NpyArray::new("|u1", vec![rows, cols], vec![1; cells]).unwrap(),
        ),
        (
            "water_mask".to_owned(),
            NpyArray::new("|u1", vec![rows, cols], vec![0; cells]).unwrap(),
        ),
    ]);
    let weather = HashMap::from([
        (
            "t_min".to_owned(),
            NpyArray::from_f32(
                vec![ticks],
                &(0..ticks)
                    .map(|tick| tick as f64 * 10.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        ("wind_speed_ms".to_owned(), NpyArray::from_f32(vec![ticks], &vec![3.0; ticks]).unwrap()),
        ("wind_to_deg".to_owned(), NpyArray::from_f32(vec![ticks], &vec![180.0; ticks]).unwrap()),
    ]);
    let scenario = json!({
        "seed": 2026,
        "config": {
            "grid": {"rows": rows, "cols": cols, "cell_m": 10.0, "dt_min": 10.0},
            "fire": {"ellipse_lbr": 2.0, "burn_duration_min": 60.0},
            "spotting": {"enabled": false},
        },
        "ignitions": [{"row": rows / 2, "col": cols / 2, "t_min": 0.0}],
        "units": [],
    });
    let mut group = criterion.benchmark_group("rollout");
    group.measurement_time(Duration::from_secs(6));
    group.bench_function("64x64/8-ticks", |bencher| {
        bencher.iter(|| {
            black_box(
                run(
                    black_box(&landscape),
                    black_box(&weather),
                    black_box(&scenario),
                    &[],
                )
                .unwrap(),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, benchmark_rollout);
criterion_main!(benches);
