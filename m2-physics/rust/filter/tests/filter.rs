use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use m2_engine::read_npz;
use m2_filter::{
    BlockAverageStub, FireModel, FilterConfig, Observation, Operator, SensorConfig, run_filter,
    write_trace_npz,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

#[derive(Clone)]
struct ToyFire {
    time: f64,
    mask: Vec<bool>,
    transitions: Vec<(f64, Vec<bool>)>,
}

impl FireModel for ToyFire {
    fn step(&mut self, t_min: f64) -> Result<(), String> {
        if !t_min.is_finite() || t_min < self.time {
            return Err("ToyFire cannot move backward in time".to_owned());
        }
        self.time = t_min;
        for (transition_time, next_mask) in &self.transitions {
            if *transition_time <= t_min {
                self.mask.clone_from(next_mask);
            }
        }
        Ok(())
    }

    fn fine_active_mask(&self) -> &[bool] {
        &self.mask
    }
}

fn static_fire(mask: &[bool]) -> ToyFire {
    ToyFire {
        time: 0.0,
        mask: mask.to_vec(),
        transitions: Vec::new(),
    }
}

fn observation(
    t_min_acquired: f64,
    latency_min: f64,
    mask: Vec<u8>,
    values: Vec<f32>,
    quality: Vec<f32>,
) -> Observation {
    let cells = mask.len();
    Observation {
        sensor: "block-average-stub".to_owned(),
        t_min_acquired,
        latency_min,
        footprint_m: 20.0,
        rows: 1,
        cols: cells,
        mask,
        values,
        quality,
    }
}

fn config(threshold: f64) -> FilterConfig {
    FilterConfig {
        seed: 20261219,
        observation_sigma: 0.2,
        resample_threshold_fraction: threshold,
    }
}

fn sensor_config(rows: usize, cols: usize) -> SensorConfig {
    SensorConfig {
        sensor: "block-average-stub".to_owned(),
        footprint_m: 20.0,
        latency_min: 0.0,
        rows,
        cols,
        mask: vec![1; rows * cols],
        quality: vec![1.0; rows * cols],
    }
}

#[test]
fn block_average_stub_returns_active_fraction_per_coarse_cell() {
    let operator = BlockAverageStub;
    let output = operator
        .observe(&[true, false, false, true], 2, 2, 3.0, &sensor_config(1, 1))
        .unwrap();

    assert_eq!(output.values, vec![0.5]);
    assert_eq!(output.t_min_acquired, 3.0);
    assert_eq!(output.mask, vec![1]);
}

#[test]
fn masked_values_do_not_change_particle_weights() {
    let models = vec![static_fire(&[false]), static_fire(&[true])];
    let masked = observation(0.0, 0.0, vec![0], vec![f32::NAN], vec![f32::NAN]);
    let output = run_filter(
        models,
        &[masked],
        &BlockAverageStub,
        &config(0.0),
        1,
        1,
    )
    .unwrap();

    assert_eq!(output.weights, vec![0.5, 0.5]);
    assert_eq!(output.ess, vec![2.0]);
    assert_eq!(output.burn_prob, vec![0.5]);
}

#[test]
fn delayed_observation_uses_acquisition_snapshot_after_resampling() {
    let active = vec![true];
    let inactive = vec![false];
    let first = ToyFire {
        time: 0.0,
        mask: inactive.clone(),
        transitions: vec![(1.0, active.clone()), (5.0, inactive.clone())],
    };
    let second = ToyFire {
        time: 0.0,
        mask: inactive,
        transitions: vec![(8.0, active)],
    };
    let observations = [
        observation(2.0, 8.0, vec![1], vec![1.0], vec![1.0]),
        observation(2.0, 10.0, vec![1], vec![0.0], vec![1.0]),
    ];
    let output = run_filter(
        vec![first, second],
        &observations,
        &BlockAverageStub,
        &config(0.8),
        1,
        1,
    )
    .unwrap();

    assert_eq!(output.delivery_times_min, vec![10.0, 12.0]);
    // After true systematic resampling replaces the ~0-weight particle at t=10,
    // both surviving clones match identically at t=12 (ESS = 2.0), so no second resample fires.
    assert_eq!(output.resampled, vec![1, 0]);
    assert!(output.weights[0] > output.weights[1]);
    assert!(output.burn_prob[0] < 1e-5);
    // Both clones are `first` (which turned inactive at t=5), so burn_prob stays 0.0 at t=12.
    assert!(output.burn_prob[1] < 1e-5);
}

#[test]
fn output_is_deterministic_for_fixed_seed_and_inputs() {
    let models = vec![static_fire(&[false]), static_fire(&[true])];
    let observation = observation(0.0, 0.0, vec![1], vec![0.7], vec![0.5]);
    let first = run_filter(
        models.clone(),
        std::slice::from_ref(&observation),
        &BlockAverageStub,
        &config(0.8),
        1,
        1,
    )
    .unwrap();
    let second = run_filter(
        models,
        &[observation],
        &BlockAverageStub,
        &config(0.8),
        1,
        1,
    )
    .unwrap();

    assert_eq!(first, second);
}

#[test]
fn trace_archive_contains_contract_keys_and_filter_arrays() {
    let models = vec![static_fire(&[true]), static_fire(&[false])];
    let observation = observation(0.0, 0.0, vec![1], vec![0.8], vec![1.0]);
    let filter_config = config(0.0);
    let output = run_filter(
        models,
        std::slice::from_ref(&observation),
        &BlockAverageStub,
        &filter_config,
        1,
        1,
    )
    .unwrap();
    let path: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("filter-trace-test.npz");
    write_trace_npz(
        &path,
        &output,
        &filter_config,
        std::slice::from_ref(&observation),
    )
    .unwrap();
    let arrays = read_npz(&path).unwrap();

    assert_eq!(arrays["state_t"].shape, vec![1, 1, 1]);
    assert_eq!(arrays["state_t"].dtype, "|i1");
    assert_eq!(arrays["arrival_min"].shape, vec![1, 1]);
    assert_eq!(arrays["units"].shape, vec![1, 0, 5]);
    assert_eq!(arrays["ensemble_active"].shape, vec![1, 2, 1, 1]);
    assert_eq!(arrays["burn_prob"].shape, vec![1, 1, 1]);
    assert_eq!(arrays["uncertainty"].shape, vec![1, 1, 1]);
    assert_eq!(arrays["weights"].shape, vec![1, 2]);

    let mut archive = ZipArchive::new(File::open(&path).unwrap()).unwrap();
    let mut metadata_json = String::new();
    archive
        .by_name("meta.json")
        .unwrap()
        .read_to_string(&mut metadata_json)
        .unwrap();
    let metadata: Value = serde_json::from_str(&metadata_json).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(&arrays["state_t"].data);
    hasher.update(&arrays["arrival_min"].data);
    let expected_hash = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    assert_eq!(metadata["run_hash"], expected_hash);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn models_must_match_grid_shape() {
    let result = run_filter(
        vec![static_fire(&[false, false])],
        &[observation(0.0, 0.0, vec![1], vec![0.0], vec![1.0])],
        &BlockAverageStub,
        &config(0.0),
        1,
        1,
    );

    assert!(result.is_err());
}
