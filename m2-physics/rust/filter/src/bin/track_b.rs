use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use m2_engine::{BURNING, NpyArray, SimulationState, ignite_initial, init, normal, step, uniform};
use m2_filter::{BlockAverageStub, FilterConfig, FireModel, Observation, Operator, SensorConfig, run_filter};
use serde_json::{Value, json};

const STREAM_TRUTH_SPEED: u64 = 0x4d32_5401;
const STREAM_TRUTH_DIRECTION: u64 = 0x4d32_5402;
const STREAM_PRIOR_SPEED: u64 = 0x4d32_5001;
const STREAM_PRIOR_DIRECTION: u64 = 0x4d32_5002;
const STREAM_CLOUD_GAP: u64 = 0x4d32_4301;
const METRICS_HEADER: &str = "setting_id,coarse_block_cells,delivery_latency_min,cloud_gap_probability,arm,seed,active_iou_mean,arrival_mae_min,arrival_mae_quantized_min,arrival_missed_fraction,truth_reached_cells,brier_score,ece_10_bin,ess_min_fraction,ess_mean_fraction,ess_below_0_1_frames,resampling_events,scheduled_frames,sensor_frames_available,low_ess_warning\n";

#[derive(Clone, Debug)]
struct ExperimentConfig {
    coarse_blocks: Vec<usize>,
    latencies_min: Vec<f64>,
    cloud_gap_probabilities: Vec<f64>,
    seeds: Vec<u64>,
    rows: usize,
    cols: usize,
    cell_m: f64,
    dt_min: f64,
    weather_intervals: usize,
    ensemble_members: usize,
    burn_duration_min: f64,
    base_wind_speed_ms: f64,
    truth_wind_speed_sigma_ms: f64,
    prior_wind_speed_sigma_ms: f64,
    truth_wind_direction_sigma_deg: f64,
    prior_wind_direction_sigma_deg: f64,
    observation_sigma: f64,
    resample_threshold_fraction: f64,
}

#[derive(Clone)]
struct EngineParticle {
    state: SimulationState,
    weather_times_min: Vec<f64>,
    dt_min: f64,
    next_tick: usize,
    current_time_min: f64,
    active_mask: Vec<bool>,
}

impl EngineParticle {
    fn new(
        landscape: &HashMap<String, NpyArray>,
        weather: &HashMap<String, NpyArray>,
        scenario: &Value,
        dt_min: f64,
    ) -> Result<Self, String> {
        let mut state = init(landscape, weather, scenario)?;
        // Activate t=0 ignitions so step(0.0) exposes the true initial burning state
        // instead of returning an empty mask until tick 0 completes at t=dt_min.
        ignite_initial(&mut state)?;
        let weather_times_min = weather
            .get("t_min")
            .ok_or_else(|| "weather is missing t_min".to_owned())?
            .values_f64()?;
        let active_mask = state.state.iter().map(|value| *value == BURNING).collect();
        Ok(Self {
            state,
            weather_times_min,
            dt_min,
            next_tick: 0,
            current_time_min: 0.0,
            active_mask,
        })
    }

    fn refresh_active_mask(&mut self) {
        self.active_mask = self.state.state.iter().map(|value| *value == BURNING).collect();
    }
}

impl FireModel for EngineParticle {
    fn step(&mut self, t_min: f64) -> Result<(), String> {
        if !t_min.is_finite() || t_min < self.current_time_min {
            return Err("Track B engine particle cannot move backward or to non-finite time".to_owned());
        }
        while let Some(start_time) = self.weather_times_min.get(self.next_tick).copied() {
            if start_time + self.dt_min > t_min + 1e-9 {
                break;
            }
            step(&mut self.state, &[], self.next_tick)?;
            self.next_tick += 1;
            self.refresh_active_mask();
        }
        self.current_time_min = t_min;
        Ok(())
    }

    fn fine_active_mask(&self) -> &[bool] {
        &self.active_mask
    }
}

#[derive(Clone, Debug)]
struct RunMetrics {
    active_iou_mean: f64,
    arrival_mae_min: f64,
    arrival_mae_quantized_min: f64,
    arrival_missed_fraction: f64,
    truth_reached_cells: usize,
    brier_score: f64,
    ece_10_bin: f64,
    ess_min_fraction: f64,
    ess_mean_fraction: f64,
    ess_below_0_1_frames: usize,
    resampling_events: usize,
    scheduled_frames: usize,
    sensor_frames_available: usize,
}

fn main() {
    if let Err(error) = run_cli(std::env::args().skip(1).collect()) {
        eprintln!("track_b: {error}");
        std::process::exit(1);
    }
}

fn run_cli(args: Vec<String>) -> Result<(), String> {
    let mut config_path = None;
    let mut output_dir = None;
    let mut index = 0;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{} requires a path", args[index]))?;
        match args[index].as_str() {
            "--config" => config_path = Some(PathBuf::from(value)),
            "--out" => output_dir = Some(PathBuf::from(value)),
            flag => return Err(format!("unknown argument: {flag}")),
        }
        index += 2;
    }
    let config_path = config_path.ok_or_else(|| "--config is required".to_owned())?;
    let output_dir = output_dir.ok_or_else(|| "--out is required".to_owned())?;
    let config_text = fs::read_to_string(&config_path)
        .map_err(|error| format!("read {}: {error}", config_path.display()))?;
    let config_value: Value = serde_json::from_str(&config_text)
        .map_err(|error| format!("parse {}: {error}", config_path.display()))?;
    let config = parse_config(&config_value)?;
    let metrics = run_campaign(&config)?;
    write_results(&output_dir, &metrics)?;
    println!(
        "Track B completed: {} paired seed/design/arm rows, {} evaluation seeds, output {}",
        metrics.len(),
        config.seeds.len(),
        output_dir.display()
    );
    Ok(())
}

fn parse_config(root: &Value) -> Result<ExperimentConfig, String> {
    let design = required(root, "design")?;
    let simulation = required(root, "simulation")?;
    let arms = required(design, "arms")?
        .as_array()
        .ok_or_else(|| "arms must be an array".to_owned())?;
    if arms.len() != 2
        || arms[0].as_str() != Some("no_assimilation")
        || arms[1].as_str() != Some("filter")
    {
        return Err("Track B arms must be no_assimilation followed by filter".to_owned());
    }
    let coarse_blocks = usize_array(required(design, "coarse_block_cells")?, "coarse_block_cells")?;
    let latencies_min = number_array(required(design, "delivery_latency_min")?, "delivery_latency_min")?;
    let cloud_gap_probabilities =
        number_array(required(design, "cloud_gap_probability")?, "cloud_gap_probability")?;
    let seeds = u64_array(required(design, "evaluation_seeds")?, "evaluation_seeds")?;
    let config = ExperimentConfig {
        coarse_blocks,
        latencies_min,
        cloud_gap_probabilities,
        seeds,
        rows: usize_value(required(simulation, "rows")?, "rows")?,
        cols: usize_value(required(simulation, "cols")?, "cols")?,
        cell_m: number_value(required(simulation, "cell_m")?, "cell_m")?,
        dt_min: number_value(required(simulation, "dt_min")?, "dt_min")?,
        weather_intervals: usize_value(required(simulation, "weather_intervals")?, "weather_intervals")?,
        ensemble_members: usize_value(required(simulation, "ensemble_members")?, "ensemble_members")?,
        burn_duration_min: number_value(required(simulation, "burn_duration_min")?, "burn_duration_min")?,
        base_wind_speed_ms: number_value(required(simulation, "base_wind_speed_ms")?, "base_wind_speed_ms")?,
        truth_wind_speed_sigma_ms: number_value(
            required(simulation, "truth_wind_speed_sigma_ms")?,
            "truth_wind_speed_sigma_ms",
        )?,
        prior_wind_speed_sigma_ms: number_value(
            required(simulation, "prior_wind_speed_sigma_ms")?,
            "prior_wind_speed_sigma_ms",
        )?,
        truth_wind_direction_sigma_deg: number_value(
            required(simulation, "truth_wind_direction_sigma_deg")?,
            "truth_wind_direction_sigma_deg",
        )?,
        prior_wind_direction_sigma_deg: number_value(
            required(simulation, "prior_wind_direction_sigma_deg")?,
            "prior_wind_direction_sigma_deg",
        )?,
        observation_sigma: number_value(
            required(simulation, "observation_sigma_active_fraction")?,
            "observation_sigma_active_fraction",
        )?,
        resample_threshold_fraction: number_value(
            required(simulation, "resample_threshold_fraction")?,
            "resample_threshold_fraction",
        )?,
    };
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &ExperimentConfig) -> Result<(), String> {
    if config.rows == 0
        || config.cols == 0
        || config.weather_intervals < 2
        || config.ensemble_members < 2
        || config.cell_m <= 0.0
        || config.dt_min <= 0.0
        || config.burn_duration_min <= 0.0
        || config.observation_sigma <= 0.0
        || config.base_wind_speed_ms < 0.0
        || config.truth_wind_speed_sigma_ms < 0.0
        || config.prior_wind_speed_sigma_ms < 0.0
        || config.truth_wind_direction_sigma_deg < 0.0
        || config.prior_wind_direction_sigma_deg < 0.0
        || !(0.0..=1.0).contains(&config.resample_threshold_fraction)
    {
        return Err("simulation dimensions and scales are outside their valid ranges".to_owned());
    }
    if config.coarse_blocks != [2, 4]
        || config.latencies_min != [0.0, 10.0]
        || config.cloud_gap_probabilities != [0.0, 0.5]
    {
        return Err("Track B must retain its predeclared 2x2/4x4, 0/10 minute, 0/0.5 design".to_owned());
    }
    if config.rows % 4 != 0 || config.cols % 4 != 0 {
        return Err("grid dimensions must divide evenly by both coarse block sizes".to_owned());
    }
    if config.seeds.len() != 12 {
        return Err("Track B requires the 12 predeclared evaluation seeds".to_owned());
    }
    let mut unique_seeds = config.seeds.clone();
    unique_seeds.sort_unstable();
    unique_seeds.dedup();
    if unique_seeds.len() != config.seeds.len() {
        return Err("evaluation seed list contains duplicates".to_owned());
    }
    for probability in &config.cloud_gap_probabilities {
        if !(0.0..=1.0).contains(probability) {
            return Err("cloud-gap probabilities must be in [0,1]".to_owned());
        }
    }
    Ok(())
}

fn run_campaign(
    config: &ExperimentConfig,
) -> Result<Vec<(usize, usize, f64, f64, u64, String, RunMetrics)>, String> {
    let operator = BlockAverageStub;
    let mut rows = Vec::new();
    for &coarse_block in &config.coarse_blocks {
        for &latency_min in &config.latencies_min {
            for &cloud_gap_probability in &config.cloud_gap_probabilities {
                let setting_id = setting_id(coarse_block, latency_min, cloud_gap_probability);
                for &seed in &config.seeds {
                    let (landscape, truth_weather, scenario) = make_world(config, seed)?;
                    let (truth_masks, truth_arrival) =
                        truth_reference(config, &landscape, &truth_weather, &scenario)?;
                    let coarse_rows = config.rows / coarse_block;
                    let coarse_cols = config.cols / coarse_block;
                    let sensor = SensorConfig {
                        sensor: "synthetic-block-average".to_owned(),
                        footprint_m: config.cell_m * coarse_block as f64,
                        latency_min,
                        rows: coarse_rows,
                        cols: coarse_cols,
                        mask: vec![1; coarse_rows * coarse_cols],
                        quality: vec![1.0; coarse_rows * coarse_cols],
                    };
                    let observations = make_observations(
                        config,
                        seed,
                        cloud_gap_probability,
                        &sensor,
                        &truth_masks,
                        &operator,
                    )?;
                    let models = make_prior_models(config, seed, &landscape, &scenario)?;
                    let filter_config = FilterConfig {
                        seed,
                        observation_sigma: config.observation_sigma,
                        resample_threshold_fraction: config.resample_threshold_fraction,
                    };
                    for (arm, arm_observations) in [
                        ("no_assimilation", no_assimilation_observations(&observations)),
                        ("filter", observations.clone()),
                    ] {
                        let output = run_filter(
                            models.clone(),
                            &arm_observations,
                            &operator,
                            &filter_config,
                            config.rows,
                            config.cols,
                        )?;
                        let metrics = measure(
                            &output,
                            &truth_masks,
                            &truth_arrival,
                            config,
                            observations.len(),
                            observations
                                .iter()
                                .filter(|observation| observation.mask.iter().any(|value| *value != 0))
                                .count(),
                        )?;
                        rows.push((
                            setting_id,
                            coarse_block,
                            latency_min,
                            cloud_gap_probability,
                            seed,
                            arm.to_owned(),
                            metrics,
                        ));
                    }
                }
            }
        }
    }
    Ok(rows)
}

fn make_world(
    config: &ExperimentConfig,
    seed: u64,
) -> Result<(HashMap<String, NpyArray>, HashMap<String, NpyArray>, Value), String> {
    let cells = config.rows * config.cols;
    let landscape = HashMap::from([
        ("fuel_id".to_owned(), NpyArray::from_i8(vec![config.rows, config.cols], &vec![1; cells])?),
        (
            "fuel_load_kgm2".to_owned(),
            NpyArray::from_f32(vec![config.rows, config.cols], &vec![0.4; cells])?,
        ),
        (
            "slope_rad".to_owned(),
            NpyArray::from_f32(vec![config.rows, config.cols], &vec![0.0; cells])?,
        ),
        (
            "aspect_rad".to_owned(),
            NpyArray::from_f32(vec![config.rows, config.cols], &vec![0.0; cells])?,
        ),
        (
            "m_dead".to_owned(),
            NpyArray::from_f32(vec![config.rows, config.cols], &vec![0.05; cells])?,
        ),
        ("valid_mask".to_owned(), NpyArray::from_i8(vec![config.rows, config.cols], &vec![1; cells])?),
        ("water_mask".to_owned(), NpyArray::from_i8(vec![config.rows, config.cols], &vec![0; cells])?),
    ]);

    let mut times = Vec::with_capacity(config.weather_intervals);
    let mut wind_speed = Vec::with_capacity(config.weather_intervals);
    let mut wind_direction = Vec::with_capacity(config.weather_intervals);
    for tick in 0..config.weather_intervals {
        times.push(tick as f64 * config.dt_min);
        let speed_noise = normal(seed, tick as u64, 0, STREAM_TRUTH_SPEED, STREAM_TRUTH_SPEED + 1)?;
        let direction_noise =
            normal(seed, tick as u64, 0, STREAM_TRUTH_DIRECTION, STREAM_TRUTH_DIRECTION + 1)?;
        wind_speed.push((config.base_wind_speed_ms + config.truth_wind_speed_sigma_ms * speed_noise).max(0.0));
        wind_direction.push((90.0 + config.truth_wind_direction_sigma_deg * direction_noise).rem_euclid(360.0));
    }
    let weather = make_weather(config, &times, &wind_speed, &wind_direction)?;
    let scenario = json!({
        "id": format!("track-b-{seed}"),
        "seed": seed,
        "config": {
            "grid": {
                "rows": config.rows,
                "cols": config.cols,
                "cell_m": config.cell_m,
                "dt_min": config.dt_min
            },
            "fire": {
                "ellipse_lbr": 2.0,
                "burn_duration_min": config.burn_duration_min
            },
            "spotting": { "enabled": false },
            "noise": {},
            "objective": {}
        },
        "ignitions": [{
            "row": config.rows / 2,
            "col": config.cols / 2,
            "t_min": 0.0
        }],
        "units": []
    });
    Ok((landscape, weather, scenario))
}

fn make_weather(
    config: &ExperimentConfig,
    times: &[f64],
    wind_speed: &[f64],
    wind_direction: &[f64],
) -> Result<HashMap<String, NpyArray>, String> {
    let ticks = config.weather_intervals;
    if times.len() != ticks || wind_speed.len() != ticks || wind_direction.len() != ticks {
        return Err("weather arrays do not match configured interval count".to_owned());
    }
    Ok(HashMap::from([
        ("t_min".to_owned(), f64_array(vec![ticks], times)?),
        ("wind_speed_ms".to_owned(), NpyArray::from_f32(vec![ticks], wind_speed)?),
        ("wind_to_deg".to_owned(), NpyArray::from_f32(vec![ticks], wind_direction)?),
    ]))
}

fn make_prior_models(
    config: &ExperimentConfig,
    seed: u64,
    landscape: &HashMap<String, NpyArray>,
    scenario: &Value,
) -> Result<Vec<EngineParticle>, String> {
    let mut models = Vec::with_capacity(config.ensemble_members);
    let times: Vec<f64> = (0..config.weather_intervals)
        .map(|tick| tick as f64 * config.dt_min)
        .collect();
    for member in 0..config.ensemble_members {
        let member_seed = seed ^ (member as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut speeds = Vec::with_capacity(config.weather_intervals);
        let mut directions = Vec::with_capacity(config.weather_intervals);
        for tick in 0..config.weather_intervals {
            let speed_noise = normal(
                member_seed,
                tick as u64,
                0,
                STREAM_PRIOR_SPEED,
                STREAM_PRIOR_SPEED + 1,
            )?;
            let direction_noise = normal(
                member_seed,
                tick as u64,
                0,
                STREAM_PRIOR_DIRECTION,
                STREAM_PRIOR_DIRECTION + 1,
            )?;
            speeds.push(
                (config.base_wind_speed_ms + config.prior_wind_speed_sigma_ms * speed_noise).max(0.0),
            );
            directions.push(
                (90.0 + config.prior_wind_direction_sigma_deg * direction_noise).rem_euclid(360.0),
            );
        }
        let weather = make_weather(config, &times, &speeds, &directions)?;
        models.push(EngineParticle::new(landscape, &weather, scenario, config.dt_min)?);
    }
    Ok(models)
}

fn truth_reference(
    config: &ExperimentConfig,
    landscape: &HashMap<String, NpyArray>,
    weather: &HashMap<String, NpyArray>,
    scenario: &Value,
) -> Result<(BTreeMap<i64, Vec<bool>>, Vec<f64>), String> {
    let mut model = EngineParticle::new(landscape, weather, scenario, config.dt_min)?;
    let mut masks = BTreeMap::new();
    for tick in 0..=config.weather_intervals {
        let time = (tick as f64 * config.dt_min).round() as i64;
        model.step(time as f64)?;
        masks.insert(time, model.fine_active_mask().to_vec());
    }
    Ok((masks, model.state.arrival_min.clone()))
}

#[allow(clippy::too_many_arguments)]
fn make_observations<O: Operator>(
    config: &ExperimentConfig,
    seed: u64,
    cloud_gap_probability: f64,
    sensor: &SensorConfig,
    truth_masks: &BTreeMap<i64, Vec<bool>>,
    operator: &O,
) -> Result<Vec<Observation>, String> {
    let mut observations = Vec::with_capacity(config.weather_intervals);
    for frame in 0..config.weather_intervals {
        let time = frame as f64 * config.dt_min;
        let mask = truth_masks
            .get(&(time.round() as i64))
            .ok_or_else(|| "truth mask missing for scheduled acquisition".to_owned())?;
        let observation = operator.observe(mask, config.rows, config.cols, time, sensor)?;
        // Decouple cloud-gap RNG from coarse_block so missingness is strictly paired (CRN) across resolutions.
        let dropped = uniform(seed, frame as u64, 0, STREAM_CLOUD_GAP)
            < cloud_gap_probability;
        let mut observation = observation;
        if dropped {
            observation.mask.fill(0);
            observation.values.fill(f32::NAN);
            observation.quality.fill(f32::NAN);
        }
        observations.push(observation);
    }
    Ok(observations)
}

fn no_assimilation_observations(observations: &[Observation]) -> Vec<Observation> {
    observations
        .iter()
        .cloned()
        .map(|mut observation| {
            observation.mask.fill(0);
            observation.values.fill(f32::NAN);
            observation.quality.fill(f32::NAN);
            observation
        })
        .collect()
}

fn measure(
    output: &m2_filter::FilterOutput,
    truth_masks: &BTreeMap<i64, Vec<bool>>,
    truth_arrival: &[f64],
    config: &ExperimentConfig,
    scheduled_frames: usize,
    observed_frames: usize,
) -> Result<RunMetrics, String> {
    let cells = config.rows * config.cols;
    if output.burn_prob.len() != output.delivery_times_min.len() * cells
        || output.ess.len() != output.delivery_times_min.len()
        || output.resampled.len() != output.delivery_times_min.len()
        || truth_arrival.len() != cells
    {
        return Err("filter output or truth arrays have inconsistent shapes".to_owned());
    }
    // Evaluate latency=0 and latency=10 on the exact same common delivery window
    // [max_latency, (weather_intervals - 1) * dt_min] so neither arm gains extra frames.
    let eval_start = config
        .latencies_min
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let eval_end = (config.weather_intervals.saturating_sub(1)) as f64 * config.dt_min;
    let eval_frames: Vec<(usize, f64)> = output
        .delivery_times_min
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, t)| *t >= eval_start - 1e-9 && *t <= eval_end + 1e-9)
        .collect();
    if eval_frames.is_empty() {
        return Err("filter emitted no evaluable delivery frames in common window".to_owned());
    }
    let mut iou_sum = 0.0;
    let mut brier_sum = 0.0;
    let mut scored_cells = 0usize;
    let mut bins = vec![(0.0_f64, 0.0_f64, 0usize); 10];
    for &(frame, time) in &eval_frames {
        let truth = truth_masks
            .get(&(time.round() as i64))
            .ok_or_else(|| format!("no truth state for delivery time {time}"))?;
        let probabilities = &output.burn_prob[frame * cells..(frame + 1) * cells];
        iou_sum += active_iou(probabilities, truth)?;
        for (probability, actual) in probabilities.iter().zip(truth) {
            let probability = *probability as f64;
            let observed = f64::from(*actual);
            brier_sum += (probability - observed).powi(2);
            let bin = ((probability * 10.0).floor() as usize).min(9);
            bins[bin].0 += probability;
            bins[bin].1 += observed;
            bins[bin].2 += 1;
            scored_cells += 1;
        }
    }
    if scored_cells == 0 {
        return Err("filter emitted no evaluable delivery frames".to_owned());
    }

    let ece = bins
        .iter()
        .filter(|(_, _, count)| *count > 0)
        .map(|(predicted, observed, count)| {
            *count as f64 / scored_cells as f64
                * (predicted / *count as f64 - observed / *count as f64).abs()
        })
        .sum::<f64>();
    let mut arrival_absolute_error = 0.0;
    let mut arrival_quantized_error = 0.0;
    let mut truth_reached_cells = 0usize;
    let mut missed_cells = 0usize;
    let miss_penalty_min = (config.weather_intervals as f64 + 1.0) * config.dt_min;
    for (index, truth_time) in truth_arrival.iter().enumerate() {
        if !truth_time.is_finite() || *truth_time > eval_end + 1e-9 {
            continue;
        }
        truth_reached_cells += 1;
        // Quantize continuous truth arrival onto the same delivery-time grid as filter output.
        let truth_quantized = eval_frames
            .iter()
            .map(|(_, t)| *t)
            .find(|t| *t >= *truth_time - 1e-9)
            .unwrap_or(eval_end);
        let raw_estimated = output.arrival_min[index] as f64;
        if raw_estimated.is_finite() && raw_estimated <= eval_end + 1e-9 {
            let estimated = raw_estimated.max(eval_start);
            arrival_absolute_error += (estimated - truth_time).abs();
            arrival_quantized_error += (estimated - truth_quantized).abs();
        } else {
            missed_cells += 1;
            arrival_absolute_error += (miss_penalty_min - truth_time).max(0.0);
            arrival_quantized_error += (miss_penalty_min - truth_quantized).max(0.0);
        }
    }
    if truth_reached_cells == 0 {
        return Err("truth fire did not reach any cell".to_owned());
    }
    let ess_min = eval_frames
        .iter()
        .map(|(frame, _)| output.ess[*frame])
        .fold(f32::INFINITY, f32::min) as f64;
    let ess_mean = eval_frames
        .iter()
        .map(|(frame, _)| output.ess[*frame] as f64)
        .sum::<f64>()
        / eval_frames.len() as f64;
    let ess_min_fraction = ess_min / config.ensemble_members as f64;
    let ess_mean_fraction = ess_mean / config.ensemble_members as f64;
    let ess_below_0_1_frames = eval_frames
        .iter()
        .filter(|(frame, _)| output.ess[*frame] < 0.1 * config.ensemble_members as f32)
        .count();
    let resampling_events = eval_frames
        .iter()
        .filter(|(frame, _)| output.resampled[*frame] != 0)
        .count();
    Ok(RunMetrics {
        active_iou_mean: iou_sum / eval_frames.len() as f64,
        arrival_mae_min: arrival_absolute_error / truth_reached_cells as f64,
        arrival_mae_quantized_min: arrival_quantized_error / truth_reached_cells as f64,
        arrival_missed_fraction: missed_cells as f64 / truth_reached_cells as f64,
        truth_reached_cells,
        brier_score: brier_sum / scored_cells as f64,
        ece_10_bin: ece,
        ess_min_fraction,
        ess_mean_fraction,
        ess_below_0_1_frames,
        resampling_events,
        scheduled_frames,
        sensor_frames_available: observed_frames,
    })
}

fn active_iou(probabilities: &[f32], truth: &[bool]) -> Result<f64, String> {
    if probabilities.len() != truth.len() {
        return Err("probability mask does not match truth mask".to_owned());
    }
    let mut intersection = 0usize;
    let mut union = 0usize;
    for (probability, actual) in probabilities.iter().zip(truth) {
        let predicted = *probability >= 0.5;
        intersection += usize::from(predicted && *actual);
        union += usize::from(predicted || *actual);
    }
    Ok(if union == 0 { 1.0 } else { intersection as f64 / union as f64 })
}

fn write_results(
    output_dir: &Path,
    rows: &[(usize, usize, f64, f64, u64, String, RunMetrics)],
) -> Result<(), String> {
    fs::create_dir_all(output_dir)
        .map_err(|error| format!("create {}: {error}", output_dir.display()))?;
    let mut detail = String::from(METRICS_HEADER);
    for (setting, block, latency, gap, seed, arm, metrics) in rows {
        let low_ess_warning = metrics.ess_below_0_1_frames > 0;
        detail.push_str(&format!(
            "{setting},{block},{latency:.1},{gap:.1},{arm},{seed},{:.6},{:.6},{:.6},{:.6},{},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{}\n",
            metrics.active_iou_mean,
            metrics.arrival_mae_min,
            metrics.arrival_mae_quantized_min,
            metrics.arrival_missed_fraction,
            metrics.truth_reached_cells,
            metrics.brier_score,
            metrics.ece_10_bin,
            metrics.ess_min_fraction,
            metrics.ess_mean_fraction,
            metrics.ess_below_0_1_frames,
            metrics.resampling_events,
            metrics.scheduled_frames,
            metrics.sensor_frames_available,
            low_ess_warning,
        ));
    }
    fs::write(output_dir.join("metrics.csv"), detail)
        .map_err(|error| format!("write metrics.csv: {error}"))?;

    let mut groups: BTreeMap<(usize, String), Vec<&RunMetrics>> = BTreeMap::new();
    for (_, block, latency, gap, _, arm, metrics) in rows {
        groups
            .entry((setting_id(*block, *latency, *gap), arm.clone()))
            .or_default()
            .push(metrics);
    }
    let mut summary = String::from(
        "setting_id,coarse_block_cells,delivery_latency_min,cloud_gap_probability,arm,seed_count,active_iou_mean,arrival_mae_min,arrival_mae_quantized_min,arrival_missed_fraction,brier_score,ece_10_bin,ess_min_fraction_mean,ess_mean_fraction_mean,runs_with_low_ess,resampling_events_mean\n",
    );
    for ((setting, arm), group) in groups {
        let block = if setting & 4 == 0 { 2 } else { 4 };
        let latency = if setting & 2 == 0 { 0.0 } else { 10.0 };
        let gap = if setting & 1 == 0 { 0.0 } else { 0.5 };
        let mean = |select: fn(&RunMetrics) -> f64| {
            group.iter().map(|metrics| select(metrics)).sum::<f64>() / group.len() as f64
        };
        let low_ess_runs = group
            .iter()
            .filter(|metrics| metrics.ess_below_0_1_frames > 0)
            .count();
        summary.push_str(&format!(
            "{setting},{block},{latency:.1},{gap:.1},{arm},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{:.6}\n",
            group.len(),
            mean(|metrics| metrics.active_iou_mean),
            mean(|metrics| metrics.arrival_mae_min),
            mean(|metrics| metrics.arrival_mae_quantized_min),
            mean(|metrics| metrics.arrival_missed_fraction),
            mean(|metrics| metrics.brier_score),
            mean(|metrics| metrics.ece_10_bin),
            mean(|metrics| metrics.ess_min_fraction),
            mean(|metrics| metrics.ess_mean_fraction),
            low_ess_runs,
            mean(|metrics| metrics.resampling_events as f64),
        ));
    }
    fs::write(output_dir.join("summary.csv"), summary)
        .map_err(|error| format!("write summary.csv: {error}"))?;
    Ok(())
}

fn setting_id(block: usize, latency: f64, gap: f64) -> usize {
    let block_bit = usize::from(block == 4);
    let latency_bit = usize::from(latency > 0.0);
    let gap_bit = usize::from(gap > 0.0);
    (block_bit << 2) | (latency_bit << 1) | gap_bit
}

fn f64_array(shape: Vec<usize>, values: &[f64]) -> Result<NpyArray, String> {
    let data: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    NpyArray::new("<f8", shape, data)
}

fn required<'a>(parent: &'a Value, key: &str) -> Result<&'a Value, String> {
    parent.get(key).ok_or_else(|| format!("config is missing {key}"))
}

fn usize_value(value: &Value, label: &str) -> Result<usize, String> {
    let value = value.as_u64().ok_or_else(|| format!("{label} must be a nonnegative integer"))?;
    usize::try_from(value).map_err(|_| format!("{label} is too large"))
}

fn number_value(value: &Value, label: &str) -> Result<f64, String> {
    let value = value.as_f64().ok_or_else(|| format!("{label} must be numeric"))?;
    if !value.is_finite() {
        return Err(format!("{label} must be finite"));
    }
    Ok(value)
}

fn usize_array(value: &Value, label: &str) -> Result<Vec<usize>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?
        .iter()
        .map(|value| usize_value(value, label))
        .collect()
}

fn number_array(value: &Value, label: &str) -> Result<Vec<f64>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?
        .iter()
        .map(|value| number_value(value, label))
        .collect()
}

fn u64_array(value: &Value, label: &str) -> Result<Vec<u64>, String> {
    value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?
        .iter()
        .map(|value| value.as_u64().ok_or_else(|| format!("{label} entries must be uint64")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predeclared_design_has_eight_factorial_settings_and_twelve_seeds() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../simulation/track_b_config.json");
        let config: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let config = parse_config(&config).unwrap();
        let mut settings = std::collections::BTreeSet::new();
        for block in &config.coarse_blocks {
            for latency in &config.latencies_min {
                for gap in &config.cloud_gap_probabilities {
                    settings.insert(setting_id(*block, *latency, *gap));
                }
            }
        }
        assert_eq!(settings.len(), 8);
        assert_eq!(config.seeds.len(), 12);
    }

    #[test]
    fn empty_union_iou_is_one_and_complete_miss_is_zero() {
        assert_eq!(active_iou(&[0.0, 0.0], &[false, false]).unwrap(), 1.0);
        assert_eq!(active_iou(&[0.0, 0.0], &[true, false]).unwrap(), 0.0);
    }

    #[test]
    fn setting_identifiers_are_unique_for_all_eight_factorial_cells() {
        let mut ids = std::collections::BTreeSet::new();
        for block in [2, 4] {
            for latency in [0.0, 10.0] {
                for gap in [0.0, 0.5] {
                    ids.insert(setting_id(block, latency, gap));
                }
            }
        }
        assert_eq!(ids, (0..8).collect());
    }

    #[test]
    fn scoring_reports_missed_arrivals_and_calibration() {
        let output = m2_filter::FilterOutput {
            rows: 1,
            cols: 2,
            members: 4,
            delivery_times_min: vec![10.0],
            state_t: vec![1, 0],
            arrival_min: vec![f32::INFINITY, f32::INFINITY],
            ensemble_active: vec![],
            weights: vec![],
            burn_prob: vec![0.8, 0.2],
            uncertainty: vec![],
            ess: vec![0.25],
            resampled: vec![1],
        };
        let truth_masks = BTreeMap::from([(10, vec![true, false])]);
        let config = ExperimentConfig {
            coarse_blocks: vec![2, 4],
            latencies_min: vec![0.0, 10.0],
            cloud_gap_probabilities: vec![0.0, 0.5],
            seeds: (31_001..31_013).collect(),
            rows: 1,
            cols: 2,
            cell_m: 10.0,
            dt_min: 10.0,
            weather_intervals: 6,
            ensemble_members: 4,
            burn_duration_min: 30.0,
            base_wind_speed_ms: 2.0,
            truth_wind_speed_sigma_ms: 0.4,
            prior_wind_speed_sigma_ms: 0.6,
            truth_wind_direction_sigma_deg: 15.0,
            prior_wind_direction_sigma_deg: 20.0,
            observation_sigma: 0.15,
            resample_threshold_fraction: 0.5,
        };
        let metrics = measure(
            &output,
            &truth_masks,
            &[4.0, f64::INFINITY],
            &config,
            1,
            1,
        )
        .unwrap();
        assert_eq!(metrics.active_iou_mean, 1.0);
        assert_eq!(metrics.arrival_mae_min, 66.0);
        assert_eq!(metrics.arrival_mae_quantized_min, 60.0);
        assert_eq!(metrics.arrival_missed_fraction, 1.0);
        assert!((metrics.brier_score - 0.04).abs() < 1e-6);
        assert!((metrics.ece_10_bin - 0.2).abs() < 1e-6);
        assert_eq!(metrics.ess_min_fraction, 0.0625);
        assert_eq!(metrics.ess_below_0_1_frames, 1);
        assert_eq!(metrics.resampling_events, 1);
    }

    #[test]
    fn engine_particle_activates_t0_ignition_without_advancing_tick_zero() {
        let config = ExperimentConfig {
            coarse_blocks: vec![2, 4],
            latencies_min: vec![0.0, 10.0],
            cloud_gap_probabilities: vec![0.0, 0.5],
            seeds: (31_001..31_013).collect(),
            rows: 8,
            cols: 8,
            cell_m: 10.0,
            dt_min: 10.0,
            weather_intervals: 3,
            ensemble_members: 4,
            burn_duration_min: 30.0,
            base_wind_speed_ms: 2.0,
            truth_wind_speed_sigma_ms: 0.4,
            prior_wind_speed_sigma_ms: 0.6,
            truth_wind_direction_sigma_deg: 15.0,
            prior_wind_direction_sigma_deg: 20.0,
            observation_sigma: 0.15,
            resample_threshold_fraction: 0.5,
        };
        let (landscape, weather, scenario) = make_world(&config, 31_001).unwrap();
        let mut particle = EngineParticle::new(&landscape, &weather, &scenario, config.dt_min).unwrap();
        particle.step(0.0).unwrap();
        let ign_idx = (config.rows / 2) * config.cols + (config.cols / 2);
        assert!(particle.fine_active_mask()[ign_idx], "ignition cell must be active at t=0.0");
        assert_eq!(particle.next_tick, 0, "step(0.0) must not advance tick 0");
        assert_eq!(particle.state.arrival_min[ign_idx], 0.0);
    }

    #[test]
    fn measure_scores_latency_0_and_10_on_common_window() {
        let config = ExperimentConfig {
            coarse_blocks: vec![2, 4],
            latencies_min: vec![0.0, 10.0],
            cloud_gap_probabilities: vec![0.0, 0.5],
            seeds: (31_001..31_013).collect(),
            rows: 1,
            cols: 2,
            cell_m: 10.0,
            dt_min: 10.0,
            weather_intervals: 3,
            ensemble_members: 4,
            burn_duration_min: 30.0,
            base_wind_speed_ms: 2.0,
            truth_wind_speed_sigma_ms: 0.4,
            prior_wind_speed_sigma_ms: 0.6,
            truth_wind_direction_sigma_deg: 15.0,
            prior_wind_direction_sigma_deg: 20.0,
            observation_sigma: 0.15,
            resample_threshold_fraction: 0.5,
        };
        // Common window is [10.0, 20.0]. Extra t=0.0 (lat=0) or t=30.0 (lat=10) must be excluded.
        let truth_masks = BTreeMap::from([
            (0, vec![true, false]),
            (10, vec![true, false]),
            (20, vec![true, true]),
            (30, vec![true, true]),
        ]);
        let truth_arrival = [0.0, 14.0];
        let lat0 = m2_filter::FilterOutput {
            rows: 1,
            cols: 2,
            members: 4,
            delivery_times_min: vec![0.0, 10.0, 20.0],
            state_t: vec![1, 0, 1, 0, 1, 1],
            arrival_min: vec![0.0, 20.0],
            ensemble_active: vec![],
            weights: vec![],
            burn_prob: vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            uncertainty: vec![],
            ess: vec![0.25, 4.0, 4.0],
            resampled: vec![1, 0, 0],
        };
        let lat10 = m2_filter::FilterOutput {
            rows: 1,
            cols: 2,
            members: 4,
            delivery_times_min: vec![10.0, 20.0, 30.0],
            state_t: vec![1, 0, 1, 1, 1, 1],
            arrival_min: vec![10.0, 20.0],
            ensemble_active: vec![],
            weights: vec![],
            burn_prob: vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            uncertainty: vec![],
            ess: vec![4.0, 4.0, 0.25],
            resampled: vec![0, 0, 1],
        };
        let m0 = measure(&lat0, &truth_masks, &truth_arrival, &config, 3, 3).unwrap();
        let m10 = measure(&lat10, &truth_masks, &truth_arrival, &config, 3, 3).unwrap();
        assert_eq!(m0.active_iou_mean, m10.active_iou_mean);
        assert_eq!(m0.brier_score, m10.brier_score);
        assert_eq!(m0.arrival_mae_min, m10.arrival_mae_min);
        assert_eq!(m0.arrival_mae_quantized_min, 0.0);
        assert_eq!(m10.arrival_mae_quantized_min, 0.0);
        assert_eq!(m0.ess_below_0_1_frames, 0);
        assert_eq!(m10.ess_below_0_1_frames, 0);
    }
}
