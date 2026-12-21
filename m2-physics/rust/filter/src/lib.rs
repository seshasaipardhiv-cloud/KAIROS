use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use m2_engine::{NpyArray, uniform, write_npz};
use serde_json::json;
use sha2::{Digest, Sha256};

pub type FilterResult<T> = Result<T, String>;

const STREAM_RESAMPLE: u64 = 0x4d32_4600;

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub sensor: String,
    pub t_min_acquired: f64,
    pub latency_min: f64,
    pub footprint_m: f64,
    pub rows: usize,
    pub cols: usize,
    pub mask: Vec<u8>,
    pub values: Vec<f32>,
    pub quality: Vec<f32>,
}

impl Observation {
    pub fn delivery_time(&self) -> FilterResult<f64> {
        validate_observation(self)?;
        let delivery = self.t_min_acquired + self.latency_min;
        if !delivery.is_finite() {
            return Err("observation delivery time is not finite".to_owned());
        }
        Ok(delivery)
    }

    fn sensor_config(&self) -> SensorConfig {
        SensorConfig {
            sensor: self.sensor.clone(),
            footprint_m: self.footprint_m,
            latency_min: self.latency_min,
            rows: self.rows,
            cols: self.cols,
            mask: self.mask.clone(),
            quality: self.quality.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SensorConfig {
    pub sensor: String,
    pub footprint_m: f64,
    pub latency_min: f64,
    pub rows: usize,
    pub cols: usize,
    pub mask: Vec<u8>,
    pub quality: Vec<f32>,
}

pub trait FireModel: Clone {
    fn step(&mut self, t_min: f64) -> FilterResult<()>;
    fn fine_active_mask(&self) -> &[bool];
}

pub trait Operator {
    fn observe(
        &self,
        fine_active_mask: &[bool],
        fine_rows: usize,
        fine_cols: usize,
        t_min: f64,
        sensor_cfg: &SensorConfig,
    ) -> FilterResult<Observation>;
}

#[derive(Clone, Debug, Default)]
pub struct BlockAverageStub;

impl Operator for BlockAverageStub {
    fn observe(
        &self,
        fine_active_mask: &[bool],
        fine_rows: usize,
        fine_cols: usize,
        t_min: f64,
        sensor_cfg: &SensorConfig,
    ) -> FilterResult<Observation> {
        let fine_cells = fine_rows
            .checked_mul(fine_cols)
            .ok_or_else(|| "fine grid size overflows usize".to_owned())?;
        if fine_rows == 0 || fine_cols == 0 || fine_active_mask.len() != fine_cells {
            return Err("fine_active_mask must match the fine-grid shape".to_owned());
        }
        let coarse_cells = sensor_cfg
            .rows
            .checked_mul(sensor_cfg.cols)
            .ok_or_else(|| "coarse grid size overflows usize".to_owned())?;
        if sensor_cfg.rows == 0
            || sensor_cfg.cols == 0
            || fine_rows % sensor_cfg.rows != 0
            || fine_cols % sensor_cfg.cols != 0
            || sensor_cfg.mask.len() != coarse_cells
            || sensor_cfg.quality.len() != coarse_cells
        {
            return Err("stub operator requires a divisible fine/coarse grid and matching sensor arrays"
                .to_owned());
        }
        let block_rows = fine_rows / sensor_cfg.rows;
        let block_cols = fine_cols / sensor_cfg.cols;
        let block_area = block_rows * block_cols;
        let mut values = vec![0.0; coarse_cells];
        for coarse_row in 0..sensor_cfg.rows {
            for coarse_col in 0..sensor_cfg.cols {
                let mut active = 0usize;
                for row in coarse_row * block_rows..(coarse_row + 1) * block_rows {
                    for col in coarse_col * block_cols..(coarse_col + 1) * block_cols {
                        active += usize::from(fine_active_mask[row * fine_cols + col]);
                    }
                }
                values[coarse_row * sensor_cfg.cols + coarse_col] =
                    active as f32 / block_area as f32;
            }
        }
        let observation = Observation {
            sensor: sensor_cfg.sensor.clone(),
            t_min_acquired: t_min,
            latency_min: sensor_cfg.latency_min,
            footprint_m: sensor_cfg.footprint_m,
            rows: sensor_cfg.rows,
            cols: sensor_cfg.cols,
            mask: sensor_cfg.mask.clone(),
            values,
            quality: sensor_cfg.quality.clone(),
        };
        validate_observation(&observation)?;
        Ok(observation)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FilterConfig {
    pub seed: u64,
    pub observation_sigma: f64,
    pub resample_threshold_fraction: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FilterOutput {
    pub rows: usize,
    pub cols: usize,
    pub members: usize,
    pub delivery_times_min: Vec<f64>,
    pub state_t: Vec<i8>,
    pub arrival_min: Vec<f32>,
    pub ensemble_active: Vec<u8>,
    pub weights: Vec<f32>,
    pub burn_prob: Vec<f32>,
    pub uncertainty: Vec<f32>,
    pub ess: Vec<f32>,
    pub resampled: Vec<u8>,
}

#[derive(Clone)]
struct Particle<M> {
    model: M,
    acquisition_masks: Vec<Option<Vec<bool>>>,
}

impl<M: FireModel> Particle<M> {
    fn diversity_signature(&self) -> Vec<u8> {
        let mut signature = Vec::new();
        for mask in &self.acquisition_masks {
            match mask {
                Some(mask) => {
                    signature.push(1);
                    signature.extend_from_slice(&(mask.len() as u64).to_le_bytes());
                    signature.extend(mask.iter().map(|active| u8::from(*active)));
                }
                None => signature.push(0),
            }
        }
        let current_mask = self.model.fine_active_mask();
        signature.push(2);
        signature.extend_from_slice(&(current_mask.len() as u64).to_le_bytes());
        signature.extend(current_mask.iter().map(|active| u8::from(*active)));
        signature
    }
}

pub fn run_filter<M: FireModel, O: Operator>(
    mut models: Vec<M>,
    observations: &[Observation],
    operator: &O,
    config: &FilterConfig,
    rows: usize,
    cols: usize,
) -> FilterResult<FilterOutput> {
    validate_filter_inputs(&models, observations, config, rows, cols)?;
    let cells = rows * cols;
    let members = models.len();

    let mut acquisition_times: Vec<f64> = observations
        .iter()
        .map(|observation| observation.t_min_acquired)
        .collect();
    acquisition_times.sort_by(f64::total_cmp);
    acquisition_times.dedup_by(|left, right| left.total_cmp(right).is_eq());

    let mut timeline = acquisition_times.clone();
    timeline.extend(
        observations
            .iter()
            .map(Observation::delivery_time)
            .collect::<FilterResult<Vec<_>>>()?,
    );
    timeline.sort_by(f64::total_cmp);
    timeline.dedup_by(|left, right| left.total_cmp(right).is_eq());

    let mut acquisition_events = vec![Vec::<usize>::new(); timeline.len()];
    for (acquisition_index, time) in acquisition_times.iter().enumerate() {
        let event_index = timeline
            .binary_search_by(|candidate| candidate.total_cmp(time))
            .map_err(|_| "acquisition time missing from event timeline".to_owned())?;
        acquisition_events[event_index].push(acquisition_index);
    }
    let mut delivery_events = vec![Vec::<usize>::new(); timeline.len()];
    let mut observation_acquisition = Vec::with_capacity(observations.len());
    for observation in observations {
        let acquisition_index = acquisition_times
            .binary_search_by(|candidate| candidate.total_cmp(&observation.t_min_acquired))
            .map_err(|_| "observation acquisition time missing from timeline".to_owned())?;
        observation_acquisition.push(acquisition_index);
        let delivery = observation.delivery_time()?;
        let event_index = timeline
            .binary_search_by(|candidate| candidate.total_cmp(&delivery))
            .map_err(|_| "delivery time missing from event timeline".to_owned())?;
        delivery_events[event_index].push(
            observation_acquisition
                .len()
                .checked_sub(1)
                .ok_or_else(|| "observation index underflow".to_owned())?,
        );
    }

    let mut particles: Vec<Particle<M>> = models
        .drain(..)
        .map(|model| Particle {
            model,
            acquisition_masks: vec![None; acquisition_times.len()],
        })
        .collect();
    let mut weights = vec![1.0 / members as f64; members];
    let mut output = FilterOutput {
        rows,
        cols,
        members,
        delivery_times_min: Vec::new(),
        state_t: Vec::new(),
        arrival_min: vec![f32::INFINITY; cells],
        ensemble_active: Vec::new(),
        weights: Vec::new(),
        burn_prob: Vec::new(),
        uncertainty: Vec::new(),
        ess: Vec::new(),
        resampled: Vec::new(),
    };

    for (event_index, &time) in timeline.iter().enumerate() {
        for particle in &mut particles {
            particle.model.step(time)?;
            validate_fine_mask(particle.model.fine_active_mask(), cells)?;
        }
        for &acquisition_index in &acquisition_events[event_index] {
            for particle in &mut particles {
                particle.acquisition_masks[acquisition_index] =
                    Some(particle.model.fine_active_mask().to_vec());
            }
        }
        let delivered = &delivery_events[event_index];
        if delivered.is_empty() {
            continue;
        }

        let mut log_weights: Vec<f64> = weights
            .iter()
            .map(|weight| weight.ln())
            .collect();
        for (particle_index, particle) in particles.iter().enumerate() {
            for &observation_index in delivered {
                let observation = &observations[observation_index];
                let acquisition_index = observation_acquisition[observation_index];
                let acquired_mask = particle.acquisition_masks[acquisition_index]
                    .as_deref()
                    .ok_or_else(|| "missing acquisition-time particle snapshot".to_owned())?;
                let sensor_config = observation.sensor_config();
                let prediction = operator.observe(
                    acquired_mask,
                    rows,
                    cols,
                    observation.t_min_acquired,
                    &sensor_config,
                )?;
                validate_prediction(&prediction, observation)?;
                log_weights[particle_index] +=
                    observation_log_likelihood(&prediction.values, observation, config.observation_sigma)?;
            }
        }
        weights = normalize_log_weights(&log_weights)?;
        let effective_sample_size = effective_sample_size(&weights);
        let current_masks: Vec<Vec<bool>> = particles
            .iter()
            .map(|particle| particle.model.fine_active_mask().to_vec())
            .collect();
        let mut probabilities = vec![0.0_f64; cells];
        for (mask, weight) in current_masks.iter().zip(&weights) {
            for (probability, active) in probabilities.iter_mut().zip(mask) {
                *probability += weight * if *active { 1.0 } else { 0.0 };
            }
        }

        output.delivery_times_min.push(time);
        output.ess.push(effective_sample_size as f32);
        output.burn_prob
            .extend(probabilities.iter().map(|value| *value as f32));
        output.uncertainty.extend(
            probabilities
                .iter()
                .map(|value| normalized_bernoulli_entropy(*value) as f32),
        );
        output
            .ensemble_active
            .extend(current_masks.iter().flatten().map(|active| u8::from(*active)));
        output.weights.extend(weights.iter().map(|weight| *weight as f32));
        output
            .state_t
            .extend(probabilities.iter().map(|value| if *value >= 0.5 { 1 } else { 0 }));
        for (arrival, probability) in output.arrival_min.iter_mut().zip(&probabilities) {
            if !arrival.is_finite() && *probability >= 0.5 {
                *arrival = time as f32;
            }
        }

        let should_resample =
            effective_sample_size < config.resample_threshold_fraction * members as f64;
        output.resampled.push(u8::from(should_resample));
        if should_resample {
            particles = systematic_resample(
                &particles,
                &weights,
                config.seed,
                output.delivery_times_min.len() as u64,
            )?;
            weights.fill(1.0 / members as f64);
        }
    }
    Ok(output)
}

fn validate_filter_inputs<M: FireModel>(
    models: &[M],
    observations: &[Observation],
    config: &FilterConfig,
    rows: usize,
    cols: usize,
) -> FilterResult<()> {
    if models.is_empty() {
        return Err("particle ensemble must not be empty".to_owned());
    }
    if observations.is_empty() {
        return Err("at least one observation is required".to_owned());
    }
    if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none() {
        return Err("fine grid dimensions must be positive and fit usize".to_owned());
    }
    if !config.observation_sigma.is_finite() || config.observation_sigma <= 0.0 {
        return Err("observation_sigma must be finite and positive".to_owned());
    }
    if !config.resample_threshold_fraction.is_finite()
        || !(0.0..=1.0).contains(&config.resample_threshold_fraction)
    {
        return Err("resample_threshold_fraction must be in [0, 1]".to_owned());
    }
    for observation in observations {
        validate_observation(observation)?;
    }
    Ok(())
}

fn validate_observation(observation: &Observation) -> FilterResult<()> {
    if observation.sensor.is_empty() {
        return Err("observation.sensor must not be empty".to_owned());
    }
    if !observation.t_min_acquired.is_finite() || observation.t_min_acquired < 0.0 {
        return Err("observation.t_min_acquired must be finite and nonnegative".to_owned());
    }
    if !observation.latency_min.is_finite() || observation.latency_min < 0.0 {
        return Err("observation.latency_min must be finite and nonnegative".to_owned());
    }
    if !observation.footprint_m.is_finite() || observation.footprint_m < 0.0 {
        return Err("observation.footprint_m must be finite and nonnegative".to_owned());
    }
    if observation.rows == 0 || observation.cols == 0 {
        return Err("observation dimensions must be positive".to_owned());
    }
    let cells = observation
        .rows
        .checked_mul(observation.cols)
        .ok_or_else(|| "observation grid size overflows usize".to_owned())?;
    if observation.mask.len() != cells
        || observation.values.len() != cells
        || observation.quality.len() != cells
    {
        return Err("observation mask, values, and quality must match its shape".to_owned());
    }
    for index in 0..cells {
        if observation.mask[index] > 1 {
            return Err("observation mask values must be 0 or 1".to_owned());
        }
        if observation.mask[index] == 1
            && (!observation.values[index].is_finite()
                || !(0.0..=1.0).contains(&observation.values[index])
                || !observation.quality[index].is_finite()
                || !(0.0..=1.0).contains(&observation.quality[index]))
        {
            return Err(format!("invalid observed value or quality at cell {index}"));
        }
    }
    Ok(())
}

fn validate_fine_mask(mask: &[bool], cells: usize) -> FilterResult<()> {
    if mask.len() != cells {
        return Err("FireModel fine_active_mask shape does not match the grid".to_owned());
    }
    Ok(())
}

fn validate_prediction(prediction: &Observation, observation: &Observation) -> FilterResult<()> {
    validate_observation(prediction)?;
    if prediction.rows != observation.rows || prediction.cols != observation.cols {
        return Err("operator prediction shape differs from observation".to_owned());
    }
    Ok(())
}

fn observation_log_likelihood(
    prediction: &[f32],
    observation: &Observation,
    sigma: f64,
) -> FilterResult<f64> {
    if prediction.len() != observation.values.len() {
        return Err("operator prediction size differs from observation".to_owned());
    }
    let normalizer = sigma.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut result = 0.0;
    for index in 0..prediction.len() {
        if observation.mask[index] == 0 || observation.quality[index] == 0.0 {
            continue;
        }
        let predicted = f64::from(prediction[index]);
        let observed = f64::from(observation.values[index]);
        if !predicted.is_finite() || !(0.0..=1.0).contains(&predicted) {
            return Err(format!("invalid predicted active fraction at cell {index}"));
        }
        let residual = (predicted - observed) / sigma;
        result += f64::from(observation.quality[index])
            * (-0.5 * residual * residual - normalizer);
    }
    Ok(result)
}

fn normalize_log_weights(log_weights: &[f64]) -> FilterResult<Vec<f64>> {
    if log_weights.is_empty()
        || log_weights
            .iter()
            .any(|weight| weight.is_nan() || *weight == f64::INFINITY)
    {
        return Err("log weights must be nonempty and cannot contain NaN or positive infinity"
            .to_owned());
    }
    let maximum = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() {
        return Err("all particle likelihoods are zero".to_owned());
    }
    let mut weights: Vec<f64> = log_weights
        .iter()
        .map(|weight| (weight - maximum).exp())
        .collect();
    let total = weights.iter().sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return Err("particle weights could not be normalized".to_owned());
    }
    for weight in &mut weights {
        *weight /= total;
    }
    Ok(weights)
}

fn effective_sample_size(weights: &[f64]) -> f64 {
    1.0 / weights.iter().map(|weight| weight * weight).sum::<f64>()
}

fn normalized_bernoulli_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        return 0.0;
    }
    -(probability * probability.ln() + (1.0 - probability) * (1.0 - probability).ln())
        / std::f64::consts::LN_2
}

fn systematic_resample<M: FireModel>(
    particles: &[Particle<M>],
    weights: &[f64],
    seed: u64,
    observation_index: u64,
) -> FilterResult<Vec<Particle<M>>> {
    if particles.is_empty() || particles.len() != weights.len() {
        return Err("resampling requires matching nonempty particles and weights".to_owned());
    }
    let count = particles.len();
    let start = uniform(seed, 0, observation_index, STREAM_RESAMPLE) / count as f64;
    let mut selected = Vec::with_capacity(count);
    let mut cumulative = weights[0];
    let mut source = 0usize;
    for slot in 0..count {
        let threshold = start + slot as f64 / count as f64;
        while threshold > cumulative && source + 1 < count {
            source += 1;
            cumulative += weights[source];
        }
        selected.push(source);
    }

    let signatures: Vec<Vec<u8>> = particles
        .iter()
        .map(Particle::diversity_signature)
        .collect();
    let mut selected_counts = HashMap::<Vec<u8>, usize>::new();
    for &index in &selected {
        *selected_counts.entry(signatures[index].clone()).or_default() += 1;
    }
    let mut representatives = BTreeMap::<Vec<u8>, usize>::new();
    let mut preference: Vec<usize> = (0..count).collect();
    preference.sort_by(|left, right| {
        weights[*right]
            .total_cmp(&weights[*left])
            .then_with(|| left.cmp(right))
    });
    for index in preference {
        representatives.entry(signatures[index].clone()).or_insert(index);
    }
    for (signature, representative) in representatives {
        if selected_counts.contains_key(&signature) {
            continue;
        }
        let replacement = selected
            .iter()
            .position(|index| selected_counts.get(&signatures[*index]).copied().unwrap_or(0) > 1)
            .ok_or_else(|| "diversity safeguard cannot preserve all unique signatures".to_owned())?;
        let replaced_signature = signatures[selected[replacement]].clone();
        *selected_counts
            .get_mut(&replaced_signature)
            .ok_or_else(|| "resampling signature count is missing".to_owned())? -= 1;
        selected[replacement] = representative;
        *selected_counts.entry(signature).or_default() += 1;
    }
    Ok(selected
        .into_iter()
        .map(|index| particles[index].clone())
        .collect())
}

pub fn write_trace_npz(
    path: impl AsRef<Path>,
    output: &FilterOutput,
    config: &FilterConfig,
    observations: &[Observation],
) -> FilterResult<()> {
    let ticks = output.delivery_times_min.len();
    let cells = output
        .rows
        .checked_mul(output.cols)
        .ok_or_else(|| "trace grid size overflows usize".to_owned())?;
    let time_cells = ticks
        .checked_mul(cells)
        .ok_or_else(|| "trace state size overflows usize".to_owned())?;
    let ensemble_cells = time_cells
        .checked_mul(output.members)
        .ok_or_else(|| "trace ensemble size overflows usize".to_owned())?;
    let weight_count = ticks
        .checked_mul(output.members)
        .ok_or_else(|| "trace weight size overflows usize".to_owned())?;
    if output.state_t.len() != time_cells
        || output.arrival_min.len() != cells
        || output.ensemble_active.len() != ensemble_cells
        || output.weights.len() != weight_count
        || output.burn_prob.len() != time_cells
        || output.uncertainty.len() != time_cells
        || output.ess.len() != ticks
        || output.resampled.len() != ticks
    {
        return Err("filter output arrays do not match their dimensions".to_owned());
    }
    let state_array = NpyArray::from_i8(
        vec![ticks, output.rows, output.cols],
        &output.state_t,
    )?;
    let arrival_values: Vec<f64> = output
        .arrival_min
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let arrival_array =
        NpyArray::from_f32(vec![output.rows, output.cols], &arrival_values)?;
    let units_array = NpyArray::from_f32(vec![ticks, 0, 5], &[])?;
    let to_f64 = |values: &[f32]| values.iter().map(|value| f64::from(*value)).collect::<Vec<_>>();
    let arrays = BTreeMap::from([
        ("arrival_min".to_owned(), arrival_array.clone()),
        (
            "burn_prob".to_owned(),
            NpyArray::from_f32(vec![ticks, output.rows, output.cols], &to_f64(&output.burn_prob))?,
        ),
        (
            "ensemble_active".to_owned(),
            NpyArray::new(
                "|u1",
                vec![ticks, output.members, output.rows, output.cols],
                output.ensemble_active.clone(),
            )?,
        ),
        (
            "ess".to_owned(),
            NpyArray::from_f32(vec![ticks], &to_f64(&output.ess))?,
        ),
        (
            "uncertainty".to_owned(),
            NpyArray::from_f32(
                vec![ticks, output.rows, output.cols],
                &to_f64(&output.uncertainty),
            )?,
        ),
        (
            "resampled".to_owned(),
            NpyArray::new("|u1", vec![ticks], output.resampled.clone())?,
        ),
        ("state_t".to_owned(), state_array.clone()),
        (
            "weights".to_owned(),
            NpyArray::from_f32(vec![ticks, output.members], &to_f64(&output.weights))?,
        ),
        ("units".to_owned(), units_array),
    ]);

    let sensor_config = observations
        .iter()
        .map(|observation| {
            json!({
                "sensor": observation.sensor,
                "latency_min": observation.latency_min,
                "footprint_m": observation.footprint_m,
                "rows": observation.rows,
                "cols": observation.cols,
            })
        })
        .collect::<Vec<_>>();
    let config_json = json!({
        "seed": config.seed,
        "observation_sigma": config.observation_sigma,
        "resample_threshold_fraction": config.resample_threshold_fraction,
        "sensors": sensor_config,
    });
    let config_digest = Sha256::digest(
        serde_json::to_vec(&config_json)
            .map_err(|error| format!("serialize filter configuration: {error}"))?,
    );
    let mut run_hasher = Sha256::new();
    run_hasher.update(&state_array.data);
    run_hasher.update(&arrival_array.data);
    let metadata = json!({
        "seed": config.seed,
        "config_hash": to_hex(&config_digest),
        "run_hash": to_hex(&run_hasher.finalize()),
    });
    let metadata_bytes = serde_json::to_vec(&metadata)
        .map_err(|error| format!("serialize trace metadata: {error}"))?;
    let extra = BTreeMap::from([("meta.json".to_owned(), metadata_bytes)]);
    write_npz(path, &arrays, &extra)
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct FixedMask(Vec<bool>);

    impl FireModel for FixedMask {
        fn step(&mut self, _t_min: f64) -> FilterResult<()> {
            Ok(())
        }

        fn fine_active_mask(&self) -> &[bool] {
            &self.0
        }
    }

    #[test]
    fn log_weights_are_stable_for_large_negative_values() {
        let weights = normalize_log_weights(&[-1000.0, -1001.0]).unwrap();
        assert!((weights[0] - 0.7310585786).abs() < 1e-9);
        assert!((weights[1] - 0.2689414214).abs() < 1e-9);
    }

    #[test]
    fn effective_sample_size_matches_definition() {
        assert!((effective_sample_size(&[0.75, 0.25]) - 1.6).abs() < 1e-12);
    }

    #[test]
    fn normalized_entropy_is_bounded_and_peaks_at_half() {
        assert_eq!(normalized_bernoulli_entropy(0.0), 0.0);
        assert_eq!(normalized_bernoulli_entropy(1.0), 0.0);
        assert!((normalized_bernoulli_entropy(0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn quality_scales_the_observed_cell_log_likelihood() {
        let make_observation = |quality| Observation {
            sensor: "test".to_owned(),
            t_min_acquired: 0.0,
            latency_min: 0.0,
            footprint_m: 0.0,
            rows: 1,
            cols: 1,
            mask: vec![1],
            values: vec![1.0],
            quality: vec![quality],
        };
        let full = observation_log_likelihood(&[0.0], &make_observation(1.0), 1.0).unwrap();
        let half = observation_log_likelihood(&[0.0], &make_observation(0.5), 1.0).unwrap();

        assert!((half - full * 0.5).abs() < 1e-12);
    }

    #[test]
    fn diversity_guard_preserves_each_distinct_mask_history_deterministically() {
        let particles = vec![
            Particle {
                model: FixedMask(vec![false]),
                acquisition_masks: vec![Some(vec![false])],
            },
            Particle {
                model: FixedMask(vec![true]),
                acquisition_masks: vec![Some(vec![true])],
            },
        ];
        let first = systematic_resample(&particles, &[0.999, 0.001], 4, 1).unwrap();
        let second = systematic_resample(&particles, &[0.999, 0.001], 4, 1).unwrap();

        assert_eq!(first[0].model.fine_active_mask(), second[0].model.fine_active_mask());
        assert_ne!(
            first[0].model.fine_active_mask(),
            first[1].model.fine_active_mask()
        );
    }
}
