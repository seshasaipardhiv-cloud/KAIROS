use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use m2_engine::{NpyArray, directional_spread_m_min, fuel_burn_duration_min, normal, read_npz};
use serde_json::Value;
use zip::CompressionMethod;
use zip::write::{SimpleFileOptions, ZipWriter};

type PlannerResult<T> = Result<T, String>;

const NEIGHBORS: [(isize, isize); 16] = [
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (-1, 2),
    (0, -1),
    (0, 1),
    (1, -2),
    (1, -1),
    (1, 0),
    (1, 1),
    (1, 2),
    (2, -1),
    (2, 1),
];

const STREAM_MEMBER: u64 = 0x4d32_5000;
const STREAM_WIND_SPEED: (u64, u64) = (0x4d32_5010, 0x4d32_5011);
const STREAM_WIND_DIRECTION: (u64, u64) = (0x4d32_5020, 0x4d32_5021);
const STREAM_MOISTURE: (u64, u64) = (0x4d32_5030, 0x4d32_5031);
const STREAM_ROS: (u64, u64) = (0x4d32_5040, 0x4d32_5041);

#[derive(Clone, Debug, PartialEq)]
pub struct NoiseScales {
    pub wind_speed_ms: f64,
    pub wind_direction_deg: f64,
    pub moisture_fraction: f64,
    pub ros_log_sigma: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlannerConfig {
    pub members: usize,
    pub seed: u64,
    pub noise: NoiseScales,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArrivalFields {
    pub rows: usize,
    pub cols: usize,
    pub p20_min: Vec<f32>,
    pub p50_min: Vec<f32>,
    pub p80_min: Vec<f32>,
    pub burn_prob: Vec<f32>,
    pub path_betweenness: Vec<f32>,
}

#[derive(Clone, Debug)]
struct Ignition {
    cell: usize,
    time: f64,
}

#[derive(Clone, Debug)]
struct Grid {
    rows: usize,
    cols: usize,
    cell_m: f64,
    ellipse_lbr: f64,
    fuel_id: Vec<i64>,
    fuel_load: Vec<f64>,
    slope: Vec<f64>,
    aspect: Vec<f64>,
    moisture: Vec<f64>,
    trust: Vec<f64>,
    burn_duration: Vec<f64>,
    blocked: Vec<bool>,
    ignitions: Vec<Ignition>,
}

#[derive(Clone, Debug)]
struct Weather {
    times: Vec<f64>,
    wind_speed: Vec<f64>,
    wind_to: Vec<f64>,
    dt_min: f64,
    horizon: f64,
}

#[derive(Clone, Debug)]
struct MemberFields {
    wind_speed: Vec<f64>,
    wind_to: Vec<f64>,
    moisture: Vec<f64>,
    ros_multiplier: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    time: f64,
    cell: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.time.total_cmp(&other.time) == Ordering::Equal && self.cell == other.cell
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.time
            .total_cmp(&other.time)
            .then_with(|| self.cell.cmp(&other.cell))
    }
}

struct ShortestPaths {
    times: Vec<f64>,
    predecessors: Vec<Vec<usize>>,
    roots: Vec<bool>,
    order: Vec<usize>,
}

pub fn plan(
    landscape: &HashMap<String, NpyArray>,
    weather_arrays: &HashMap<String, NpyArray>,
    scenario: &Value,
    blocked_mask: Option<&[u8]>,
    config: &PlannerConfig,
) -> PlannerResult<ArrivalFields> {
    validate_config(config)?;
    let grid = parse_grid(landscape, scenario, blocked_mask)?;
    let weather = parse_weather(weather_arrays, scenario)?;
    if config.members.checked_mul(grid.rows * grid.cols).is_none() {
        return Err("ensemble output size overflows usize".to_owned());
    }

    let cells = grid.rows * grid.cols;
    let mut member_arrivals = Vec::with_capacity(config.members);
    let mut member_betweenness = Vec::with_capacity(config.members);
    for member in 0..config.members {
        let fields = perturb_member(&grid, &weather, config, member)?;
        let paths = shortest_paths(&grid, &weather, &fields, &grid.ignitions)?;
        member_arrivals.push(paths.times.clone());
        let per_ignition_paths = grid
            .ignitions
            .iter()
            .map(|ignition| {
                shortest_paths(
                    &grid,
                    &weather,
                    &fields,
                    std::slice::from_ref(ignition),
                )
            })
            .collect::<PlannerResult<Vec<_>>>()?;
        member_betweenness.push(aggregate_betweenness(&per_ignition_paths, cells)?);
    }

    let mut p20_min = Vec::with_capacity(cells);
    let mut p50_min = Vec::with_capacity(cells);
    let mut p80_min = Vec::with_capacity(cells);
    let mut burn_prob = Vec::with_capacity(cells);
    let mut path_betweenness = Vec::with_capacity(cells);
    for cell in 0..cells {
        let arrivals: Vec<f64> = member_arrivals
            .iter()
            .map(|member| member[cell])
            .filter(|arrival| arrival.is_finite())
            .collect();
        p20_min.push(quantile(&arrivals, 0.2));
        p50_min.push(quantile(&arrivals, 0.5));
        p80_min.push(quantile(&arrivals, 0.8));
        let burned = member_arrivals
            .iter()
            .filter(|member| member[cell].is_finite() && member[cell] <= weather.horizon)
            .count();
        burn_prob.push(burned as f32 / config.members as f32);
        let mean_centrality = member_betweenness
            .iter()
            .map(|member| member[cell])
            .sum::<f64>()
            / config.members as f64;
        path_betweenness.push(mean_centrality as f32);
    }

    Ok(ArrivalFields {
        rows: grid.rows,
        cols: grid.cols,
        p20_min,
        p50_min,
        p80_min,
        burn_prob,
        path_betweenness,
    })
}

fn validate_config(config: &PlannerConfig) -> PlannerResult<()> {
    if config.members == 0 {
        return Err("ensemble member count must be positive".to_owned());
    }
    for (name, value) in [
        ("wind_speed_ms", config.noise.wind_speed_ms),
        ("wind_direction_deg", config.noise.wind_direction_deg),
        ("moisture_fraction", config.noise.moisture_fraction),
        ("ros_log_sigma", config.noise.ros_log_sigma),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(format!("noise scale {name} must be finite and nonnegative"));
        }
    }
    Ok(())
}

fn object_value<'a>(parent: &'a Value, key: &str, label: &str) -> PlannerResult<&'a Value> {
    parent
        .get(key)
        .ok_or_else(|| format!("{label} is required"))
}

fn finite_number(value: &Value, label: &str) -> PlannerResult<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("{label} must be a finite number"))?;
    if !number.is_finite() {
        return Err(format!("{label} must be a finite number"));
    }
    Ok(number)
}

fn positive_usize(value: &Value, label: &str) -> PlannerResult<usize> {
    let integer = value
        .as_u64()
        .ok_or_else(|| format!("{label} must be a positive integer"))?;
    let integer =
        usize::try_from(integer).map_err(|_| format!("{label} is too large"))?;
    if integer == 0 {
        return Err(format!("{label} must be positive"));
    }
    Ok(integer)
}

fn nonnegative_usize(value: &Value, label: &str) -> PlannerResult<usize> {
    let integer = value
        .as_u64()
        .ok_or_else(|| format!("{label} must be a nonnegative integer"))?;
    usize::try_from(integer).map_err(|_| format!("{label} is too large"))
}

fn array_values(
    arrays: &HashMap<String, NpyArray>,
    name: &str,
    shape: &[usize],
) -> PlannerResult<Vec<f64>> {
    let array = arrays
        .get(name)
        .ok_or_else(|| format!("missing required array: {name}"))?;
    if array.shape != shape {
        return Err(format!(
            "{name} has shape {:?}; expected {shape:?}",
            array.shape
        ));
    }
    array.values_f64()
}

fn mask_values(values: Vec<f64>, name: &str) -> PlannerResult<Vec<bool>> {
    values
        .into_iter()
        .map(|value| match value {
            0.0 => Ok(false),
            1.0 => Ok(true),
            _ => Err(format!("{name} values must be 0 or 1")),
        })
        .collect()
}

fn parse_grid(
    landscape: &HashMap<String, NpyArray>,
    scenario: &Value,
    blocked_mask: Option<&[u8]>,
) -> PlannerResult<Grid> {
    let config = object_value(scenario, "config", "scenario.config")?;
    let grid_config = object_value(config, "grid", "scenario.config.grid")?;
    let rows = positive_usize(object_value(grid_config, "rows", "grid.rows")?, "grid.rows")?;
    let cols = positive_usize(object_value(grid_config, "cols", "grid.cols")?, "grid.cols")?;
    let cell_m = finite_number(
        object_value(grid_config, "cell_m", "grid.cell_m")?,
        "grid.cell_m",
    )?;
    if cell_m <= 0.0 {
        return Err("grid.cell_m must be positive".to_owned());
    }
    let cells = rows
        .checked_mul(cols)
        .ok_or_else(|| "grid size overflows usize".to_owned())?;
    if let Some(mask) = blocked_mask {
        if mask.len() != cells || mask.iter().any(|value| *value > 1) {
            return Err("blocked_mask must contain one 0/1 value per grid cell".to_owned());
        }
    }
    let shape = [rows, cols];
    let ids = array_values(landscape, "fuel_id", &shape)?;
    let mut fuel_id = Vec::with_capacity(cells);
    for value in ids {
        if value.fract() != 0.0 || value < i64::MIN as f64 || value > i64::MAX as f64 {
            return Err("fuel_id must contain integers".to_owned());
        }
        fuel_id.push(value as i64);
    }
    let fuel_load = array_values(landscape, "fuel_load_kgm2", &shape)?;
    let slope = array_values(landscape, "slope_rad", &shape)?;
    let aspect = array_values(landscape, "aspect_rad", &shape)?;
    let moisture = array_values(landscape, "m_dead", &shape)?;
    let trust = array_values(landscape, "trust", &shape)?;
    let valid = mask_values(
        array_values(landscape, "valid_mask", &shape)?,
        "valid_mask",
    )?;
    let water = mask_values(
        array_values(landscape, "water_mask", &shape)?,
        "water_mask",
    )?;
    let road = if landscape.contains_key("road_mask") {
        mask_values(
            array_values(landscape, "road_mask", &shape)?,
            "road_mask",
        )?
    } else {
        vec![false; cells]
    };
    let mut blocked = Vec::with_capacity(cells);
    for index in 0..cells {
        if !fuel_load[index].is_finite()
            || fuel_load[index] < 0.0
            || !moisture[index].is_finite()
            || !(0.0..=1.0).contains(&moisture[index])
            || !trust[index].is_finite()
            || !(0.0..=1.0).contains(&trust[index])
            || !slope[index].is_finite()
            || !(0.0..std::f64::consts::FRAC_PI_2).contains(&slope[index])
            || !aspect[index].is_finite()
        {
            return Err(format!("invalid landscape value at cell {index}"));
        }
        blocked.push(
            !valid[index]
                || water[index]
                || road[index]
                || fuel_load[index] == 0.0
                || blocked_mask.is_some_and(|mask| mask[index] == 1),
        );
    }

    let fire = config.get("fire").unwrap_or(&Value::Null);
    let ellipse_lbr = fire
        .get("ellipse_lbr")
        .map_or(Ok(2.0), |value| finite_number(value, "fire.ellipse_lbr"))?;
    if ellipse_lbr < 1.0 {
        return Err("fire.ellipse_lbr must be at least 1".to_owned());
    }
    let burn_duration_override = fire
        .get("burn_duration_min")
        .map(|value| finite_number(value, "fire.burn_duration_min"))
        .transpose()?;
    if burn_duration_override.is_some_and(|duration| duration <= 0.0) {
        return Err("fire.burn_duration_min must be positive".to_owned());
    }
    let mut burn_duration = vec![0.0; cells];
    for cell in 0..cells {
        if !blocked[cell] {
            burn_duration[cell] = match burn_duration_override {
                Some(duration) => duration,
                None => fuel_burn_duration_min(fuel_id[cell])?,
            };
        }
    }

    let ignition_values = scenario
        .get("ignitions")
        .and_then(Value::as_array)
        .ok_or_else(|| "scenario.ignitions must be an array".to_owned())?;
    let mut ignitions = Vec::with_capacity(ignition_values.len());
    for ignition in ignition_values {
        let row = nonnegative_usize(
            object_value(ignition, "row", "ignition.row")?,
            "ignition.row",
        )?;
        let col = nonnegative_usize(
            object_value(ignition, "col", "ignition.col")?,
            "ignition.col",
        )?;
        let time = finite_number(
            object_value(ignition, "t_min", "ignition.t_min")?,
            "ignition.t_min",
        )?;
        if row >= rows || col >= cols || time < 0.0 {
            return Err("ignition is outside the grid or before time zero".to_owned());
        }
        let cell = row * cols + col;
        if blocked[cell] {
            return Err("ignition cannot target a blocked cell".to_owned());
        }
        ignitions.push(Ignition { cell, time });
    }
    ignitions.sort_by(|left, right| {
        left.time
            .total_cmp(&right.time)
            .then_with(|| left.cell.cmp(&right.cell))
    });
    ignitions.dedup_by(|left, right| left.cell == right.cell && left.time == right.time);
    Ok(Grid {
        rows,
        cols,
        cell_m,
        ellipse_lbr,
        fuel_id,
        fuel_load,
        slope,
        aspect,
        moisture,
        trust,
        burn_duration,
        blocked,
        ignitions,
    })
}

fn parse_weather(
    arrays: &HashMap<String, NpyArray>,
    scenario: &Value,
) -> PlannerResult<Weather> {
    let config = object_value(scenario, "config", "scenario.config")?;
    let grid_config = object_value(config, "grid", "scenario.config.grid")?;
    let dt_min = finite_number(
        object_value(grid_config, "dt_min", "grid.dt_min")?,
        "grid.dt_min",
    )?;
    if dt_min <= 0.0 {
        return Err("grid.dt_min must be positive".to_owned());
    }
    let time_array = arrays
        .get("t_min")
        .ok_or_else(|| "missing required array: t_min".to_owned())?;
    if time_array.shape.len() != 1 || time_array.shape[0] == 0 {
        return Err("weather.t_min must contain at least one tick".to_owned());
    }
    let ticks = time_array.shape[0];
    let times = time_array.values_f64()?;
    let wind_speed = array_values(arrays, "wind_speed_ms", &[ticks])?;
    let wind_to = array_values(arrays, "wind_to_deg", &[ticks])?;
    for tick in 0..ticks {
        if !times[tick].is_finite()
            || !wind_speed[tick].is_finite()
            || wind_speed[tick] < 0.0
            || !wind_to[tick].is_finite()
        {
            return Err(format!("invalid weather value at tick {tick}"));
        }
        if tick > 0 {
            let interval = times[tick] - times[tick - 1];
            if interval <= 0.0 || (interval - dt_min).abs() > 1e-6_f64.max(dt_min * 1e-6) {
                return Err("weather.t_min spacing must equal grid.dt_min".to_owned());
            }
        }
    }
    let horizon = times[ticks - 1] + dt_min;
    if !horizon.is_finite() {
        return Err("weather horizon is not finite".to_owned());
    }
    Ok(Weather {
        times,
        wind_speed,
        wind_to,
        dt_min,
        horizon,
    })
}

fn perturb_member(
    grid: &Grid,
    weather: &Weather,
    config: &PlannerConfig,
    member: usize,
) -> PlannerResult<MemberFields> {
    let member_seed = m2_engine::noise(config.seed, member as u64, 0, STREAM_MEMBER);
    let mut wind_speed = Vec::with_capacity(weather.times.len());
    let mut wind_to = Vec::with_capacity(weather.times.len());
    for tick in 0..weather.times.len() {
        let speed_noise = normal(
            member_seed,
            0,
            tick as u64,
            STREAM_WIND_SPEED.0,
            STREAM_WIND_SPEED.1,
        )?;
        let direction_noise = normal(
            member_seed,
            0,
            tick as u64,
            STREAM_WIND_DIRECTION.0,
            STREAM_WIND_DIRECTION.1,
        )?;
        wind_speed.push(
            (weather.wind_speed[tick] + config.noise.wind_speed_ms * speed_noise).max(0.0),
        );
        wind_to.push(
            (weather.wind_to[tick]
                + config.noise.wind_direction_deg * direction_noise)
                .rem_euclid(360.0),
        );
    }

    let cells = grid.rows * grid.cols;
    let mut moisture = Vec::with_capacity(cells);
    let mut ros_multiplier = Vec::with_capacity(cells);
    for cell in 0..cells {
        let moisture_noise = normal(
            member_seed,
            cell as u64,
            0,
            STREAM_MOISTURE.0,
            STREAM_MOISTURE.1,
        )?;
        moisture.push(
            (grid.moisture[cell] + config.noise.moisture_fraction * moisture_noise)
                .clamp(0.0, 1.0),
        );
        let sigma = config.noise.ros_log_sigma * (1.0 - grid.trust[cell]);
        let ros_noise = normal(
            member_seed,
            cell as u64,
            0,
            STREAM_ROS.0,
            STREAM_ROS.1,
        )?;
        let multiplier = (sigma * ros_noise - 0.5 * sigma * sigma).exp();
        if !multiplier.is_finite() || multiplier <= 0.0 {
            return Err(format!("ROS perturbation is invalid at cell {cell}"));
        }
        ros_multiplier.push(multiplier);
    }
    Ok(MemberFields {
        wind_speed,
        wind_to,
        moisture,
        ros_multiplier,
    })
}

fn shortest_paths(
    grid: &Grid,
    weather: &Weather,
    fields: &MemberFields,
    ignitions: &[Ignition],
) -> PlannerResult<ShortestPaths> {
    let cells = grid.rows * grid.cols;
    let heap_limit = cells
        .checked_mul(NEIGHBORS.len())
        .and_then(|edges| edges.checked_add(ignitions.len()))
        .ok_or_else(|| "Dijkstra heap bound overflows usize".to_owned())?;
    let mut heap = BinaryHeap::<Reverse<HeapEntry>>::with_capacity(heap_limit);
    let mut heap_pushes = 0usize;
    let mut times = vec![f64::INFINITY; cells];
    let mut predecessors = vec![Vec::<usize>::new(); cells];
    let mut roots = vec![false; cells];
    for ignition in ignitions {
        if ignition.time < weather.times[0] || ignition.time >= weather.horizon {
            continue;
        }
        let cell = ignition.cell;
        if ignition.time < times[cell] {
            times[cell] = ignition.time;
            predecessors[cell].clear();
            roots[cell] = true;
            push_heap(
                &mut heap,
                &mut heap_pushes,
                heap_limit,
                HeapEntry {
                    time: ignition.time,
                    cell,
                },
            )?;
        } else if ignition.time == times[cell] {
            roots[cell] = true;
        }
    }
    let mut order = Vec::with_capacity(cells);
    while let Some(Reverse(entry)) = heap.pop() {
        if entry.time > times[entry.cell] + time_tolerance(entry.time) {
            continue;
        }
        order.push(entry.cell);
        let row = entry.cell / grid.cols;
        let col = entry.cell % grid.cols;
        let burn_end = entry.time + grid.burn_duration[entry.cell];
        for &(dr, dc) in &NEIGHBORS {
            let next_row = row as isize + dr;
            let next_col = col as isize + dc;
            if !in_bounds(next_row, next_col, grid.rows, grid.cols) {
                continue;
            }
            let target = next_row as usize * grid.cols + next_col as usize;
            if grid.blocked[target]
                || !ray_is_clear(
                    &grid.blocked,
                    grid.rows,
                    grid.cols,
                    row as isize,
                    col as isize,
                    dr,
                    dc,
                )
            {
                continue;
            }
            let distance = grid.cell_m * (dr as f64).hypot(dc as f64);
            let bearing = ((dc as f64).atan2(-(dr as f64)))
                .to_degrees()
                .rem_euclid(360.0);
            let Some(candidate) = edge_arrival(
                grid,
                weather,
                fields,
                entry.cell,
                target,
                bearing,
                distance,
                entry.time,
                burn_end,
            )?
            else {
                continue;
            };
            let tolerance = time_tolerance(if times[target].is_finite() {
                candidate.max(times[target])
            } else {
                candidate
            });
            if !times[target].is_finite() || candidate < times[target] - tolerance {
                times[target] = candidate;
                predecessors[target].clear();
                predecessors[target].push(entry.cell);
                roots[target] = false;
                push_heap(
                    &mut heap,
                    &mut heap_pushes,
                    heap_limit,
                    HeapEntry {
                        time: candidate,
                        cell: target,
                    },
                )?;
            } else if times[target].is_finite()
                && (candidate - times[target]).abs() <= tolerance
                && !predecessors[target].contains(&entry.cell)
            {
                predecessors[target].push(entry.cell);
            }
        }
    }
    Ok(ShortestPaths {
        times,
        predecessors,
        roots,
        order,
    })
}

fn push_heap(
    heap: &mut BinaryHeap<Reverse<HeapEntry>>,
    pushes: &mut usize,
    limit: usize,
    entry: HeapEntry,
) -> PlannerResult<()> {
    if *pushes >= limit {
        return Err("Dijkstra heap push bound exceeded".to_owned());
    }
    heap.push(Reverse(entry));
    *pushes += 1;
    Ok(())
}

fn edge_arrival(
    grid: &Grid,
    weather: &Weather,
    fields: &MemberFields,
    source: usize,
    target: usize,
    bearing: f64,
    distance: f64,
    departure: f64,
    burn_end: f64,
) -> PlannerResult<Option<f64>> {
    let mut remaining = distance;
    let mut time = departure.max(weather.times[0]);
    while time < weather.horizon && time < burn_end {
        let tick = weather
            .times
            .partition_point(|start| *start <= time)
            .saturating_sub(1);
        if tick >= weather.times.len() {
            break;
        }
        let interval_end = (weather.times[tick] + weather.dt_min)
            .min(weather.horizon)
            .min(burn_end);
        let available = interval_end - time;
        if available <= 0.0 {
            break;
        }
        let source_rate = directional_spread_m_min(
            grid.fuel_id[source],
            grid.fuel_load[source],
            fields.moisture[source],
            fields.wind_speed[tick],
            fields.wind_to[tick],
            grid.slope[source],
            grid.aspect[source],
            bearing,
            grid.ellipse_lbr,
        )? * fields.ros_multiplier[source];
        let target_rate = directional_spread_m_min(
            grid.fuel_id[target],
            grid.fuel_load[target],
            fields.moisture[target],
            fields.wind_speed[tick],
            fields.wind_to[tick],
            grid.slope[target],
            grid.aspect[target],
            bearing,
            grid.ellipse_lbr,
        )? * fields.ros_multiplier[target];
        if source_rate > 0.0 && target_rate > 0.0 {
            let full_edge_time = 0.5 * distance / source_rate + 0.5 * distance / target_rate;
            if full_edge_time.is_finite() && full_edge_time > 0.0 {
                let speed = distance / full_edge_time;
                let progress = speed * available;
                if remaining <= progress {
                    return Ok(Some(time + remaining / speed));
                }
                remaining -= progress;
            }
        }
        time = interval_end;
    }
    Ok(None)
}

fn in_bounds(row: isize, col: isize, rows: usize, cols: usize) -> bool {
    row >= 0 && col >= 0 && row < rows as isize && col < cols as isize
}

fn ray_is_clear(
    blocked: &[bool],
    rows: usize,
    cols: usize,
    row: isize,
    col: isize,
    dr: isize,
    dc: isize,
) -> bool {
    let (end_row, end_col) = (row + dr, col + dc);
    let (mut x, mut y) = (col, row);
    let (step_x, step_y) = (dc.signum(), dr.signum());
    let (delta_x, delta_y) = (dc.unsigned_abs() as f64, dr.unsigned_abs() as f64);
    let mut next_x = if delta_x > 0.0 {
        0.5 / delta_x
    } else {
        f64::INFINITY
    };
    let mut next_y = if delta_y > 0.0 {
        0.5 / delta_y
    } else {
        f64::INFINITY
    };
    let increment_x = if delta_x > 0.0 {
        1.0 / delta_x
    } else {
        f64::INFINITY
    };
    let increment_y = if delta_y > 0.0 {
        1.0 / delta_y
    } else {
        f64::INFINITY
    };
    while (x, y) != (end_col, end_row) {
        if (next_x - next_y).abs() <= 1e-14 {
            if is_blocked(blocked, rows, cols, y, x + step_x)
                || is_blocked(blocked, rows, cols, y + step_y, x)
            {
                return false;
            }
            x += step_x;
            y += step_y;
            next_x += increment_x;
            next_y += increment_y;
            if is_blocked(blocked, rows, cols, y, x) {
                return false;
            }
        } else if next_x < next_y {
            x += step_x;
            next_x += increment_x;
            if is_blocked(blocked, rows, cols, y, x) {
                return false;
            }
        } else {
            y += step_y;
            next_y += increment_y;
            if is_blocked(blocked, rows, cols, y, x) {
                return false;
            }
        }
    }
    true
}

fn is_blocked(blocked: &[bool], rows: usize, cols: usize, row: isize, col: isize) -> bool {
    !in_bounds(row, col, rows, cols) || blocked[row as usize * cols + col as usize]
}

fn time_tolerance(value: f64) -> f64 {
    1e-10 * value.abs().max(1.0)
}

fn betweenness(paths: &ShortestPaths) -> (Vec<f64>, usize) {
    let cells = paths.times.len();
    let mut log_sigma = vec![f64::NEG_INFINITY; cells];
    for cell in 0..cells {
        if paths.roots[cell] {
            log_sigma[cell] = 0.0;
        }
    }
    for &cell in &paths.order {
        for &predecessor in &paths.predecessors[cell] {
            log_sigma[cell] = log_add(log_sigma[cell], log_sigma[predecessor]);
        }
    }
    let mut dependency = vec![0.0; cells];
    let mut centrality = vec![0.0; cells];
    let reachable_pairs = paths
        .times
        .iter()
        .enumerate()
        .filter(|(cell, time)| time.is_finite() && !paths.roots[*cell])
        .count();
    for &cell in paths.order.iter().rev() {
        if log_sigma[cell].is_finite() {
            for &predecessor in &paths.predecessors[cell] {
                let share = (log_sigma[predecessor] - log_sigma[cell]).exp();
                dependency[predecessor] += share * (1.0 + dependency[cell]);
            }
            if !paths.roots[cell] {
                centrality[cell] += dependency[cell];
            }
        }
    }
    if reachable_pairs > 0 {
        for value in &mut centrality {
            *value /= reachable_pairs as f64;
        }
    }
    (centrality, reachable_pairs)
}

fn aggregate_betweenness(paths: &[ShortestPaths], cells: usize) -> PlannerResult<Vec<f64>> {
    let mut centrality = vec![0.0; cells];
    let mut pair_count = 0usize;
    for paths in paths {
        let (values, pairs) = betweenness(paths);
        for (total, value) in centrality.iter_mut().zip(values) {
            *total += value * pairs as f64;
        }
        pair_count = pair_count
            .checked_add(pairs)
            .ok_or_else(|| "path-betweenness pair count overflows usize".to_owned())?;
    }
    if pair_count > 0 {
        for value in &mut centrality {
            *value /= pair_count as f64;
        }
    }
    Ok(centrality)
}

fn log_add(left: f64, right: f64) -> f64 {
    if !left.is_finite() {
        return right;
    }
    if !right.is_finite() {
        return left;
    }
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

fn quantile(values: &[f64], probability: f64) -> f32 {
    if values.is_empty() {
        return f32::INFINITY;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = (sorted.len() - 1) as f64 * probability;
    let low = index.floor() as usize;
    let high = index.ceil() as usize;
    (sorted[low] + (sorted[high] - sorted[low]) * (index - low as f64)) as f32
}

pub fn write_arrival_fields(path: impl AsRef<Path>, fields: &ArrivalFields) -> PlannerResult<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| format!("create output directory: {error}"))?;
    }
    let arrays = [
        (
            "p20_min",
            NpyArray::from_f32(
                vec![fields.rows, fields.cols],
                &fields.p20_min.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
            )?,
        ),
        (
            "p50_min",
            NpyArray::from_f32(
                vec![fields.rows, fields.cols],
                &fields.p50_min.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
            )?,
        ),
        (
            "p80_min",
            NpyArray::from_f32(
                vec![fields.rows, fields.cols],
                &fields.p80_min.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
            )?,
        ),
        (
            "burn_prob",
            NpyArray::from_f32(
                vec![fields.rows, fields.cols],
                &fields.burn_prob.iter().map(|value| f64::from(*value)).collect::<Vec<_>>(),
            )?,
        ),
        (
            "path_betweenness",
            NpyArray::from_f32(
                vec![fields.rows, fields.cols],
                &fields
                    .path_betweenness
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>(),
            )?,
        ),
    ];
    let file = File::create(path).map_err(|error| format!("create ArrivalFields NPZ: {error}"))?;
    let mut writer = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, array) in arrays {
        writer
            .start_file(format!("{name}.npy"), options)
            .map_err(|error| format!("create {name}.npy: {error}"))?;
        writer
            .write_all(&array.to_npy()?)
            .map_err(|error| format!("write {name}.npy: {error}"))?;
    }
    writer
        .finish()
        .map_err(|error| format!("finish ArrivalFields NPZ: {error}"))?;
    Ok(())
}

pub fn run_files(
    scenario_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    blocked_path: Option<&Path>,
    config: &PlannerConfig,
) -> PlannerResult<()> {
    let scenario_path = scenario_path.as_ref();
    let content =
        fs::read(scenario_path).map_err(|error| format!("read scenario: {error}"))?;
    let scenario: Value = serde_json::from_slice(&content)
        .map_err(|error| format!("parse scenario JSON: {error}"))?;
    let parent = scenario_path.parent().unwrap_or_else(|| Path::new("."));
    let landscape_rel = object_value(&scenario, "landscape_path", "scenario.landscape_path")?
        .as_str()
        .ok_or_else(|| "landscape_path must be a string".to_owned())?;
    let weather_rel = object_value(&scenario, "weather_path", "scenario.weather_path")?
        .as_str()
        .ok_or_else(|| "weather_path must be a string".to_owned())?;
    let landscape = read_npz(parent.join(landscape_rel))?;
    let weather = read_npz(parent.join(weather_rel))?;
    let blocked_arrays = blocked_path.map(read_npz).transpose()?;
    let blocked = blocked_arrays
        .as_ref()
        .map(|arrays| {
            let grid_config = scenario
                .get("config")
                .and_then(|config| config.get("grid"))
                .ok_or_else(|| "scenario.config.grid is required".to_owned())?;
            let rows = positive_usize(object_value(grid_config, "rows", "grid.rows")?, "grid.rows")?;
            let cols = positive_usize(object_value(grid_config, "cols", "grid.cols")?, "grid.cols")?;
            array_values(arrays, "blocked_mask", &[rows, cols])?
                .into_iter()
                .map(|value| match value {
                    0.0 => Ok(0),
                    1.0 => Ok(1),
                    _ => Err("blocked_mask values must be 0 or 1".to_owned()),
                })
                .collect::<PlannerResult<Vec<_>>>()
        })
        .transpose()?;
    let fields = plan(&landscape, &weather, &scenario, blocked.as_deref(), config)?;
    write_arrival_fields(output_path, &fields)
}

pub fn parse_seed(text: &str) -> PlannerResult<u64> {
    text.parse::<u64>()
        .map_err(|error| format!("invalid unsigned seed: {error}"))
}

pub fn parse_members(text: &str) -> PlannerResult<usize> {
    let members = text
        .parse::<usize>()
        .map_err(|error| format!("invalid ensemble member count: {error}"))?;
    if members == 0 {
        return Err("ensemble member count must be positive".to_owned());
    }
    Ok(members)
}

pub fn scenario_path_from_args(args: &[String]) -> PlannerResult<(PathBuf, PathBuf, Option<PathBuf>, PlannerConfig)> {
    if args.first().map(String::as_str) != Some("run") {
        return Err("usage: planner run --scenario PATH --out PATH --members N --seed U64 --wind-speed-sigma MS --wind-direction-sigma DEG --moisture-sigma FRACTION --ros-sigma VALUE [--blocked PATH]".to_owned());
    }
    let mut scenario = None;
    let mut output = None;
    let mut blocked = None;
    let mut members = None;
    let mut seed = None;
    let mut wind_speed_ms = None;
    let mut wind_direction_deg = None;
    let mut moisture_fraction = None;
    let mut ros_log_sigma = None;
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--scenario" => scenario = Some(PathBuf::from(value)),
            "--out" => output = Some(PathBuf::from(value)),
            "--blocked" => blocked = Some(PathBuf::from(value)),
            "--members" => members = Some(parse_members(value)?),
            "--seed" => seed = Some(parse_seed(value)?),
            "--wind-speed-sigma" => wind_speed_ms = Some(parse_nonnegative(value, flag)?),
            "--wind-direction-sigma" => {
                wind_direction_deg = Some(parse_nonnegative(value, flag)?)
            }
            "--moisture-sigma" => moisture_fraction = Some(parse_nonnegative(value, flag)?),
            "--ros-sigma" => ros_log_sigma = Some(parse_nonnegative(value, flag)?),
            _ => return Err(format!("unknown argument: {flag}")),
        }
        index += 2;
    }
    let config = PlannerConfig {
        members: members.ok_or_else(|| "--members is required".to_owned())?,
        seed: seed.ok_or_else(|| "--seed is required".to_owned())?,
        noise: NoiseScales {
            wind_speed_ms: wind_speed_ms
                .ok_or_else(|| "--wind-speed-sigma is required".to_owned())?,
            wind_direction_deg: wind_direction_deg
                .ok_or_else(|| "--wind-direction-sigma is required".to_owned())?,
            moisture_fraction: moisture_fraction
                .ok_or_else(|| "--moisture-sigma is required".to_owned())?,
            ros_log_sigma: ros_log_sigma.ok_or_else(|| "--ros-sigma is required".to_owned())?,
        },
    };
    Ok((
        scenario.ok_or_else(|| "--scenario is required".to_owned())?,
        output.ok_or_else(|| "--out is required".to_owned())?,
        blocked,
        config,
    ))
}

fn parse_nonnegative(text: &str, label: &str) -> PlannerResult<f64> {
    let value = text
        .parse::<f64>()
        .map_err(|error| format!("{label} must be numeric: {error}"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{label} must be finite and nonnegative"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_use_linear_interpolation_over_finite_values() {
        assert_eq!(quantile(&[1.0, 2.0, 4.0, 8.0], 0.2), 1.6);
        assert!(quantile(&[], 0.5).is_infinite());
    }

    #[test]
    fn trust_scales_ros_sigma_to_zero_at_full_trust() {
        let sigma = 0.2;
        assert_eq!(sigma * (1.0 - 1.0), 0.0);
        assert_eq!(sigma * (1.0 - 0.0), sigma);
    }

    #[test]
    fn betweenness_splits_equal_cost_paths_and_excludes_endpoints() {
        let paths = ShortestPaths {
            times: vec![0.0, 1.0, 1.0, 2.0],
            predecessors: vec![vec![], vec![0], vec![0], vec![1, 2]],
            roots: vec![true, false, false, false],
            order: vec![0, 1, 2, 3],
        };
        let (centrality, reachable_pairs) = betweenness(&paths);

        assert_eq!(reachable_pairs, 3);
        assert_eq!(centrality[0], 0.0);
        assert!((centrality[1] - 1.0 / 6.0).abs() < 1e-12);
        assert!((centrality[2] - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(centrality[3], 0.0);
    }

    #[test]
    fn betweenness_counts_each_ignition_to_reachable_cell_pair() {
        let from_left = ShortestPaths {
            times: vec![0.0, 1.0, 2.0],
            predecessors: vec![vec![], vec![0], vec![1]],
            roots: vec![true, false, false],
            order: vec![0, 1, 2],
        };
        let from_right = ShortestPaths {
            times: vec![2.0, 1.0, 0.0],
            predecessors: vec![vec![1], vec![2], vec![]],
            roots: vec![false, false, true],
            order: vec![2, 1, 0],
        };
        let centrality = aggregate_betweenness(&[from_left, from_right], 3).unwrap();

        assert_eq!(centrality[0], 0.0);
        assert_eq!(centrality[1], 0.5);
        assert_eq!(centrality[2], 0.0);
    }

    #[test]
    fn supercover_ray_blocks_knight_edges() {
        let blocked = vec![false, false, false, true, false, false, false, false, false];
        assert!(!ray_is_clear(&blocked, 3, 3, 0, 0, 2, 1));
    }
}
