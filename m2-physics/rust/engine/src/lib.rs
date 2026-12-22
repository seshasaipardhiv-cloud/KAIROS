use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use zip::result::ZipError;
use zip::ZipArchive;

pub type EngineResult<T> = Result<T, String>;

const GAMMA: u64 = 0x9e3779b97f4a7c15;
const MUL1: u64 = 0xbf58476d1ce4e5b9;
const MUL2: u64 = 0x94d049bb133111eb;
const UNIFORM_SCALE: f64 = 4_503_599_627_370_496.0;

fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(MUL1);
    z = (z ^ (z >> 27)).wrapping_mul(MUL2);
    z ^ (z >> 31)
}

pub fn noise(seed: u64, cell_id: u64, step: u64, stream_id: u64) -> u64 {
    let value = splitmix64(seed ^ cell_id);
    let value = splitmix64(value ^ step);
    splitmix64(value ^ stream_id)
}

pub fn uniform(seed: u64, cell_id: u64, step: u64, stream_id: u64) -> f64 {
    ((noise(seed, cell_id, step, stream_id) >> 12) as f64 + 0.5) / UNIFORM_SCALE
}

pub fn normal(
    seed: u64,
    cell_id: u64,
    step: u64,
    stream_id_1: u64,
    stream_id_2: u64,
) -> Result<f64, String> {
    if stream_id_1 == stream_id_2 {
        return Err("normal requires two distinct stream IDs".to_owned());
    }
    let u1 = uniform(seed, cell_id, step, stream_id_1);
    let u2 = uniform(seed, cell_id, step, stream_id_2);
    Ok((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos())
}

pub fn lognormal(
    mu: f64,
    sigma: f64,
    seed: u64,
    cell_id: u64,
    step: u64,
    stream_id_1: u64,
    stream_id_2: u64,
) -> Result<f64, String> {
    if !mu.is_finite() {
        return Err("mu must be finite".to_owned());
    }
    if !sigma.is_finite() || sigma < 0.0 {
        return Err("sigma must be finite and nonnegative".to_owned());
    }
    Ok((mu + sigma * normal(seed, cell_id, step, stream_id_1, stream_id_2)?).exp())
}

#[derive(Clone, Debug, PartialEq)]
pub struct NpyArray {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn new(dtype: impl Into<String>, shape: Vec<usize>, data: Vec<u8>) -> EngineResult<Self> {
        let dtype = dtype.into();
        let width = dtype_width(&dtype).ok_or_else(|| format!("unsupported NPY dtype: {dtype}"))?;
        let count = shape_product(&shape)?;
        if count.checked_mul(width) != Some(data.len()) {
            return Err(format!("NPY data length does not match dtype {dtype} and shape {shape:?}"));
        }
        Ok(Self { dtype, shape, data })
    }

    pub fn from_f32(shape: Vec<usize>, values: &[f64]) -> EngineResult<Self> {
        if shape_product(&shape)? != values.len() {
            return Err("value count does not match array shape".to_owned());
        }
        let data = values.iter().flat_map(|value| (*value as f32).to_le_bytes()).collect();
        Self::new("<f4", shape, data)
    }

    pub fn from_i8(shape: Vec<usize>, values: &[i8]) -> EngineResult<Self> {
        if shape_product(&shape)? != values.len() {
            return Err("value count does not match array shape".to_owned());
        }
        Self::new("|i1", shape, values.iter().map(|value| *value as u8).collect())
    }

    pub fn values_f64(&self) -> EngineResult<Vec<f64>> {
        let mut values = Vec::with_capacity(shape_product(&self.shape)?);
        match self.dtype.as_str() {
            "<f4" | "=f4" => values.extend(self.data.chunks_exact(4).map(|bytes| {
                f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")) as f64
            })),
            "<f8" | "=f8" => values.extend(self.data.chunks_exact(8).map(|bytes| {
                f64::from_le_bytes(bytes.try_into().expect("eight-byte chunk"))
            })),
            "|u1" | "<u1" => values.extend(self.data.iter().map(|value| *value as f64)),
            "|i1" | "<i1" => values.extend(self.data.iter().map(|value| *value as i8 as f64)),
            "<i2" | "=i2" => values.extend(self.data.chunks_exact(2).map(|bytes| {
                i16::from_le_bytes(bytes.try_into().expect("two-byte chunk")) as f64
            })),
            "<i8" | "=i8" => values.extend(self.data.chunks_exact(8).map(|bytes| {
                i64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")) as f64
            })),
            "<u8" | "=u8" => values.extend(self.data.chunks_exact(8).map(|bytes| {
                u64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")) as f64
            })),
            dtype => return Err(format!("unsupported NPY dtype: {dtype}")),
        }
        Ok(values)
    }

    pub fn to_npy(&self) -> EngineResult<Vec<u8>> {
        let shape = match self.shape.as_slice() {
            [] => "()".to_owned(),
            [only] => format!("({only},)"),
            dimensions => format!("({})", dimensions.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
        };
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}",
            self.dtype
        ).into_bytes();
        let padding = (16 - ((10 + header.len() + 1) % 16)) % 16;
        header.extend(std::iter::repeat_n(b' ', padding));
        header.push(b'\n');
        let header_len = u16::try_from(header.len()).map_err(|_| "NPY v1 header is too large".to_owned())?;
        let mut output = Vec::with_capacity(10 + header.len() + self.data.len());
        output.extend_from_slice(b"\x93NUMPY\x01\x00");
        output.extend_from_slice(&header_len.to_le_bytes());
        output.extend_from_slice(&header);
        output.extend_from_slice(&self.data);
        Ok(output)
    }

    pub fn from_npy(content: &[u8]) -> EngineResult<Self> {
        if content.len() < 10 || &content[..6] != b"\x93NUMPY" {
            return Err("invalid NPY magic or truncated header".to_owned());
        }
        let (header_start, header_length) = match content[6] {
            1 if content[7] == 0 => (10usize, u16::from_le_bytes([content[8], content[9]]) as usize),
            2 | 3 if content.len() >= 12 => (
                12usize,
                u32::from_le_bytes(content[8..12].try_into().expect("four-byte header length")) as usize,
            ),
            _ => return Err(format!("unsupported NPY version: {}.{}", content[6], content[7])),
        };
        let header_end = header_start.checked_add(header_length)
            .filter(|end| *end <= content.len())
            .ok_or_else(|| "truncated NPY header".to_owned())?;
        let header = std::str::from_utf8(&content[header_start..header_end])
            .map_err(|error| format!("invalid NPY header encoding: {error}"))?;
        if header_value(header, "fortran_order")?.split(',').next().unwrap_or("").trim() != "False" {
            return Err("NPY array must be C-contiguous".to_owned());
        }
        let dtype = parse_quoted(header_value(header, "descr")?)?;
        let shape = parse_shape(header_value(header, "shape")?)?;
        Self::new(dtype, shape, content[header_end..].to_vec())
    }
}

fn dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "<f4" | "=f4" | "<i4" | "=i4" => Some(4),
        "<f8" | "=f8" | "<i8" | "=i8" | "<u8" | "=u8" => Some(8),
        "<i2" | "=i2" => Some(2),
        "|u1" | "<u1" | "|i1" | "<i1" => Some(1),
        _ => None,
    }
}

fn shape_product(shape: &[usize]) -> EngineResult<usize> {
    shape.iter().try_fold(1usize, |total, dimension| total.checked_mul(*dimension))
        .ok_or_else(|| "array shape size overflows usize".to_owned())
}

fn header_value<'a>(header: &'a str, key: &str) -> EngineResult<&'a str> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let position = header.find(&single).or_else(|| header.find(&double))
        .ok_or_else(|| format!("NPY header is missing {key}"))?;
    let after_key = &header[position + key.len() + 2..];
    let (_, value) = after_key.split_once(':')
        .ok_or_else(|| format!("NPY header has malformed {key}"))?;
    Ok(value.trim_start())
}

fn parse_quoted(value: &str) -> EngineResult<String> {
    let quote = value.chars().next().ok_or_else(|| "empty NPY dtype".to_owned())?;
    if quote != '\'' && quote != '"' {
        return Err("NPY dtype must be quoted".to_owned());
    }
    let tail = &value[quote.len_utf8()..];
    let end = tail.find(quote).ok_or_else(|| "unterminated NPY dtype".to_owned())?;
    Ok(tail[..end].to_owned())
}

fn parse_shape(value: &str) -> EngineResult<Vec<usize>> {
    let start = value.find('(').ok_or_else(|| "NPY shape must be a tuple".to_owned())?;
    let end = value[start + 1..].find(')').map(|offset| start + 1 + offset)
        .ok_or_else(|| "unterminated NPY shape".to_owned())?;
    value[start + 1..end].split(',')
        .map(str::trim)
        .filter(|dimension| !dimension.is_empty())
        .map(|dimension| dimension.parse::<usize>().map_err(|error| format!("invalid NPY dimension: {error}")))
        .collect()
}

pub fn read_npz(path: impl AsRef<Path>) -> EngineResult<HashMap<String, NpyArray>> {
    let file = File::open(path.as_ref()).map_err(|error| format!("open NPZ: {error}"))?;
    let mut archive = ZipArchive::new(file).map_err(zip_error)?;
    let mut arrays = HashMap::new();
    for index in 0..archive.len() {
        let mut member = archive.by_index(index).map_err(zip_error)?;
        let name = member.name().map_err(zip_error)?.into_owned();
        if !name.ends_with(".npy") {
            continue;
        }
        let array_name = &name[..name.len() - 4];
        if array_name.is_empty() || array_name.contains('/') || arrays.contains_key(array_name) {
            return Err(format!("invalid or duplicate NPZ array name: {array_name:?}"));
        }
        let mut content = Vec::new();
        member.read_to_end(&mut content).map_err(|error| format!("read NPZ member: {error}"))?;
        arrays.insert(array_name.to_owned(), NpyArray::from_npy(&content)?);
    }
    if arrays.is_empty() {
        return Err(format!("NPZ archive contains no arrays: {}", path.as_ref().display()));
    }
    Ok(arrays)
}

pub fn write_npz(
    path: impl AsRef<Path>,
    arrays: &BTreeMap<String, NpyArray>,
    extra_members: &BTreeMap<String, Vec<u8>>,
) -> EngineResult<()> {
    if arrays.is_empty() {
        return Err("cannot write an empty NPZ archive".to_owned());
    }
    let destination = path.as_ref();
    if let Some(parent) = destination.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|error| format!("create NPZ output directory: {error}"))?;
    }
    let file = File::create(destination).map_err(|error| format!("create NPZ: {error}"))?;
    let mut archive = zip::write::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored)
        .last_modified_time(zip::DateTime::DEFAULT)
        .unix_permissions(0o600);
    for (name, array) in arrays {
        if name.is_empty() || name.contains('/') || name.ends_with(".npy") {
            return Err(format!("invalid NPZ array name: {name:?}"));
        }
        archive.start_file(format!("{name}.npy"), options).map_err(zip_error)?;
        archive.write_all(&array.to_npy()?).map_err(|error| format!("write NPZ member: {error}"))?;
    }
    for (name, content) in extra_members {
        if name.is_empty() || name.contains('/') || name.ends_with(".npy") {
            return Err(format!("invalid NPZ extra member name: {name:?}"));
        }
        archive.start_file(name, options).map_err(zip_error)?;
        archive.write_all(content).map_err(|error| format!("write NPZ metadata: {error}"))?;
    }
    archive.finish().map_err(zip_error)?;
    Ok(())
}

fn zip_error(error: ZipError) -> String {
    format!("NPZ ZIP error: {error}")
}

#[derive(Clone, Copy)]
struct Fuel {
    depth_m: f64,
    sigma_m_inv: f64,
    rho_p_kg_m3: f64,
    heat_kj_kg: f64,
    total_mineral: f64,
    effective_mineral: f64,
    moisture_extinction: f64,
    burn_duration_min: f64,
}

fn fuel_properties(fuel_id: i64) -> EngineResult<Fuel> {
    let fuel = match fuel_id {
        1 => Fuel { depth_m: 0.20, sigma_m_inv: 5000.0, rho_p_kg_m3: 512.0, heat_kj_kg: 18600.0, total_mineral: 0.055, effective_mineral: 0.010, moisture_extinction: 0.30, burn_duration_min: 20.0 },
        2 => Fuel { depth_m: 0.50, sigma_m_inv: 3000.0, rho_p_kg_m3: 512.0, heat_kj_kg: 18600.0, total_mineral: 0.055, effective_mineral: 0.010, moisture_extinction: 0.25, burn_duration_min: 45.0 },
        3 => Fuel { depth_m: 1.00, sigma_m_inv: 1500.0, rho_p_kg_m3: 512.0, heat_kj_kg: 18600.0, total_mineral: 0.055, effective_mineral: 0.010, moisture_extinction: 0.20, burn_duration_min: 90.0 },
        _ => return Err(format!("unknown synthetic fuel_id: {fuel_id}")),
    };
    Ok(fuel)
}

pub fn fuel_burn_duration_min(fuel_id: i64) -> EngineResult<f64> {
    Ok(fuel_properties(fuel_id)?.burn_duration_min)
}

pub fn head_spread(
    fuel_id: i64,
    fuel_load_kg_m2: f64,
    moisture_fraction: f64,
    wind_speed_ms: f64,
    wind_to_deg: f64,
    slope_rad: f64,
    downslope_aspect_rad: f64,
) -> EngineResult<(f64, Option<f64>)> {
    let fuel = fuel_properties(fuel_id)?;
    let inputs = [fuel_load_kg_m2, moisture_fraction, wind_speed_ms, wind_to_deg, slope_rad, downslope_aspect_rad];
    if inputs.iter().any(|value| !value.is_finite()) {
        return Err("fuel and weather inputs must be finite".to_owned());
    }
    if fuel_load_kg_m2 < 0.0 || moisture_fraction < 0.0 || wind_speed_ms < 0.0 {
        return Err("load, moisture, and wind speed must be nonnegative".to_owned());
    }
    if !(0.0..std::f64::consts::FRAC_PI_2).contains(&slope_rad) {
        return Err("slope_rad must be in [0, pi/2)".to_owned());
    }
    if fuel_load_kg_m2 == 0.0 || moisture_fraction >= fuel.moisture_extinction {
        return Ok((0.0, None));
    }

    let w0 = fuel_load_kg_m2 * 0.2048161436;
    let depth = fuel.depth_m * 3.280839895;
    let sigma = fuel.sigma_m_inv * 0.3048;
    let rho_p = fuel.rho_p_kg_m3 * 0.0624279606;
    let heat = fuel.heat_kj_kg * 0.429922614;
    let rho_b = w0 / depth;
    let beta = rho_b / rho_p;
    let beta_opt = 3.348 * sigma.powf(-0.8189);
    let reaction_a = 1.0 / (4.774 * sigma.powf(0.1) - 7.27);
    let reaction_max = sigma.powf(1.5) / (495.0 + 0.0594 * sigma.powf(1.5));
    let reaction_velocity = reaction_max
        * (beta / beta_opt).powf(reaction_a)
        * (reaction_a * (1.0 - beta / beta_opt)).exp();
    let moisture_ratio = moisture_fraction / fuel.moisture_extinction;
    let moisture_damping = (1.0 - 2.59 * moisture_ratio + 5.11 * moisture_ratio.powi(2)
        - 3.52 * moisture_ratio.powi(3)).max(0.0);
    let mineral_damping = 0.174 * fuel.effective_mineral.powf(-0.19);
    // Rothermel (1972) Eq. 24: net fuel loading excludes total inorganic mineral content S_T.
    let net_load = w0 * (1.0 - fuel.total_mineral);
    let reaction_intensity = reaction_velocity * net_load * heat * moisture_damping * mineral_damping;
    let propagating_flux = ((0.792 + 0.681 * sigma.sqrt()) * (beta + 0.1)).exp()
        / (192.0 + 0.2595 * sigma);
    let effective_heating = (-138.0 / sigma).exp();
    let heat_ignition = 250.0 + 1116.0 * moisture_fraction;
    let wind_c = 7.47 * (-0.133 * sigma.powf(0.55)).exp();
    let wind_b = 0.02526 * sigma.powf(0.54);
    let wind_e = 0.715 * (-3.59e-4 * sigma).exp();
    let wind_ft_min = wind_speed_ms * 196.8503937008;
    let wind_factor = if wind_ft_min > 0.0 {
        wind_c * wind_ft_min.powf(wind_b) * (beta / beta_opt).powf(-wind_e)
    } else {
        0.0
    };
    let slope_factor = 5.275 * beta.powf(-0.3) * slope_rad.tan().powi(2);
    let rate_ft_min = reaction_intensity * propagating_flux * (1.0 + wind_factor + slope_factor)
        / (rho_b * effective_heating * heat_ignition);
    let rate_m_min = rate_ft_min / 3.280839895;
    if !rate_m_min.is_finite() || rate_m_min < 0.0 {
        return Err("fuel/weather inputs produce an invalid spread rate".to_owned());
    }
    let wind_bearing = wind_to_deg.rem_euclid(360.0).to_radians();
    let uphill_bearing = downslope_aspect_rad + std::f64::consts::PI;
    let east = wind_factor * wind_bearing.sin() + slope_factor * uphill_bearing.sin();
    let north = wind_factor * wind_bearing.cos() + slope_factor * uphill_bearing.cos();
    if east.hypot(north) <= 1e-14 {
        return Ok((rate_m_min, None));
    }
    Ok((rate_m_min, Some(east.atan2(north).to_degrees().rem_euclid(360.0))))
}

pub fn directional_spread_m_min(
    fuel_id: i64,
    fuel_load_kg_m2: f64,
    moisture_fraction: f64,
    wind_speed_ms: f64,
    wind_to_deg: f64,
    slope_rad: f64,
    downslope_aspect_rad: f64,
    spread_bearing_deg: f64,
    ellipse_lbr: f64,
) -> EngineResult<f64> {
    if !spread_bearing_deg.is_finite() || !ellipse_lbr.is_finite() || ellipse_lbr < 1.0 {
        return Err("spread bearing must be finite and ellipse_lbr must be at least 1".to_owned());
    }
    let (head_rate, heading) = head_spread(
        fuel_id, fuel_load_kg_m2, moisture_fraction, wind_speed_ms, wind_to_deg, slope_rad, downslope_aspect_rad
    )?;
    let Some(heading) = heading else { return Ok(head_rate) };
    let eccentricity = (1.0 - 1.0 / ellipse_lbr.powi(2)).sqrt();
    let angle = (spread_bearing_deg - heading).to_radians();
    Ok(head_rate * (1.0 - eccentricity) / (1.0 - eccentricity * angle.cos()))
}

pub const UNBURNED: i8 = 0;
pub const BURNING: i8 = 1;
pub const BURNED: i8 = 2;
pub const CONTAINED: i8 = 3;
pub const NON_BURNABLE: i8 = 4;

const NEIGHBORS: [(isize, isize); 16] = [
    (-2, -1), (-2, 1), (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
    (0, -1), (0, 1), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, -1), (2, 1),
];

#[derive(Clone, Debug)]
struct Ignition {
    cell: usize,
    time: f64,
}

#[derive(Clone, Debug)]
pub struct SimulationState {
    scenario: serde_json::Value,
    pub rows: usize,
    pub cols: usize,
    cell_m: f64,
    dt_min: f64,
    fuel_id: Vec<i64>,
    fuel_load: Vec<f64>,
    slope: Vec<f64>,
    aspect: Vec<f64>,
    moisture: Vec<f64>,
    times: Vec<f64>,
    wind_speed: Vec<f64>,
    wind_to: Vec<f64>,
    pub state: Vec<i8>,
    pub arrival_min: Vec<f64>,
    burnout_min: Vec<f64>,
    fuel_remaining: Vec<f64>,
    moist_boost: Vec<f64>,
    suppression: Vec<f64>,
    ignitions: Vec<Ignition>,
    ignition_index: usize,
    units: Vec<[f64; 5]>,
    edge_progress: HashMap<(usize, usize), f64>,
    candidate_times: Vec<f64>,
    spot_sources: Vec<usize>,
    pub state_history: Vec<Vec<i8>>,
}

fn value<'a>(parent: &'a serde_json::Value, key: &str, label: &str) -> EngineResult<&'a serde_json::Value> {
    parent.get(key).ok_or_else(|| format!("{label} is required"))
}

fn number(value: &serde_json::Value, label: &str) -> EngineResult<f64> {
    let number = value.as_f64().ok_or_else(|| format!("{label} must be a finite number"))?;
    if !number.is_finite() {
        return Err(format!("{label} must be a finite number"));
    }
    Ok(number)
}

fn positive_integer(value: &serde_json::Value, label: &str) -> EngineResult<usize> {
    let integer = value.as_u64().ok_or_else(|| format!("{label} must be a positive integer"))?;
    let integer = usize::try_from(integer).map_err(|_| format!("{label} is too large"))?;
    if integer == 0 {
        return Err(format!("{label} must be a positive integer"));
    }
    Ok(integer)
}

fn optional_number<'a>(
    parent: &'a serde_json::Value,
    key: &str,
    default: f64,
    label: &str,
) -> EngineResult<f64> {
    match parent.get(key) {
        Some(value) => number(value, label),
        None => Ok(default),
    }
}

fn array_values(
    arrays: &HashMap<String, NpyArray>,
    name: &str,
    shape: &[usize],
) -> EngineResult<Vec<f64>> {
    let array = arrays.get(name).ok_or_else(|| format!("missing required array: {name}"))?;
    if array.shape != shape {
        return Err(format!("{name} has shape {:?}; expected {shape:?}", array.shape));
    }
    array.values_f64()
}

fn mask_values(values: Vec<f64>, name: &str) -> EngineResult<Vec<u8>> {
    values.into_iter().map(|value| match value {
        0.0 => Ok(0),
        1.0 => Ok(1),
        _ => Err(format!("{name} values must be 0 or 1")),
    }).collect()
}

pub fn init(
    landscape: &HashMap<String, NpyArray>,
    weather: &HashMap<String, NpyArray>,
    scenario: &serde_json::Value,
) -> EngineResult<SimulationState> {
    let config = value(scenario, "config", "scenario.config")?;
    let grid = value(config, "grid", "scenario.config.grid")?;
    let rows = positive_integer(value(grid, "rows", "grid.rows")?, "grid.rows")?;
    let cols = positive_integer(value(grid, "cols", "grid.cols")?, "grid.cols")?;
    let cell_m = number(value(grid, "cell_m", "grid.cell_m")?, "grid.cell_m")?;
    let dt_min = number(value(grid, "dt_min", "grid.dt_min")?, "grid.dt_min")?;
    if cell_m <= 0.0 || dt_min <= 0.0 {
        return Err("grid.cell_m and grid.dt_min must be positive".to_owned());
    }
    let shape = [rows, cols];
    let size = rows.checked_mul(cols).ok_or_else(|| "grid size overflows usize".to_owned())?;
    let fuel_id_values = array_values(landscape, "fuel_id", &shape)?;
    let mut fuel_id = Vec::with_capacity(size);
    for id in fuel_id_values {
        if id.fract() != 0.0 || id < i64::MIN as f64 || id > i64::MAX as f64 {
            return Err("fuel_id must contain integers".to_owned());
        }
        fuel_id.push(id as i64);
    }
    let fuel_load = array_values(landscape, "fuel_load_kgm2", &shape)?;
    let slope = array_values(landscape, "slope_rad", &shape)?;
    let aspect = array_values(landscape, "aspect_rad", &shape)?;
    let moisture = array_values(landscape, "m_dead", &shape)?;
    let valid = mask_values(array_values(landscape, "valid_mask", &shape)?, "valid_mask")?;
    let water = mask_values(array_values(landscape, "water_mask", &shape)?, "water_mask")?;
    let road = if landscape.contains_key("road_mask") {
        mask_values(array_values(landscape, "road_mask", &shape)?, "road_mask")?
    } else {
        vec![0u8; size]
    };

    let time_array = weather.get("t_min").ok_or_else(|| "missing required array: t_min".to_owned())?;
    if time_array.shape.len() != 1 || time_array.shape[0] == 0 {
        return Err("weather.t_min must contain at least one tick".to_owned());
    }
    let ticks = time_array.shape[0];
    let times = time_array.values_f64()?;
    let wind_speed = array_values(weather, "wind_speed_ms", &[ticks])?;
    let wind_to = array_values(weather, "wind_to_deg", &[ticks])?;
    for tick in 0..ticks {
        if !times[tick].is_finite() || !wind_speed[tick].is_finite() || !wind_to[tick].is_finite() {
            return Err("weather values must be finite".to_owned());
        }
        if tick > 0 {
            let interval = times[tick] - times[tick - 1];
            if interval <= 0.0 || (interval - dt_min).abs() > 1e-6_f64.max(dt_min.abs() * 1e-6) {
                return Err("weather.t_min spacing must equal grid.dt_min".to_owned());
            }
        }
        if wind_speed[tick] < 0.0 {
            return Err("wind_speed_ms must be nonnegative".to_owned());
        }
    }

    let mut states = Vec::with_capacity(size);
    for index in 0..size {
        if !fuel_load[index].is_finite() || !moisture[index].is_finite() || fuel_load[index] < 0.0 || moisture[index] < 0.0 {
            return Err("fuel load and dead-fuel moisture must be finite and nonnegative".to_owned());
        }
        if !slope[index].is_finite() || !aspect[index].is_finite() {
            return Err("slope and aspect must be finite".to_owned());
        }
        if valid[index] == 0 || water[index] == 1 || road[index] == 1 || fuel_load[index] == 0.0 {
            states.push(NON_BURNABLE);
        } else {
            fuel_properties(fuel_id[index])?;
            states.push(UNBURNED);
        }
    }

    let seed = scenario.get("seed").map_or(Ok(0), |value| {
        value.as_u64().ok_or_else(|| "scenario.seed must be an unsigned 64-bit integer".to_owned())
    })?;
    let fire = config.get("fire").unwrap_or(&serde_json::Value::Null);
    if !fire.is_null() && !fire.is_object() {
        return Err("scenario.config.fire must be an object".to_owned());
    }
    if let Some(duration) = fire.get("burn_duration_min") {
        if number(duration, "fire.burn_duration_min")? <= 0.0 {
            return Err("fire.burn_duration_min must be positive".to_owned());
        }
    }
    let ellipse_lbr = optional_number(fire, "ellipse_lbr", 2.0, "fire.ellipse_lbr")?;
    if ellipse_lbr < 1.0 {
        return Err("fire.ellipse_lbr must be at least 1".to_owned());
    }
    let spotting = config.get("spotting").unwrap_or(&serde_json::Value::Null);
    if !spotting.is_null() && !spotting.is_object() {
        return Err("scenario.config.spotting must be an object".to_owned());
    }
    if spotting.get("enabled").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        let probability = number(value(spotting, "probability_per_cell_tick", "spotting.probability_per_cell_tick")?, "spotting.probability_per_cell_tick")?;
        let maximum = number(value(spotting, "max_distance_m", "spotting.max_distance_m")?, "spotting.max_distance_m")?;
        if !(0.0..=1.0).contains(&probability) || maximum < cell_m {
            return Err("invalid spotting probability or max_distance_m".to_owned());
        }
    }

    let ignition_values = scenario.get("ignitions").and_then(serde_json::Value::as_array)
        .ok_or_else(|| "scenario.ignitions must be an array".to_owned())?;
    let mut ignitions = Vec::with_capacity(ignition_values.len());
    for ignition in ignition_values {
        let row = positive_or_zero(value(ignition, "row", "ignition.row")?, "ignition.row")?;
        let col = positive_or_zero(value(ignition, "col", "ignition.col")?, "ignition.col")?;
        let time = number(value(ignition, "t_min", "ignition.t_min")?, "ignition.t_min")?;
        if row >= rows || col >= cols || time < 0.0 {
            return Err("ignition is outside the grid or before time zero".to_owned());
        }
        let cell = row * cols + col;
        if states[cell] == NON_BURNABLE {
            return Err("ignition cannot target a non-burnable cell".to_owned());
        }
        ignitions.push(Ignition { cell, time });
    }
    ignitions.sort_by(|left, right| left.time.total_cmp(&right.time).then(left.cell.cmp(&right.cell)));

    let mut units = Vec::new();
    if let Some(specs) = scenario.get("units") {
        let specs = specs.as_array().ok_or_else(|| "scenario.units must be an array".to_owned())?;
        for spec in specs {
            let count = spec.get("count").and_then(serde_json::Value::as_u64)
                .ok_or_else(|| "unit count must be a nonnegative integer".to_owned())?;
            let count = usize::try_from(count).map_err(|_| "unit count is too large".to_owned())?;
            let start = spec.get("start_rc").and_then(serde_json::Value::as_array)
                .filter(|coords| coords.len() == 2).ok_or_else(|| "unit start_rc must contain [row, col]".to_owned())?;
            let row = positive_or_zero(&start[0], "unit start_rc row")?;
            let col = positive_or_zero(&start[1], "unit start_rc col")?;
            if row >= rows || col >= cols {
                return Err("unit start_rc is outside the grid".to_owned());
            }
            units.extend(std::iter::repeat_n([row as f64, col as f64, 0.0, 0.0, 0.0], count));
        }
    }

    let _ = seed;
    Ok(SimulationState {
        scenario: scenario.clone(), rows, cols, cell_m, dt_min, fuel_id,
        fuel_remaining: fuel_load.clone(), fuel_load,
        slope, aspect, moisture, times, wind_speed, wind_to,
        state: states, arrival_min: vec![f64::INFINITY; size], burnout_min: vec![f64::INFINITY; size],
        moist_boost: vec![0.0; size], suppression: vec![0.0; size],
        ignitions,
        ignition_index: 0,
        units,
        edge_progress: HashMap::with_capacity(size.saturating_mul(16)),
        candidate_times: vec![f64::INFINITY; size],
        spot_sources: Vec::with_capacity(size),
        state_history: vec![vec![UNBURNED; size]; ticks],
    })
}

fn positive_or_zero(value: &serde_json::Value, label: &str) -> EngineResult<usize> {
    let integer = value.as_u64().ok_or_else(|| format!("{label} must be a nonnegative integer"))?;
    usize::try_from(integer).map_err(|_| format!("{label} is too large"))
}

fn ignite(state: &mut SimulationState, cell: usize, time: f64) -> EngineResult<()> {
    if state.state[cell] != UNBURNED {
        return Ok(());
    }
    state.state[cell] = BURNING;
    state.arrival_min[cell] = time;
    let fire = state.scenario.get("config").and_then(|config| config.get("fire"));
    let duration = match fire.and_then(|fire| fire.get("burn_duration_min")) {
        Some(value) => number(value, "fire.burn_duration_min")?,
        None => fuel_properties(state.fuel_id[cell])?.burn_duration_min,
    };
    state.burnout_min[cell] = time + duration;
    Ok(())
}

/// Activate any scheduled ignitions with `t_min <= 0.0` without advancing tick 0.
pub fn ignite_initial(state: &mut SimulationState) -> EngineResult<()> {
    let due: Vec<(usize, f64)> = state
        .ignitions
        .iter()
        .filter(|ignition| ignition.time <= 0.0)
        .map(|ignition| (ignition.cell, ignition.time))
        .collect();
    for (cell, time) in due {
        ignite(state, cell, time)?;
    }
    Ok(())
}

fn action_cells(action: &serde_json::Value, rows: usize, cols: usize) -> EngineResult<Vec<usize>> {
    let Some(cells) = action.get("cells") else { return Ok(Vec::new()) };
    let cells = cells.as_array().ok_or_else(|| "action.cells must be an array".to_owned())?;
    cells.iter().map(|coordinate| {
        let coordinate = coordinate.as_array().filter(|coordinate| coordinate.len() == 2)
            .ok_or_else(|| "action cells must be integer [row, col] pairs".to_owned())?;
        let row = positive_or_zero(&coordinate[0], "action row")?;
        let col = positive_or_zero(&coordinate[1], "action col")?;
        if row >= rows || col >= cols {
            return Err("action cell is outside the grid".to_owned());
        }
        Ok(row * cols + col)
    }).collect()
}

fn apply_actions(state: &mut SimulationState, actions: &[serde_json::Value]) -> EngineResult<()> {
    for action in actions {
        let kind = action.get("kind").and_then(serde_json::Value::as_str)
            .ok_or_else(|| "each action requires a string kind".to_owned())?;
        if !["move", "build_line", "drop", "direct_attack", "observe", "hold"].contains(&kind) {
            return Err(format!("unsupported action kind: {kind:?}"));
        }
        let cells = action_cells(action, state.rows, state.cols)?;
        let amount = if kind == "drop" {
            let amount = number(value(action, "amount", "action.amount")?, "action.amount")?;
            if !(0.0..=1.0).contains(&amount) {
                return Err("drop amount must be in [0,1]".to_owned());
            }
            amount
        } else {
            0.0
        };
        for cell in cells {
            match kind {
                "build_line" if state.state[cell] != NON_BURNABLE => {
                    state.suppression[cell] = 1.0;
                    state.state[cell] = CONTAINED;
                }
                "drop" if ![CONTAINED, NON_BURNABLE].contains(&state.state[cell]) => {
                    state.moist_boost[cell] = (state.moist_boost[cell] + amount).min(1.0);
                    state.suppression[cell] = (state.suppression[cell] + amount).min(1.0);
                }
                "direct_attack" if state.state[cell] == BURNING => {
                    state.suppression[cell] = 1.0;
                    state.state[cell] = CONTAINED;
                    state.fuel_remaining[cell] = 0.0;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn python_round(value: f64) -> isize {
    let lower = value.floor();
    let fraction = value - lower;
    let rounded = if fraction < 0.5 {
        lower
    } else if fraction > 0.5 || lower.rem_euclid(2.0) != 0.0 {
        lower + 1.0
    } else {
        lower
    };
    rounded as isize
}

fn spot(state: &mut SimulationState, tick: usize, start_time: f64, wind_speed: f64, wind_to: f64) -> EngineResult<()> {
    let config = state.scenario.get("config").and_then(|config| config.get("spotting"));
    if !config.and_then(|config| config.get("enabled")).and_then(serde_json::Value::as_bool).unwrap_or(false) {
        return Ok(());
    }
    let config = config.expect("enabled spotting has a config");
    let probability = number(value(config, "probability_per_cell_tick", "spotting.probability_per_cell_tick")?, "spotting.probability_per_cell_tick")?;
    let max_distance = number(value(config, "max_distance_m", "spotting.max_distance_m")?, "spotting.max_distance_m")?;
    let seed = state.scenario.get("seed").and_then(serde_json::Value::as_u64).unwrap_or(0);
    state.spot_sources.clear();
    for (cell, code) in state.state.iter().enumerate() {
        if *code == BURNING && state.suppression[cell] < 1.0 {
            state.spot_sources.push(cell);
        }
    }
    for index in 0..state.spot_sources.len() {
        let source = state.spot_sources[index];
        if uniform(seed, source as u64, tick as u64, 1) >= probability {
            continue;
        }
        let distance = state.cell_m + uniform(seed, source as u64, tick as u64, 2) * (max_distance - state.cell_m);
        let u_dir = uniform(seed, source as u64, tick as u64, 3);
        let bearing = if wind_speed > 0.0 {
            (wind_to + (u_dir - 0.5) * 90.0).rem_euclid(360.0)
        } else {
            u_dir * 360.0
        };
        let (row, col) = (source / state.cols, source % state.cols);
        let target_row = python_round(row as f64 - distance * bearing.to_radians().cos() / state.cell_m);
        let target_col = python_round(col as f64 + distance * bearing.to_radians().sin() / state.cell_m);
        if target_row >= 0 && target_col >= 0 && (target_row as usize) < state.rows && (target_col as usize) < state.cols {
            let target = target_row as usize * state.cols + target_col as usize;
            if state.state[target] == UNBURNED && state.suppression[target] < 1.0 {
                ignite(state, target, start_time)?;
            }
        }
    }
    state.spot_sources.clear();
    Ok(())
}

fn maximum_head_rate(state: &SimulationState, wind_speed: f64, wind_to: f64) -> EngineResult<f64> {
    let mut maximum = 0.0_f64;
    for cell in 0..state.state.len() {
        if state.state[cell] != BURNING || state.suppression[cell] >= 1.0 {
            continue;
        }
        let (rate, _) = head_spread(
            state.fuel_id[cell], state.fuel_load[cell], state.moisture[cell] + state.moist_boost[cell],
            wind_speed, wind_to, state.slope[cell], state.aspect[cell],
        )?;
        maximum = maximum.max(rate);
    }
    Ok(maximum)
}

#[cfg(test)]
fn ray_cells(row: isize, col: isize, dr: isize, dc: isize) -> Vec<(isize, isize)> {
    let (end_row, end_col) = (row + dr, col + dc);
    let (mut x, mut y) = (col, row);
    let step_x = dc.signum();
    let step_y = dr.signum();
    let (delta_x, delta_y) = (dc.unsigned_abs() as f64, dr.unsigned_abs() as f64);
    let mut next_x = if delta_x > 0.0 { 0.5 / delta_x } else { f64::INFINITY };
    let mut next_y = if delta_y > 0.0 { 0.5 / delta_y } else { f64::INFINITY };
    let increment_x = if delta_x > 0.0 { 1.0 / delta_x } else { f64::INFINITY };
    let increment_y = if delta_y > 0.0 { 1.0 / delta_y } else { f64::INFINITY };
    let mut touched = Vec::new();
    while (x, y) != (end_col, end_row) {
        if (next_x - next_y).abs() <= 1e-14 {
            touched.push((y, x + step_x));
            touched.push((y + step_y, x));
            x += step_x;
            y += step_y;
            next_x += increment_x;
            next_y += increment_y;
            touched.push((y, x));
        } else if next_x < next_y {
            x += step_x;
            next_x += increment_x;
            touched.push((y, x));
        } else {
            y += step_y;
            next_y += increment_y;
            touched.push((y, x));
        }
    }
    touched
}

fn ray_is_clear(state: &SimulationState, row: isize, col: isize, dr: isize, dc: isize) -> bool {
    let (end_row, end_col) = (row + dr, col + dc);
    let (mut x, mut y) = (col, row);
    let step_x = dc.signum();
    let step_y = dr.signum();
    let (delta_x, delta_y) = (dc.unsigned_abs() as f64, dr.unsigned_abs() as f64);
    let mut next_x = if delta_x > 0.0 { 0.5 / delta_x } else { f64::INFINITY };
    let mut next_y = if delta_y > 0.0 { 0.5 / delta_y } else { f64::INFINITY };
    let increment_x = if delta_x > 0.0 { 1.0 / delta_x } else { f64::INFINITY };
    let increment_y = if delta_y > 0.0 { 1.0 / delta_y } else { f64::INFINITY };
    while (x, y) != (end_col, end_row) {
        if (next_x - next_y).abs() <= 1e-14 {
            if blocked(state, y, x + step_x) || blocked(state, y + step_y, x) {
                return false;
            }
            x += step_x;
            y += step_y;
            next_x += increment_x;
            next_y += increment_y;
            if blocked(state, y, x) {
                return false;
            }
        } else if next_x < next_y {
            x += step_x;
            next_x += increment_x;
            if blocked(state, y, x) {
                return false;
            }
        } else {
            y += step_y;
            next_y += increment_y;
            if blocked(state, y, x) {
                return false;
            }
        }
    }
    true
}

fn blocked(state: &SimulationState, row: isize, col: isize) -> bool {
    if row < 0 || col < 0 || row >= state.rows as isize || col >= state.cols as isize {
        return true;
    }
    let cell = row as usize * state.cols + col as usize;
    [BURNED, CONTAINED, NON_BURNABLE].contains(&state.state[cell]) || state.suppression[cell] >= 1.0
}

#[cfg(test)]
fn neighbors(state: &SimulationState, source: usize) -> Vec<(usize, usize, usize, f64)> {
    let row = source / state.cols;
    let col = source % state.cols;
    NEIGHBORS.iter().filter_map(|(dr, dc)| {
        let target_row = row as isize + dr;
        let target_col = col as isize + dc;
        if target_row < 0 || target_col < 0 || target_row >= state.rows as isize || target_col >= state.cols as isize {
            return None;
        }
        let target = target_row as usize * state.cols + target_col as usize;
        if state.state[target] != UNBURNED || ray_cells(row as isize, col as isize, *dr, *dc)
            .into_iter().any(|(r, c)| blocked(state, r, c)) {
            return None;
        }
        let distance = state.cell_m * ((*dr as f64).hypot(*dc as f64));
        Some((target, target_row as usize, target_col as usize, distance))
    }).collect()
}

pub fn step(state: &mut SimulationState, actions: &[serde_json::Value], tick: usize) -> EngineResult<()> {
    if tick >= state.times.len() {
        return Err("tick is outside the weather timeline".to_owned());
    }
    apply_actions(state, actions)?;
    let start_time = state.times[tick];
    let end_time = start_time + state.dt_min;
    let wind_speed = state.wind_speed[tick];
    let wind_to = state.wind_to[tick];
    // Expire burnouts due at or before start_time before launching spotting embers.
    for cell in 0..state.state.len() {
        if state.state[cell] == BURNING && state.burnout_min[cell] <= start_time {
            state.state[cell] = BURNED;
            state.fuel_remaining[cell] = 0.0;
        }
    }
    spot(state, tick, start_time, wind_speed, wind_to)?;
    // Include scheduled ignitions and spotted cells in CFL maximum head rate.
    let mut maximum = maximum_head_rate(state, wind_speed, wind_to)?;
    for idx in state.ignition_index..state.ignitions.len() {
        if state.ignitions[idx].time > end_time {
            break;
        }
        let cell = state.ignitions[idx].cell;
        if state.state[cell] == UNBURNED && state.suppression[cell] < 1.0 {
            let (rate, _) = head_spread(
                state.fuel_id[cell], state.fuel_load[cell], state.moisture[cell] + state.moist_boost[cell],
                wind_speed, wind_to, state.slope[cell], state.aspect[cell],
            )?;
            maximum = maximum.max(rate);
        }
    }
    let raw_substeps = (maximum * state.dt_min / (0.5 * state.cell_m)).ceil();
    if !raw_substeps.is_finite() || raw_substeps > usize::MAX as f64 {
        return Err("CFL substep count is too large".to_owned());
    }
    let substeps = 5usize.max(raw_substeps as usize);
    let sub_dt = state.dt_min / substeps as f64;
    let fire = state.scenario.get("config").and_then(|config| config.get("fire"));
    let ellipse_lbr = fire.map_or(Ok(2.0), |fire| optional_number(fire, "ellipse_lbr", 2.0, "fire.ellipse_lbr"))?;

    for substep in 0..substeps {
        let sub_start = start_time + substep as f64 * sub_dt;
        let sub_end = end_time.min(sub_start + sub_dt);
        while state.ignition_index < state.ignitions.len()
            && state.ignitions[state.ignition_index].time <= sub_end
        {
            let ignition = state.ignitions[state.ignition_index].clone();
            ignite(state, ignition.cell, ignition.time)?;
            state.ignition_index += 1;
        }
        for cell in 0..state.state.len() {
            if state.state[cell] == BURNING && state.burnout_min[cell] <= sub_start {
                state.state[cell] = BURNED;
                state.fuel_remaining[cell] = 0.0;
            }
        }
        state.candidate_times.fill(f64::INFINITY);
        for source in 0..state.state.len() {
            if state.state[source] != BURNING || state.suppression[source] >= 1.0 {
                continue;
            }
            let active_start = sub_start.max(state.arrival_min[source]);
            let active_end = sub_end.min(state.burnout_min[source]);
            let active_duration = active_end - active_start;
            if active_duration <= 0.0 {
                continue;
            }
            let (row, col) = (source / state.cols, source % state.cols);
            let moisture = state.moisture[source] + state.moist_boost[source];
            for &(dr, dc) in &NEIGHBORS {
                let target_row = row as isize + dr;
                let target_col = col as isize + dc;
                if target_row < 0 || target_col < 0 || target_row >= state.rows as isize || target_col >= state.cols as isize
                {
                    continue;
                }
                let target_row = target_row as usize;
                let target_col = target_col as usize;
                let target = target_row * state.cols + target_col;
                if state.state[target] != UNBURNED
                    || !ray_is_clear(state, row as isize, col as isize, dr, dc)
                {
                    continue;
                }
                let distance = state.cell_m * (dr as f64).hypot(dc as f64);
                let bearing = ((target_col as f64 - col as f64).atan2(row as f64 - target_row as f64))
                    .to_degrees().rem_euclid(360.0);
                let rate = directional_spread_m_min(
                    state.fuel_id[source], state.fuel_load[source], moisture, wind_speed, wind_to,
                    state.slope[source], state.aspect[source], bearing, ellipse_lbr,
                )?;
                if rate <= 0.0 {
                    continue;
                }
                let progress = state.edge_progress.get(&(source, target)).copied().unwrap_or(0.0);
                let remaining_distance = (1.0 - progress).max(0.0) * distance;
                let time_needed = remaining_distance / rate;
                if time_needed <= active_duration {
                    state.candidate_times[target] =
                        state.candidate_times[target].min(active_start + time_needed);
                } else {
                    state.edge_progress.insert(
                        (source, target),
                        (progress + rate * active_duration / distance).min(1.0),
                    );
                }
            }
        }
        for target in 0..state.candidate_times.len() {
            let arrival = state.candidate_times[target];
            if arrival.is_finite() {
                ignite(state, target, arrival)?;
            }
        }
        for cell in 0..state.state.len() {
            if state.state[cell] == BURNING {
                let duration = state.burnout_min[cell] - state.arrival_min[cell];
                let remaining = (1.0 - (sub_end - state.arrival_min[cell]) / duration).max(0.0);
                state.fuel_remaining[cell] = state.fuel_load[cell] * remaining;
            }
        }
    }
    for cell in 0..state.state.len() {
        if state.state[cell] == BURNING && state.burnout_min[cell] <= end_time {
            state.state[cell] = BURNED;
            state.fuel_remaining[cell] = 0.0;
        }
    }
    state.state_history[tick].copy_from_slice(&state.state);
    Ok(())
}

pub fn run(
    landscape: &HashMap<String, NpyArray>,
    weather: &HashMap<String, NpyArray>,
    scenario: &serde_json::Value,
    actions_by_tick: &[Vec<serde_json::Value>],
) -> EngineResult<SimulationState> {
    let mut state = init(landscape, weather, scenario)?;
    for tick in 0..state.times.len() {
        let actions = actions_by_tick.get(tick).map_or(&[][..], Vec::as_slice);
        step(&mut state, actions, tick)?;
    }
    Ok(state)
}

pub fn trace_arrays(state: &SimulationState) -> EngineResult<(BTreeMap<String, NpyArray>, serde_json::Value)> {
    let ticks = state.state_history.len();
    let state_values: Vec<i8> = state.state_history.iter().flatten().copied().collect();
    let state_array = NpyArray::from_i8(vec![ticks, state.rows, state.cols], &state_values)?;
    let arrival_array = NpyArray::from_f32(vec![state.rows, state.cols], &state.arrival_min)?;
    let unit_values: Vec<f64> = (0..ticks).flat_map(|_| state.units.iter().flatten().copied()).collect();
    let units_array = NpyArray::from_f32(vec![ticks, state.units.len(), 5], &unit_values)?;
    let mut hasher = sha2::Sha256::new();
    use sha2::Digest;
    hasher.update(&state_array.data);
    hasher.update(&arrival_array.data);
    let run_digest = hasher.finalize();
    let run_hash: String = run_digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let config = state.scenario.get("config").unwrap_or(&serde_json::Value::Null);
    let config_bytes = serde_json::to_vec(config).map_err(|error| format!("serialize config: {error}"))?;
    let config_digest = sha2::Sha256::digest(config_bytes);
    let config_hash: String = config_digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let metadata = serde_json::json!({
        "seed": state.scenario.get("seed").cloned().unwrap_or(serde_json::Value::from(0)),
        "config_hash": config_hash,
        "run_hash": run_hash,
    });
    let arrays = BTreeMap::from([
        ("arrival_min".to_owned(), arrival_array),
        ("state_t".to_owned(), state_array),
        ("units".to_owned(), units_array),
    ]);
    Ok((arrays, metadata))
}

pub fn run_files(
    scenario_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    actions_path: Option<&Path>,
) -> EngineResult<()> {
    let scenario_path = scenario_path.as_ref();
    let scenario_bytes = fs::read(scenario_path).map_err(|error| format!("read scenario: {error}"))?;
    let scenario: serde_json::Value = serde_json::from_slice(&scenario_bytes)
        .map_err(|error| format!("parse scenario JSON: {error}"))?;
    let parent = scenario_path.parent().unwrap_or_else(|| Path::new("."));
    let landscape_rel = value(&scenario, "landscape_path", "scenario.landscape_path")?
        .as_str().ok_or_else(|| "landscape_path must be a string".to_owned())?;
    let weather_rel = value(&scenario, "weather_path", "scenario.weather_path")?
        .as_str().ok_or_else(|| "weather_path must be a string".to_owned())?;
    let landscape_path = parent.join(landscape_rel);
    let weather_path = parent.join(weather_rel);
    let landscape = read_npz(landscape_path)?;
    let weather = read_npz(&weather_path)?;
    let mut actions_by_tick = Vec::<Vec<serde_json::Value>>::new();
    if let Some(actions_path) = actions_path {
        let content = fs::read(actions_path).map_err(|error| format!("read actions: {error}"))?;
        let action_json: serde_json::Value = serde_json::from_slice(&content)
            .map_err(|error| format!("parse actions JSON: {error}"))?;
        if let Some(ticks) = action_json.as_array() {
            for actions in ticks {
                actions_by_tick.push(actions.as_array().cloned()
                    .ok_or_else(|| "each actions tick must be an array".to_owned())?);
            }
        } else if let Some(ticks) = action_json.as_object() {
            let time_array = weather.get("t_min").ok_or_else(|| "missing required array: t_min".to_owned())?;
            if time_array.shape.len() != 1 {
                return Err("weather.t_min must be one-dimensional".to_owned());
            }
            for tick in 0..time_array.shape[0] {
                let actions = ticks.get(&tick.to_string()).cloned().unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
                actions_by_tick.push(actions.as_array().cloned()
                    .ok_or_else(|| format!("actions for tick {tick} must be an array"))?);
            }
        } else {
            return Err("actions file must contain a tick-indexed list or object".to_owned());
        }
    }
    let state = run(&landscape, &weather, &scenario, &actions_by_tick)?;
    let (arrays, metadata) = trace_arrays(&state)?;
    let metadata_bytes = serde_json::to_vec(&metadata).map_err(|error| format!("serialize trace metadata: {error}"))?;
    write_npz(output_path, &arrays, &BTreeMap::from([("meta.json".to_owned(), metadata_bytes)]))
}

#[cfg(test)]
mod audit;
