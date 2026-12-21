use m2_engine::{lognormal, noise, normal, uniform};
use proptest::prelude::*;
use serde_json::Value;

fn parse_hex_float(value: &str) -> f64 {
    let (mantissa, exponent) = value.split_once('p').expect("hex float exponent");
    let mantissa = mantissa.strip_prefix("0x").expect("hex float prefix");
    let (whole, fractional) = mantissa.split_once('.').expect("hex float point");
    let digits = format!("{whole}{fractional}");
    let significand = u64::from_str_radix(&digits, 16).expect("hex significand") as f64;
    significand * 2.0_f64.powi(exponent.parse::<i32>().expect("hex exponent") - (fractional.len() as i32 * 4))
}

#[test]
fn matches_all_contract_independent_rng_vectors() {
    let vectors: Value = serde_json::from_slice(include_bytes!("../../../spec/rng_vectors.json"))
        .expect("static rng vectors parse");
    for vector in vectors.as_array().expect("vector array") {
        let seed = vector["seed"].as_u64().expect("seed");
        let cell_id = vector["cell_id"].as_u64().expect("cell id");
        let step = vector["step"].as_u64().expect("step");
        let stream_id = vector["stream_id"].as_u64().expect("stream id");
        assert_eq!(noise(seed, cell_id, step, stream_id), vector["uint64"].as_u64().unwrap());
        assert_eq!(
            uniform(seed, cell_id, step, stream_id).to_bits(),
            parse_hex_float(vector["uniform_hex"].as_str().unwrap()).to_bits()
        );
        let streams = vector["normal_streams"].as_array().unwrap();
        let first = streams[0].as_u64().unwrap();
        let second = streams[1].as_u64().unwrap();
        let expected_normal = vector["normal"].as_f64().unwrap();
        let actual_normal = normal(seed, cell_id, step, first, second).unwrap();
        assert!(
            (actual_normal - expected_normal).abs() <= 1e-14,
            "normal mismatch: actual={actual_normal:.17e}, expected={expected_normal:.17e}"
        );
        let expected_lognormal = vector["lognormal"].as_f64().unwrap();
        let actual_lognormal = lognormal(
            vector["lognormal_mu"].as_f64().unwrap(),
            vector["lognormal_sigma"].as_f64().unwrap(),
            seed,
            cell_id,
            step,
            first,
            second,
        )
        .unwrap();
        assert!(
            (actual_lognormal - expected_lognormal).abs() <= 1e-14,
            "lognormal mismatch: actual={actual_lognormal:.17e}, expected={expected_lognormal:.17e}"
        );
    }
}

proptest! {
    #[test]
    fn keyed_randomness_is_order_independent(
        seed in any::<u64>(),
        cell_id in any::<u64>(),
        step in any::<u64>(),
        stream_id in any::<u64>(),
        other_seed in any::<u64>(),
        other_cell in any::<u64>(),
        other_step in any::<u64>(),
        other_stream in any::<u64>(),
    ) {
        let first = noise(seed, cell_id, step, stream_id);
        let other = noise(other_seed, other_cell, other_step, other_stream);
        prop_assert_eq!(noise(seed, cell_id, step, stream_id), first);
        prop_assert_eq!(noise(other_seed, other_cell, other_step, other_stream), other);
        let value = uniform(seed, cell_id, step, stream_id);
        prop_assert!(value > 0.0 && value < 1.0);
    }
}

#[test]
fn normal_rejects_reused_streams_and_lognormal_rejects_invalid_sigma() {
    assert!(normal(0, 0, 0, 7, 7).is_err());
    assert!(lognormal(0.0, -1.0, 0, 0, 0, 7, 8).is_err());
}
