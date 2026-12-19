//! CLI entrypoint for witness-cut: reads JSON CutInstance from stdin or file, emits JSON CutSolution.
//! 100% offline, deterministic, zero network access.

use std::env;
use std::fs;
use std::io::{self, Read};
use witness_cut::{solve_containment_cut, CutInstance};

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = if args.len() >= 2 && args[1] != "-" {
        fs::read_to_string(&args[1]).expect("failed to read input JSON file")
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .expect("failed to read JSON from stdin");
        buf
    };

    // Support either a single CutInstance or a JSON array (batch mode for fast oracle gap runs).
    let trimmed = input.trim_start();
    if trimmed.starts_with('[') {
        let instances: Vec<CutInstance> =
            serde_json::from_str(&input).expect("failed to parse JSON array of CutInstance");
        let solutions: Vec<_> = instances.iter().map(solve_containment_cut).collect();
        println!(
            "{}",
            serde_json::to_string(&solutions).expect("failed to serialize solutions")
        );
    } else {
        let inst: CutInstance =
            serde_json::from_str(&input).expect("failed to parse CutInstance JSON");
        let sol = solve_containment_cut(&inst);
        println!(
            "{}",
            serde_json::to_string_pretty(&sol).expect("failed to serialize solution")
        );
    }
}
