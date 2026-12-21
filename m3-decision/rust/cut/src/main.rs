//! CLI entrypoint for witness-cut: reads JSON CutInstance from stdin or file, emits JSON CutSolution.
//! 100% offline, deterministic, zero network access.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;
use witness_cut::{try_solve_containment_cut, CutInstance};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() > 2 {
        return Err(format!("expected at most 1 argument (input path or '-'), got {}", args.len() - 1));
    }
    let input = if args.len() == 2 && args[1] != "-" {
        fs::read_to_string(&args[1])
            .map_err(|e| format!("failed to read input JSON file '{}': {e}", args[1]))?
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read JSON from stdin: {e}"))?;
        buf
    };

    // Support either a single CutInstance or a JSON array (batch mode for fast oracle gap runs).
    let trimmed = input.strip_prefix('\u{feff}').unwrap_or(&input).trim_start();
    if trimmed.starts_with('[') {
        let instances: Vec<CutInstance> =
            serde_json::from_str(trimmed).map_err(|e| format!("failed to parse JSON array: {e}"))?;
        let mut solutions = Vec::with_capacity(instances.len());
        for inst in &instances {
            solutions.push(try_solve_containment_cut(inst)?);
        }
        let out = serde_json::to_string(&solutions)
            .map_err(|e| format!("failed to serialize solutions: {e}"))?;
        println!("{out}");
    } else {
        let inst: CutInstance =
            serde_json::from_str(trimmed).map_err(|e| format!("failed to parse CutInstance JSON: {e}"))?;
        let sol = try_solve_containment_cut(&inst)?;
        let out = serde_json::to_string_pretty(&sol)
            .map_err(|e| format!("failed to serialize solution: {e}"))?;
        println!("{out}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("witness-cut error: {msg}");
            ExitCode::from(2)
        }
    }
}
