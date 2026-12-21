use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run_cli(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("engine: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli(args: Vec<String>) -> Result<(), String> {
    if args.first().map(String::as_str) != Some("run") {
        return Err("usage: engine run --scenario PATH [--actions PATH] --out PATH".to_owned());
    }
    let mut scenario = None::<PathBuf>;
    let mut actions = None::<PathBuf>;
    let mut output = None::<PathBuf>;
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = args.get(index + 1).ok_or_else(|| format!("{flag} requires a path"))?;
        match flag {
            "--scenario" => scenario = Some(PathBuf::from(value)),
            "--actions" => actions = Some(PathBuf::from(value)),
            "--out" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown argument: {flag}")),
        }
        index += 2;
    }
    let scenario = scenario.ok_or_else(|| "--scenario is required".to_owned())?;
    let output = output.ok_or_else(|| "--out is required".to_owned())?;
    m2_engine::run_files(scenario, output, actions.as_deref())
}
