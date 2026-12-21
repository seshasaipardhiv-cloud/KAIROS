use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = m2_planner::scenario_path_from_args(&args).and_then(
        |(scenario, output, blocked, config)| {
            m2_planner::run_files(scenario, output, blocked.as_deref(), &config)
        },
    );
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("planner: {error}");
            ExitCode::FAILURE
        }
    }
}
