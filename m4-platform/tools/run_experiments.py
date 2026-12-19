"""CLI entrypoint for S5 ablation, robustness, LOO credit, optimism gap, and robustness map."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.experiments.suites import run_all_experiments, write_experiments_outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run S5 experiment suites on mock data.")
    parser.add_argument("--out", default=str(M4_ROOT / "results"))
    parser.add_argument("--scenarios", type=int, default=6)
    parser.add_argument("--seeds", default="101,102")
    parser.add_argument("--rows", type=int, default=20)
    parser.add_argument("--cols", type=int, default=26)
    parser.add_argument("--cell-m", type=float, default=45.0)
    parser.add_argument("--dt-min", type=float, default=5.0)
    parser.add_argument("--t-steps", type=int, default=16)
    args = parser.parse_args(argv)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    grid = {"rows": args.rows, "cols": args.cols, "cell_m": args.cell_m, "dt_min": args.dt_min, "t_steps": args.t_steps}
    payload = run_all_experiments(n_scenarios=args.scenarios, seeds=seeds, grid=grid)
    paths = write_experiments_outputs(payload, Path(args.out))
    print(f"Wrote S5 outputs: {[str(p) for p in paths.values()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
