"""CLI entrypoint for S3 mock dataset generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.mocks.mock_runs import DEFAULT_STRATEGIES, generate_mock_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic mock WITNESS runs (simulated).")
    parser.add_argument("--out", default=str(M4_ROOT / "work" / "mock_runs"))
    parser.add_argument("--scenarios", type=int, default=12)
    parser.add_argument("--seeds", default="101,102,103")
    parser.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES))
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--cell-m", type=float, default=45.0)
    parser.add_argument("--dt-min", type=float, default=5.0)
    parser.add_argument("--t-steps", type=int, default=20)
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    grid = {"rows": args.rows, "cols": args.cols, "cell_m": args.cell_m, "dt_min": args.dt_min, "t_steps": args.t_steps}
    manifest = generate_mock_dataset(Path(args.out), n_scenarios=args.scenarios, seeds=seeds, strategies=strategies, grid=grid)
    print(f"Generated {len(manifest['runs'])} mock runs across {len(manifest['scenarios'])} scenarios -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
