"""CLI entrypoint for S4 paired CRN evaluation harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.eval.harness import evaluate_paired_runs, write_eval_outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run paired CRN evaluation harness on mock or real runs.")
    parser.add_argument("--runs", default=str(M4_ROOT / "work" / "mock_runs"))
    parser.add_argument("--out", default=str(M4_ROOT / "results"))
    parser.add_argument("--baseline", default="B0")
    parser.add_argument("--metric", default="J")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest_path = Path(args.runs) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = evaluate_paired_runs(
        manifest["runs"],
        baseline=args.baseline,
        metric=args.metric,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    paths = write_eval_outputs(report, Path(args.out))
    print(f"Wrote eval outputs: {[str(p) for p in paths.values()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
