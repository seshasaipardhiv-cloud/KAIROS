"""CLI to build a deterministic sharded corpus under m1-data/ml/corpus/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from corpus_factory import build_corpus


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate deterministic M1 ML corpus.")
    p.add_argument("--out", default=str(ML_ROOT / "corpus" / "default"))
    p.add_argument("--n-train", type=int, default=32)
    p.add_argument("--n-val", type=int, default=12)
    p.add_argument("--n-test", type=int, default=12)
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--cols", type=int, default=32)
    p.add_argument("--t-steps", type=int, default=6)
    p.add_argument("--cell-m", type=float, default=50.0)
    p.add_argument("--dt-min", type=float, default=5.0)
    args = p.parse_args(argv)
    m = build_corpus(
        Path(args.out), n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        rows=args.rows, cols=args.cols, cell_m=args.cell_m, dt_min=args.dt_min, t_steps=args.t_steps,
    )
    print(f"Built corpus ({m['splits']['train']['n_samples']}/{m['splits']['val']['n_samples']}/{m['splits']['test']['n_samples']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
