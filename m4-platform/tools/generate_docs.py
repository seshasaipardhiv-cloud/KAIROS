"""CLI wrapper for S8 generate_docs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.docs_gen.generate_docs import generate_docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate JUDGES_GUIDE, METHODOLOGY, and ASSUMPTIONS docs.")
    parser.add_argument("--results", default=str(M4_ROOT / "results"))
    parser.add_argument("--out", default=str(M4_ROOT / "docs"))
    args = parser.parse_args(argv)
    paths = generate_docs(Path(args.results), Path(args.out))
    print(f"Generated docs: {[str(p) for p in paths.values()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
