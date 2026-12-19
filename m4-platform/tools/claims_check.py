"""CLI wrapper for S8 claims_check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.docs_gen.claims_check import check_cited_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if any cited path in docs/*.md is missing.")
    parser.add_argument("--root", default=str(M4_ROOT))
    args = parser.parse_args(argv)
    missing = check_cited_paths(Path(args.root))
    if missing:
        for m in missing:
            print(f"FAIL: {m}")
        return 1
    print("OK: all cited doc paths exist")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
