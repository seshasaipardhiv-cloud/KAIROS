"""CLI wrapper for S9 twist drills and golden hash comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.twist.twist_drill import compare_golden, run_twist_drills


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run S9 config-only twist drills and compare golden hashes.")
    parser.add_argument("--out", default=str(M4_ROOT / "work" / "twist"))
    parser.add_argument("--golden", default=str(M4_ROOT / "results" / "twist_golden.json"))
    parser.add_argument("--write-golden", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    report = run_twist_drills(seed=args.seed, out_dir=Path(args.out))
    gp = Path(args.golden)
    if args.write_golden:
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote golden twist hashes -> {gp}")
        return 0
    if gp.is_file():
        diffs = compare_golden(report, gp)
        if diffs:
            for d in diffs:
                print(f"FAIL: {d}")
            return 1
        print(f"OK: all {len(report['drills'])} twist drills match golden hashes")
        return 0
    print(f"Ran {len(report['drills'])} twist drills (no golden file at {gp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
