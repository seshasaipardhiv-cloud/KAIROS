#!/usr/bin/env python3
"""CLI wrapper for S2 directory audit (inventory.csv + MANIFEST.json)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from witness_data.audit import audit_directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit raw data directory and emit inventory.csv + MANIFEST.json.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-crs", default="EPSG:32610")
    parser.add_argument("--expected-res-m", type=float, default=None)
    parser.add_argument("--expected-dt-min", type=float, default=None)
    args = parser.parse_args(argv)

    res = audit_directory(
        args.input,
        args.out,
        expected_crs=args.expected_crs,
        expected_res_m=args.expected_res_m,
        expected_dt_min=args.expected_dt_min,
    )
    print(f"Audited {res['row_count']} layers/columns; defects={res['defects_detected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
