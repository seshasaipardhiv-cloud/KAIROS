"""CLI entrypoint for `witness-validate <file>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .validators import validate_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="witness-validate",
        description="Validate WITNESS Contract v0.1 files offline (JSON, NPZ, Arrow/Parquet).",
    )
    parser.add_argument("files", nargs="+", help="One or more contract files to validate.")
    parser.add_argument(
        "--kind",
        default=None,
        help="Optional explicit contract kind (landscape, landscape_meta, weather, scenario, "
        "sim_state, actions, trace, trace_meta, observation, arrival_fields, metrics, metrics_arrow).",
    )
    args = parser.parse_args(argv)

    failed = False
    for f in args.files:
        path = Path(f)
        try:
            errors = validate_file(path, kind=args.kind)
        except Exception as exc:
            errors = [str(exc)]
        if errors:
            failed = True
            print(f"FAIL {path}")
            for err in errors:
                print(f"  - {err}")
        else:
            print(f"OK   {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
