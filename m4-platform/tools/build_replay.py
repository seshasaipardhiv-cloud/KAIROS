"""CLI wrapper for S8 build_replay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.docs_gen.build_replay import build_replay_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone offline dist/replay.html.")
    parser.add_argument("--results", default=str(M4_ROOT / "results"))
    parser.add_argument("--mock", default=str(M4_ROOT / "work" / "mock_runs"))
    parser.add_argument("--ui", default=str(M4_ROOT / "ui" / "dist" / "app.js"))
    parser.add_argument("--template", default=str(M4_ROOT / "ui" / "index.html"))
    parser.add_argument("--out", default=str(M4_ROOT / "dist" / "replay.html"))
    args = parser.parse_args(argv)
    out = build_replay_html(Path(args.results), Path(args.mock), Path(args.ui), Path(args.template), Path(args.out))
    print(f"Built replay: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
