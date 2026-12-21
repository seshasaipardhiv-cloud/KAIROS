"""Standalone wrapper for `witness-validate <file>`."""

from __future__ import annotations

import sys
from pathlib import Path

M4_ROOT = Path(__file__).resolve().parents[1]
if str(M4_ROOT) not in sys.path:
    sys.path.insert(0, str(M4_ROOT))

from witness_platform.contracts.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
