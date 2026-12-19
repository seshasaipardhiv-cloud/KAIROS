"""JSON loader for metadata, scenarios, and small numeric payloads (S3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json_file(path: str | Path) -> dict[str, Any]:
    fp = Path(path)
    data = json.loads(fp.read_text(encoding="utf-8"))
    return {
        "format": "json",
        "path": str(fp),
        "data": data,
    }
