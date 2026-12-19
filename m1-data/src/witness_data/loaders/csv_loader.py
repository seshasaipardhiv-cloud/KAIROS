"""CSV loader for tabular/time-series inputs (S3)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def read_csv_file(path: str | Path) -> dict[str, Any]:
    fp = Path(path)
    with fp.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    return {
        "format": "csv",
        "path": str(fp),
        "columns": columns,
        "rows": rows,
    }
