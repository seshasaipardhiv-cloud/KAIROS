"""NPY/NPZ array loader with optional .meta.json sidecar (S3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def read_npy_file(path: str | Path) -> dict[str, Any]:
    fp = Path(path)
    arr = np.ascontiguousarray(np.load(fp, allow_pickle=False))
    meta_path = fp.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_meta, dict):
            raise ValueError(f"Companion metadata {meta_path} must be a JSON object, got {type(loaded_meta).__name__}")
        meta = loaded_meta
    return {
        "format": "npy",
        "path": str(fp),
        "data": arr,
        "shape": arr.shape,
        "meta": meta,
    }


def read_npz_file(path: str | Path) -> dict[str, Any]:
    fp = Path(path)
    with np.load(fp, allow_pickle=False) as npz:
        arrays = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
    return {
        "format": "npz",
        "path": str(fp),
        "arrays": arrays,
    }
