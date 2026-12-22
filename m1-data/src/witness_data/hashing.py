"""Deterministic hashing, canonical serialization, and code version utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    # Canonical little-endian dtype descriptor with explicit delimiters
    dt_le = c_arr.dtype.newbyteorder("<") if c_arr.dtype.byteorder not in ("|", "<") else c_arr.dtype
    h.update(dt_le.str.encode("ascii") + b"\x00")
    h.update(",".join(str(d) for d in c_arr.shape).encode("ascii") + b"\x00")
    h.update(c_arr.astype(dt_le, copy=False).tobytes(order="C"))
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def write_json_canonical(path: str | Path, obj: Any, indent: int = 2) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


def splitmix64_noise(seed: int, cell_id: int, step: int, stream_id: int = 0) -> int:
    """Deterministic counter-based splitmix64-style PRNG matching CONTRACT_v0.1.md §12 concept.

    Note: canonical engine RNG specification lives in m2-physics/spec/rng.md; this helper
    keeps M1's offline operators/synthetic generators strictly deterministic without touching M2.
    """
    mask = (1 << 64) - 1
    x = (
        (int(seed) & mask)
        ^ (((int(cell_id) & mask) * 0x9E3779B97F4A7C15) & mask)
        ^ (((int(step) & mask) * 0xBF58476D1CE4E5B9) & mask)
        ^ (((int(stream_id) & mask) * 0x94D049BB133111EB) & mask)
    )
    z = (x + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def uniform01(seed: int, cell_id: int, step: int, stream_id: int = 0) -> float:
    return (splitmix64_noise(seed, cell_id, step, stream_id) >> 11) * (1.0 / (1 << 53))


def get_code_version(repo_dir: str | Path | None = None) -> str:
    base = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[3]
    try:
        proc = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        commit = proc.stdout.strip()
        if commit:
            st = subprocess.run(
                ["git", "-C", str(base), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2,
            )
            if st.returncode == 0 and st.stdout.strip():
                commit = f"{commit}-dirty"
            return f"{__version__}+{commit}"
    except Exception:
        pass
    return f"{__version__}+nogit"
