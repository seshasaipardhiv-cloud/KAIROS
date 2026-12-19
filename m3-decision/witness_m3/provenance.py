"""Provenance envelopes, evidence tags, and deterministic hashing utilities."""

from __future__ import annotations

import hashlib
import json
from typing import Any

CONTRACT_VERSION = "provisional-0.1"
ALLOWED_DATA_TAGS = frozenset({"observed", "derived", "forecast", "simulated"})


def canonical_json(obj: Any) -> str:
    """Serialize to deterministic canonical JSON (sorted keys, compact, strict no NaN/Inf)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def config_hash(config: dict[str, Any]) -> str:
    """Return SHA-256 hex digest of a canonical JSON config."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def make_provenance(
    *,
    data_tag: str,
    source: str,
    generator: str,
    seed: int,
    config: dict[str, Any] | None = None,
    cfg_hash: str | None = None,
    notes: list[str] | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Build a contract-compliant provenance envelope."""
    if data_tag not in ALLOWED_DATA_TAGS:
        raise ValueError(f"Invalid data_tag {data_tag!r}; expected one of {sorted(ALLOWED_DATA_TAGS)}")
    digest = cfg_hash if cfg_hash is not None else config_hash(config or {})
    return {
        "contract_version": CONTRACT_VERSION,
        "data_tag": data_tag,
        "source": source,
        "generator": generator,
        "seed": int(seed),
        "config_hash": digest,
        "deterministic": bool(deterministic),
        "notes": list(notes) if notes else [
            "[ASSUMPTION] Provisional schema pending ratified contracts/CONTRACT_v0.1.md"
        ],
    }
