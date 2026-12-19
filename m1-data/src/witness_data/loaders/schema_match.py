"""Schema-adaptive column/layer matcher with confidence threshold halting (S3)."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import DEFAULT_CONFIG_DIR, load_yaml


class SchemaMatchError(ValueError):
    """Raised when a raw column/layer cannot be mapped above min_confidence."""


@dataclass(frozen=True)
class MatchResult:
    raw_name: str
    canonical: str
    confidence: float
    method: str
    unit_hint: str | None = None


def _normalize(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _infer_unit_hint(raw_norm: str, canonical: str, unit_rules: dict[str, Any]) -> str | None:
    if canonical == "wind_to_deg":
        if "from" in raw_norm:
            return "from_deg"
        if "to" in raw_norm:
            return "to_deg"
        return None
    if canonical == "temp_c":
        if re.search(r"(^|_)f($|_)|fahrenheit", raw_norm):
            return "F"
        if re.search(r"(^|_)k($|_)|kelvin", raw_norm):
            return "K"
        if re.search(r"(^|_)c($|_)|celsius", raw_norm):
            return "C"
    if canonical == "rh_pct":
        if "frac" in raw_norm or "ratio" in raw_norm:
            return "frac"
        if "pct" in raw_norm or "percent" in raw_norm:
            return "pct"
    if canonical == "slope_rad":
        if "pct" in raw_norm or "percent" in raw_norm:
            return "pct"
        if "deg" in raw_norm:
            return "deg"
        if "rad" in raw_norm:
            return "rad"
    if canonical == "wind_speed_ms":
        for tok in ("kmh", "kph", "mph", "kt", "ms"):
            if re.search(rf"(^|_){tok}($|_)", raw_norm):
                return tok
    if canonical == "precip_mm":
        if re.search(r"(^|_)in(ch|ches)?($|_)", raw_norm):
            return "in"
        if re.search(r"(^|_)mm($|_)", raw_norm):
            return "mm"
    if canonical == "elevation_m":
        if re.search(r"(^|_)ft($|_)|feet", raw_norm):
            return "ft"
        if re.search(r"(^|_)m($|_)|meter", raw_norm):
            return "m"
    if canonical == "t_min":
        if re.search(r"(^|_)s(ec)?($|_)", raw_norm):
            return "s"
        if re.search(r"(^|_)h(r|our)?($|_)", raw_norm):
            return "h"
        if re.search(r"(^|_)min($|_)", raw_norm):
            return "min"
    for unit_key in unit_rules:
        uk = _normalize(str(unit_key))
        if uk and re.search(rf"(^|_){re.escape(uk)}($|_)", raw_norm):
            return str(unit_key)
    return None


class SchemaMatcher:
    def __init__(self, fields: dict[str, dict[str, Any]], min_confidence: float = 0.72) -> None:
        self.fields = fields
        self.min_confidence = float(min_confidence)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SchemaMatcher":
        cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_DIR / "schema_map.yaml"
        raw = load_yaml(cfg_path)
        return cls(
            fields=dict(raw.get("fields", {})),
            min_confidence=float(raw.get("min_confidence", 0.72)),
        )

    def score_name(self, raw_name: str) -> MatchResult:
        raw_norm = _normalize(raw_name)
        best_canon = ""
        best_score = 0.0
        best_method = "none"

        for canon, spec in self.fields.items():
            candidates = [str(c) for c in spec.get("candidates", [])]
            regexes = [str(r) for r in spec.get("regexes", [])]

            canon_norm = _normalize(canon)
            if raw_norm == canon_norm:
                return MatchResult(
                    raw_name=raw_name,
                    canonical=canon,
                    confidence=1.0,
                    method="exact",
                    unit_hint=_infer_unit_hint(raw_norm, canon, spec.get("unit_rules", {})),
                )

            for cand in candidates:
                cand_norm = _normalize(cand)
                if raw_norm == cand_norm:
                    score = 0.98
                    if score > best_score:
                        best_score, best_canon, best_method = score, canon, "candidate_exact"
                ratio = difflib.SequenceMatcher(None, raw_norm, cand_norm).ratio()
                if ratio > best_score:
                    best_score, best_canon, best_method = ratio, canon, f"fuzzy:{cand}"

            for rx in regexes:
                if re.match(rx, raw_norm):
                    score = 0.94
                    if score > best_score:
                        best_score, best_canon, best_method = score, canon, f"regex:{rx}"

        unit_hint = (
            _infer_unit_hint(raw_norm, best_canon, self.fields[best_canon].get("unit_rules", {}))
            if best_canon
            else None
        )
        return MatchResult(
            raw_name=raw_name,
            canonical=best_canon,
            confidence=round(float(best_score), 4),
            method=best_method,
            unit_hint=unit_hint,
        )

    def match_one(self, raw_name: str, min_confidence: float | None = None) -> MatchResult:
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        res = self.score_name(raw_name)
        if res.confidence < threshold or not res.canonical:
            raise SchemaMatchError(
                f"Low-confidence schema match for '{raw_name}': best='{res.canonical}' "
                f"confidence={res.confidence:.3f} < threshold={threshold:.3f} (method={res.method}). "
                f"Halting run; update configs/schema_map.yaml to resolve."
            )
        return res

    def match_columns(
        self, raw_names: list[str], min_confidence: float | None = None
    ) -> dict[str, MatchResult]:
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        results: dict[str, MatchResult] = {}
        failures: list[str] = []
        for name in raw_names:
            res = self.score_name(name)
            if res.confidence < threshold or not res.canonical:
                failures.append(
                    f"'{name}' -> best='{res.canonical}' confidence={res.confidence:.3f} < {threshold:.3f}"
                )
            else:
                results[name] = res
        if failures:
            raise SchemaMatchError(
                "Halting due to low-confidence schema match(es): " + "; ".join(failures)
            )
        return results
